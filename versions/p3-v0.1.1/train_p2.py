"""Train one frozen P2 arm. The smoke path cannot resume as a formal arm."""
import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.torch_utils import ModelEMA, init_seeds

from duo_task_modules import class_frequency_weights
from p2_model import MODES, P2Model
from protocol import (AUDIT_HASH, EFFECTIVE, EPOCHS, INIT_HASH, LAB, coco_data, coco_score, config,
                      datasets, loader, save_torch, sha, split_manifest, to_device, validate, write_json)

STATS = ("box", "cls", "dfl", "det", "routing", "residual", "feature", "prediction", "matches", "q_mean", "micro_objective")


def detector_digest(model):
    digest = hashlib.sha256()
    for key, value in model.model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def install_weights(model, checkpoint):
    source = YOLO(str(checkpoint)).model.float().state_dict()
    current = model.state_dict()
    matching = {key: value for key, value in source.items() if key in current and current[key].shape == value.shape}
    missing = [key for key in current if key.startswith("model.") and key not in matching]
    if not matching or not missing or any(not key.startswith("model.23.cv3.") for key in missing):
        raise RuntimeError("Unexpected pretrained transfer: " + repr(missing))
    model.load_state_dict(matching, strict=False)
    return len(matching), missing


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.random.get_rng_state(), cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.random.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def train_epoch(model, ema, optimizer, batches, epoch, seed, smoke=False):
    model.train()
    n_micro = len(batches)
    warmup = n_micro * 3
    decay = 0.01 + 0.99 * (1 + math.cos(math.pi * (epoch - 1) / EPOCHS)) / 2
    samples = views = updates = forwards = 0
    sums = None
    optimizer.zero_grad(set_to_none=True)
    start = time.monotonic()
    for index, batch in enumerate(batches):
        step = (epoch - 1) * n_micro + index
        if step % 2 == 0:
            for group_index, group in enumerate(optimizer.param_groups):
                start_lr = 0.1 if group_index == 0 else 0.0
                target = 0.001 * decay
                group["lr"] = start_lr + (target - start_lr) * min(step / warmup, 1.0)
        batch = to_device(batch, torch.device("cuda", 0))
        loss, values, n_views = model.objective(batch, epoch, EFFECTIVE, seed * 10 ** 8 + epoch * 10000 + index)
        loss.backward()
        size = len(batch["img"])
        samples += size
        views += size * n_views
        forwards += n_views
        sums = values if sums is None else sums + values
        if (index + 1) % 2 == 0:
            # Nonfinite gradients fail visibly, rather than silently skipping an update.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            updates += 1
        if index < 2 or (index + 1) % 100 == 0:
            print(f"epoch {epoch:03d} micro {index + 1:04d}/{n_micro} updates {updates:03d} "
                  f"loss {float(loss):.5f} seconds {time.monotonic() - start:.1f}", flush=True)
        if smoke and index == 1:
            break
    torch.cuda.synchronize()
    if samples != updates * EFFECTIVE:
        raise RuntimeError("An incomplete optimizer batch was observed")
    return dict(base_images=samples, views=views, optimizer_updates=updates, forward_calls=forwards,
                train_elapsed_seconds=time.monotonic() - start,
                loss=dict(zip(STATS, (sums / (index + 1)).cpu().tolist())), lr=[g["lr"] for g in optimizer.param_groups])


def publish_best(out, state):
    pending = state["pending_best"]
    if pending is None:
        return
    epoch, metrics, preds, area640 = pending
    write_json(out / "best_predictions.json", preds)
    save_torch(out / "best.pt", dict(epoch=epoch, arm=state["arm"], seed=state["seed"],
                                      ema=state["ema"], ap=state["best"], git=state["git"]))
    write_json(out / "best_metrics.json", dict(epoch=epoch, original=metrics, input640=area640))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=MODES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lab", type=Path, default=LAB)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if torch.__version__ != "2.1.0+cu118" or ultralytics.__version__ != "8.3.237":
        raise RuntimeError("Wrong frozen training environment")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required")
    torch.set_num_threads(2)
    init_seeds(args.seed, deterministic=True)
    device = torch.device("cuda", 0)
    cfg = config(args.seed)
    train, val, data = datasets(args.lab, cfg)
    truth = coco_data(val)
    train_manifest, val_manifest = split_manifest(train), split_manifest(val)
    if set(row[0] for row in train_manifest).intersection(row[0] for row in val_manifest):
        raise RuntimeError("Training/validation IDs overlap")
    audit = args.lab / "reports/data_ready.json"
    init = args.lab / "weights/yolo11n.pt"
    if sha(init) != INIT_HASH or sha(audit) != AUDIT_HASH:
        raise RuntimeError("P1 source artifacts do not match their recorded digests")
    historical = json.loads(audit.read_text())
    excluded = set(historical["excluded_train_near_test"])
    if excluded.intersection(row[0] for row in train_manifest + val_manifest):
        raise RuntimeError("An isolated P1 image entered P2")
    actual_count = np.bincount([row["category_id"] - 1 for row in truth["annotations"]], minlength=4)
    if actual_count.tolist() != historical["class_counts"]["val"]:
        raise RuntimeError("Frozen validation category counts differ")
    model = P2Model(args.arm)
    model.args = cfg
    model.names = data["names"]
    matching, missing = install_weights(model, init)
    common_init = detector_digest(model)
    counts = np.bincount(np.concatenate([label["cls"].ravel() for label in train.labels]).astype(int), minlength=4)
    if counts.tolist() != historical["class_counts"]["train"]:
        raise RuntimeError("Unexpected frozen training annotation count")
    model.frequency_weights.copy_(class_frequency_weights(counts))
    for name, parameter in model.named_parameters():
        if ".dfl." in name:
            parameter.requires_grad_(False)
    model.to(device)
    optimizer = DetectionTrainer.build_optimizer(SimpleNamespace(data=data, args=cfg), model, name="AdamW",
                                                  lr=cfg.lr0, momentum=cfg.momentum, decay=cfg.weight_decay)
    ema = ModelEMA(model)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(arm=args.arm, modes=list(MODES[args.arm]), seed=args.seed, smoke=args.smoke,
                    git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    torch=torch.__version__, ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0),
                    config=vars(cfg), pretrained_sha256=INIT_HASH, historical_data_audit_sha256=AUDIT_HASH,
                    detector_init_sha256=common_init, transfer_tensors=matching, unmatched=missing,
                    class_counts=counts.tolist(), train_manifest=train_manifest, val_manifest=val_manifest,
                    val_annotations_sha256=hashlib.sha256(json.dumps(truth, sort_keys=True).encode()).hexdigest(),
                    padding_per_epoch=4, micro_batch=4, effective_batch=8, validation="pycocotools bbox AP",
                    optimizer=dict(clip_grad_norm=10, ema=True, warmup_bias_lr=0.1),
                    numerics=dict(training_conv="BF16", evaluation="FP32", tf32=False))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest_path = out / "protocol.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != json.loads(json.dumps(manifest)):
        raise RuntimeError("Run protocol does not match the existing directory")
    write_json(manifest_path, manifest)
    last = out / "last.pt"
    history, best, start = [], -1.0, 1
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        ema.ema.load_state_dict(state["ema"])
        ema.updates = state["ema_updates"]
        history, best, start = state["history"], state["best"], state["epoch"] + 1
        restore_rng(state["rng"])
        publish_best(out, state)
        write_json(out / "history.json", history)
        print(f"Resumed after epoch {start - 1}, EMA updates {ema.updates}", flush=True)
    if args.smoke:
        row = train_epoch(model, ema, optimizer, loader(train, args.seed, training=True), 6, args.seed, smoke=True)
        result, _ = validate(ema.ema, loader(val, 0), truth, device)
        write_json(out / "smoke.json", dict(training=row, validation=result, peak_bytes=torch.cuda.max_memory_allocated()))
        return
    for epoch in range(start, EPOCHS + 1):
        torch.cuda.reset_peak_memory_stats()
        row = train_epoch(model, ema, optimizer, loader(train, args.seed * 10000 + epoch, training=True), epoch, args.seed)
        if row["base_images"] != 5680 or row["optimizer_updates"] != 710:
            raise RuntimeError("Formal epoch budget deviated")
        val_start = time.monotonic()
        metrics, preds = validate(ema.ema, loader(val, 0), truth, device)
        row.update(epoch=epoch, validation=metrics, val_elapsed_seconds=time.monotonic() - val_start,
                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
        history.append(row)
        pending = None
        if metrics["AP"] > best:
            best = metrics["AP"]
            pending = epoch, metrics, preds, coco_score(truth, preds, True)
        state = dict(epoch=epoch, best=best, history=history, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), ema=ema.ema.state_dict(), ema_updates=ema.updates,
                     rng=rng_state(), pending_best=pending, arm=args.arm, seed=args.seed, git=manifest["git"])
        save_torch(last, state)
        publish_best(out, state)
        write_json(out / "history.json", history)
        print(f"epoch {epoch:03d} COCO AP {metrics['AP']:.5f} best {best:.5f} "
              f"train seconds {row['train_elapsed_seconds']:.1f}", flush=True)
    write_json(out / "complete.json", dict(epochs=EPOCHS, best=best, optimizer_updates=ema.updates))


if __name__ == "__main__":
    main()
