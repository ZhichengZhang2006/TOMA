"""Fixed synthetic-degradation and A100 inference evaluation for completed arms."""
import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.torch_utils import get_flops

from p2_model import P2Model
from protocol import LAB, coco_data, config, datasets, detections_in_batch, image_id, loader, sha, validate, write_json

PROFILES = {
    "attenuation": [(0.85, 0.95, 0.98), (0.66, 0.86, 0.94), (0.50, 0.78, 0.90)],
    "veil": [(0.06, 0.08), (0.13, 0.16), (0.22, 0.24)],
    "blur": [(3, 0.30), (5, 0.50), (7, 0.70)],
    "noise": [(0.006, 0.0004), (0.012, 0.0015), (0.020, 0.0036)],
}
PROFILE_SEED = 4311600


def perturbation(family, tier):
    strength = PROFILES[family][tier]
    def transform(x, paths):
        if family == "attenuation":
            return x * x.new_tensor(strength).view(1, 3, 1, 1)
        if family == "blur":
            kernel, mix = strength
            pad = kernel // 2
            blur = F.avg_pool2d(F.pad(x, (pad,) * 4, mode="reflect"), kernel, 1)
            return (1 - mix) * x + mix * blur
        output = []
        for image, path in zip(x, paths):
            seed = PROFILE_SEED + image_id(path)
            rng = torch.Generator(device=x.device).manual_seed(seed)
            if family == "veil":
                amount, lighting = strength
                field = torch.rand((1, 1, 4, 4), generator=rng, device=x.device)
                field = F.interpolate(field, image.shape[-2:], mode="bilinear", align_corners=False)[0] * 2 - 1
                veil = image.new_tensor([0.55, 0.83, 1.0]).view(3, 1, 1)
                degraded = ((1 - amount) * image + amount * veil) * (1 + lighting * field)
            else:
                read, shot = strength
                noise = torch.randn(image.shape, generator=rng, device=x.device)
                degraded = image + noise * (read ** 2 + image * shot).sqrt()
            output.append(degraded.clamp(0, 1))
        return torch.stack(output)
    return transform


def summary(values):
    p50, p95 = np.quantile(values, [0.5, 0.95])
    return dict(p50_ms=float(p50), p95_ms=float(p95), throughput_per_second=float(1000 / p50))


def cuda_loop(operation):
    arrays = []
    for _ in range(3):
        for _ in range(50):
            operation()
        torch.cuda.synchronize()
        events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(500)]
        for start, end in events:
            start.record()
            operation()
            end.record()
        torch.cuda.synchronize()
        arrays.append([start.elapsed_time(end) for start, end in events])
    return dict(pooled=summary(np.concatenate(arrays)), repeats=[summary(row) for row in arrays])


def wall_loop(operation):
    arrays = []
    for _ in range(3):
        for _ in range(50):
            operation()
        torch.cuda.synchronize()
        durations = []
        for _ in range(500):
            start = time.perf_counter()
            operation()
            torch.cuda.synchronize()
            durations.append((time.perf_counter() - start) * 1000)
        arrays.append(durations)
    return dict(pooled=summary(np.concatenate(arrays)), repeats=[summary(row) for row in arrays])


@torch.inference_mode()
def efficiency(model, val, device):
    sample_path = val.im_files[0]
    rgb_bgr = cv2.imread(sample_path)
    if rgb_bgr is None:
        raise RuntimeError("Cannot load inference benchmark image")
    letterbox = LetterBox(new_shape=(640, 640))

    def prepare():
        rgb = np.ascontiguousarray(letterbox(image=rgb_bgr)[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb).to(device).float()[None].div_(255)

    def pipeline():
        output = model(prepare())
        detections_in_batch(output)[0].cpu()

    def gpu_state():
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,clocks.sm",
                                        "--format=csv,noheader"], text=True).strip()

    pre_parameters = sum(t.numel() for t in model.parameters())
    model.fuse(verbose=False)
    fused_parameters = sum(t.numel() for t in model.parameters())
    adapter_parameters = sum(t.numel() for t in model.adapter.parameters()) if hasattr(model, "adapter") else 0
    try:
        framework_flops = get_flops(model, imgsz=640)
    except (RuntimeError, ValueError):
        framework_flops = None
    image = prepare()
    adapted, _ = model.adapt(image)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = gpu_state()
    forward = cuda_loop(lambda: model(image))
    peak_forward = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
    detector = cuda_loop(lambda: DetectionModel.predict(model, adapted))
    adapter = cuda_loop(lambda: model.adapt(image)) if adapter_parameters else None
    torch.cuda.reset_peak_memory_stats()
    pipeline_results = wall_loop(pipeline)
    peak_pipeline = dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
    return dict(image_id=image_id(sample_path), device=torch.cuda.get_device_name(0), fp32=True, fused=True,
                batch=1, size=640, repeats=3, warmup=50, samples=500, gpu_before=before, gpu_after=gpu_state(),
                parameters_before_fusion=pre_parameters, parameters_after_fusion=fused_parameters,
                adapter_parameters=adapter_parameters, framework_GFLOPs=framework_flops or None,
                GFLOPs_scope="Ultralytics/THOP estimate; functional operations may be omitted",
                forward=forward, detector=detector, adapter=adapter, preprocess_forward_nms=pipeline_results,
                pipeline_scope="In-memory BGR letterbox and RGB, host to GPU, FP32 forward, NMS and detections to CPU; excludes disk IO",
                peak_forward=peak_forward, peak_pipeline=peak_pipeline)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--lab", type=Path, default=LAB)
    args = parser.parse_args()
    run = args.run
    if json.loads((run / "complete.json").read_text())["epochs"] != 100:
        raise RuntimeError("Only formal 100-epoch runs are eligible")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    weights = run / "best.pt"
    state = torch.load(weights, map_location="cpu", weights_only=False)
    model = P2Model(state["arm"])
    model.load_state_dict(state["ema"], strict=True)
    model.eval().to(device)
    _, val, _ = datasets(args.lab, config(state["seed"]), training=False)
    truth = coco_data(val)
    out = run / "posteval"
    out.mkdir(exist_ok=True)
    clean, _ = validate(model, loader(val, 0), truth, device)
    deltas = {}
    for family, profiles in PROFILES.items():
        for tier in range(len(profiles)):
            key = family + "_" + str(tier + 1)
            metrics, preds = validate(model, loader(val, 0), truth, device, perturbation(family, tier))
            write_json(out / ("predictions_" + key + ".json"), preds)
            deltas[key] = dict(absolute=metrics, delta_AP=metrics["AP"] - clean["AP"])
            print(f"{state['arm']} {key} AP={metrics['AP']:.5f}", flush=True)
    mean = statistics.mean(row["absolute"]["AP"] for row in deltas.values())
    write_json(out / "robustness.json", dict(
        checkpoint_sha256=sha(weights), epoch=state["epoch"], synthetic=True, profiles=PROFILES,
        profile_seed=PROFILE_SEED, clean=clean, conditions=deltas, mean_degraded_AP=mean, mean_delta_AP=mean-clean["AP"]))
    write_json(out / "efficiency.json", efficiency(model, val, device))


if __name__ == "__main__":
    main()
