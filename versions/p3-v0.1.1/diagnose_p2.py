"""Fixed historical checkpoint diagnostics on the frozen validation split."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.ops import box_iou
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.tal import make_anchors

from duo_task_modules import underwater_counterfactual
from p2_model import P2Model
from protocol import (CLASSES, LAB, P1_HASH, coco_data, coco_score, config, datasets, detections_in_batch,
                      image_id, loader, predictions_in_coco, sha, to_device, write_json)

INTERVENTIONS = {"D0": "normal", "D1": "bypass", "D2": "color", "D3": "mean", "D4": "shuffle"}


def input_size(box):
    w, h = (box[2:] - box[:2]).tolist()
    area = w * h
    label = "small" if area < 32 ** 2 else "medium" if area < 96 ** 2 else "large"
    return label, w, h


def summarize(values):
    if not values:
        return dict(n=0)
    return dict(n=len(values), mean=float(np.mean(values)), p10=float(np.quantile(values, 0.1)),
                p50=float(np.quantile(values, 0.5)), p90=float(np.quantile(values, 0.9)))


def raw_outputs(model, output):
    decoded, levels = output
    criterion = model.criterion
    anchors, strides = make_anchors(levels, model.stride, 0.5)
    return anchors * strides, decoded[:, 4:4 + criterion.nc].permute(0, 2, 1), levels


def coverage(model, weak, strong, boxes):
    centers, pw, _ = raw_outputs(model, weak)
    _, ps, _ = raw_outputs(model, strong)
    bw = weak[0][:, :4].permute(0, 2, 1)
    bs = strong[0][:, :4].permute(0, 2, 1)
    bw = torch.cat((bw[..., :2] - bw[..., 2:] / 2, bw[..., :2] + bw[..., 2:] / 2), dim=2)
    bs = torch.cat((bs[..., :2] - bs[..., 2:] / 2, bs[..., :2] + bs[..., 2:] / 2), dim=2)
    intersection = (torch.minimum(bw[..., 2:], bs[..., 2:]) - torch.maximum(bw[..., :2], bs[..., :2])).clamp_min(0).prod(2)
    union = (bw[..., 2:] - bw[..., :2]).prod(2) + (bs[..., 2:] - bs[..., :2]).prod(2) - intersection
    iou = intersection / union.clamp_min(1e-6)
    cw, clw = pw.max(2)
    cs, cls = ps.max(2)
    masks = (cw >= 0.5) & (cs >= 0.5) & (clw == cls) & (iou >= 0.5)
    scale = bw.new_tensor([640, 640, 640, 640])
    location_loss = (1 - iou) + ((bs - bw).abs() / scale).mean(2)
    cls_loss = F.binary_cross_entropy(ps.clamp(1e-5, 1-1e-5), pw, reduction="none").mean(2)
    rows, counts = [], Counter()
    for i, gt in enumerate(boxes):
        if not len(gt):
            counts["pre_foreground"] += int(masks[i].sum())
            counts["background_before_foreground"] += int(masks[i].sum())
            rows.append([])
            continue
        labels, xyxy = gt[:, :1].long(), gt[:, 1:]
        inside = ((centers[None] >= xyxy[:, None, :2]) & (centers[None] <= xyxy[:, None, 2:])).all(2)
        foreground = inside.any(0)
        candidate = masks[i] & foreground
        weak_iou = box_iou(xyxy, bw[i])
        strong_iou = box_iou(xyxy, bs[i])
        association = weak_iou.masked_fill(~(inside & (labels == clw[i]) & candidate[None]), -1)
        scores, owners = association.max(0)
        attributed = scores >= 0.5
        counts["pre_foreground"] += int(masks[i].sum())
        counts["background_before_foreground"] += int((masks[i] & ~foreground).sum())
        counts["accepted"] += int(candidate.sum())
        counts["attributed"] += int(attributed.sum())
        hard_scores = (ps[i, :, labels.view(-1)].T).masked_fill(~(inside & (strong_iou >= 0.5)), 0)
        per_gt = []
        for j in range(len(gt)):
            selector = attributed & (owners == j)
            count = int(selector.sum())
            per_gt.append(dict(accepted=count, strong_max_score=float(hard_scores[j].max()),
                               attributed_loss_sum=float((cls_loss[i] + location_loss[i])[selector].sum())))
        rows.append(per_gt)
    counts["empty_microbatch"] = int(counts["accepted"] == 0)
    counts["microbatches"] = 1
    return rows, counts


def routing_rows(aux, boxes, p3_shape, paths, batch):
    q = aux["q"].squeeze(1)
    detail = aux["detail"].abs().mean(1)
    valid_h, valid_w = q.shape[1:]
    height, width = p3_shape
    xx = torch.arange(valid_w, device=q.device) + 0.5
    yy = torch.arange(valid_h, device=q.device) + 0.5
    px = (torch.arange(width, device=q.device) + 0.5) * valid_w / width
    py = (torch.arange(height, device=q.device) + 0.5) * valid_h / height
    hx = (torch.arange(aux["q_logit"].shape[-1], device=q.device) + 0.5) * 4
    hy = (torch.arange(aux["q_logit"].shape[-2], device=q.device) + 0.5) * 4
    output = []
    for i, gt in enumerate(boxes):
        if len(gt):
            xyxy = gt[:, 1:]
            x1, y1, x2, y2 = xyxy.unbind(1)
            canvas = ((xx >= x1[:, None]) & (xx <= x2[:, None]))[:, None, :] & (
                (yy >= y1[:, None]) & (yy <= y2[:, None]))[:, :, None]
            padx = (x2 - x1) * 0.25
            pady = (y2 - y1) * 0.25
            expanded = ((xx >= (x1 - padx)[:, None]) & (xx <= (x2 + padx)[:, None]))[:, None, :] & (
                (yy >= (y1 - pady)[:, None]) & (yy <= (y2 + pady)[:, None]))[:, :, None]
            background = ~canvas.any(0)
            left, top = batch["ratio_pad"][i][1]
            shape = batch["ori_shape"][i]
            ratio_x, ratio_y = batch["ratio_pad"][i][0]
            content = (xx >= left) & (xx < left + shape[1] * ratio_x)
            content = content[None] & ((yy >= top) & (yy < top + shape[0] * ratio_y))[:, None]
            background &= content
            remote = background & ~expanded.any(0)
            remote_q = float(q[i][remote].mean()) if remote.any() else None
            remote_detail = float(detail[i][remote].mean()) if remote.any() else None
            for j, box in enumerate(xyxy):
                ring = expanded[j] & background
                scale, w, h = input_size(box)
                rows = dict(id=image_id(paths[i]), cls=int(gt[j, 0]), scale=scale, w=w, h=h,
                            p3=bool(((px >= box[0]) & (px <= box[2])).any() and ((py >= box[1]) & (py <= box[3])).any()),
                            heatmap_grid=bool(((hx >= box[0]) & (hx <= box[2])).any() and ((hy >= box[1]) & (hy <= box[3])).any()),
                            q_remote=remote_q, detail_remote=remote_detail)
                for name, mask in (("box", canvas[j]), ("ring", ring)):
                    rows["q_" + name] = float(q[i][mask].mean()) if mask.any() else None
                    rows["detail_" + name] = float(detail[i][mask].mean()) if mask.any() else None
                output.append(rows)
    return output


def error_rows(native, detections, boxes, paths):
    results = []
    score_cutoff = 0.25
    for i, gt in enumerate(boxes):
        labels = gt[:, 0].long()
        xyxy = gt[:, 1:]
        xywh = native[0][i, :4].T
        candidates = torch.cat((xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2), dim=1)
        p, c = native[0][i, 4:8].max(0)
        mask = p >= score_cutoff
        before = box_iou(xyxy, candidates[mask])
        post = detections[i][detections[i][:, 4] >= score_cutoff]
        after = box_iou(xyxy, post[:, :4])
        per_gt = ["missing_candidate"] * len(gt)
        used = set()
        unmatched = Counter()
        for j, prediction in enumerate(post):
            compatible = (after[:, j] >= 0.5) & (labels == int(prediction[5]))
            options = [int(k) for k in after[:, j].argsort(descending=True) if compatible[k]]
            remaining = next((index for index in options if index not in used), None)
            if remaining is not None:
                used.add(remaining)
                per_gt[remaining] = "matched"
            elif options:
                unmatched["duplicate"] += 1
            elif len(gt) and float(after[:, j].max()) >= 0.5:
                unmatched["wrong_class"] += 1
            elif len(gt) and float(after[:, j].max()) >= 0.1:
                unmatched["localization"] += 1
            else:
                unmatched["background"] += 1
        for j in range(len(gt)):
            if j in used:
                continue
            correct = c[mask] == labels[j]
            if ((before[j] >= 0.5) & correct).any():
                per_gt[j] = "duplicate_competition" if ((after[j] >= 0.5) & (post[:, 5] == labels[j])).any() else "postprocess_suppressed"
            elif (before[j] >= 0.5).any():
                per_gt[j] = "wrong_class"
            elif ((before[j] >= 0.1) & correct).any():
                per_gt[j] = "localization"
        results.append(dict(id=image_id(paths[i]), ground_truth=per_gt, unmatched=dict(unmatched)))
    return results


def group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        cls = CLASSES[row["cls"]]
        for key in ("all", cls, row["scale"], cls + "/" + row["scale"]):
            groups[key].append(row)
    results = {}
    for key, members in groups.items():
        count = len(members)
        result = dict(gt=count, independent_images=len({row["id"] for row in members}),
                      heatmap_grid_coverage=sum(row["heatmap_grid"] for row in members) / count,
                      p3_coverage=sum(row["p3"] for row in members) / count,
                      accepted_gt=sum(row["accepted"] > 0 for row in members),
                      gt_coverage=sum(row["accepted"] > 0 for row in members) / count,
                      gt_below_strong_confidence=sum(row["strong_max_score"] < 0.5 for row in members) / count,
                      attributed_loss_sum=sum(row["attributed_loss_sum"] for row in members),
                      error_types=dict(Counter(row["error"] for row in members)))
        for field in ("w", "h", "q_box", "q_ring", "q_remote", "detail_box", "detail_ring", "detail_remote", "accepted"):
            result[field] = summarize([row[field] for row in members if row[field] is not None])
        results[key] = result
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lab", type=Path, default=LAB)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    weights = args.lab / "runs/full/weights/best.pt"
    if sha(weights) != P1_HASH:
        raise ValueError("Historical checkpoint hash changed")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    _, val, _ = datasets(args.lab, config(42), training=False)
    truth = coco_data(val)
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    legacy = checkpoint["ema"] if checkpoint.get("ema") is not None else checkpoint["model"]
    model = P2Model("R6")
    model.load_state_dict(legacy.float().state_dict(), strict=True)
    model.args = config(42)
    model.to(device).eval()
    model.criterion = model.init_criterion()
    predictions = {key: [] for key in INTERVENTIONS}
    object_rows, image_rows = [], []
    totals = Counter()
    for index, batch in enumerate(loader(val, 0)):
        batch = to_device(batch, device)
        images, paths = batch["img"], batch["im_file"]
        boxes = model.boxes(batch)
        for key, option in INTERVENTIONS.items():
            model.intervention = option
            if key == "D0":
                corrected, aux = model.adapt(images, return_details=True)
                native = DetectionModel.predict(model, corrected)
            elif key == "D4":
                shuffled = [model.adapt(image[None], routing_seed=43210 + image_id(path))[0]
                            for image, path in zip(images, paths)]
                native = DetectionModel.predict(model, torch.cat(shuffled, dim=0))
            else:
                native = model(images)
            # NMS mutates slices of the decoded tensor. Keep raw boxes for error and matching diagnostics.
            detections = detections_in_batch(native[0].clone())
            predictions[key].extend(predictions_in_coco(detections, batch))
            if key == "D0":
                weak = native
                errors = error_rows(weak, detections, boxes, paths)
        model.intervention = "normal"
        with torch.random.fork_rng(devices=[0]):
            torch.cuda.manual_seed(720401 + index)
            strong = model(underwater_counterfactual(images, strength=1.0))
        const, counts = coverage(model, weak, strong, boxes)
        totals.update(counts)
        rows = iter(routing_rows(aux, boxes, weak[1][0].shape[-2:], paths, batch))
        for error, members in zip(errors, const):
            for j, record in enumerate(members):
                object_rows.append(dict(next(rows), **record, error=error["ground_truth"][j]))
        image_rows.extend(errors)
        if index % 20 == 0:
            print(f"legacy diagnostics {index + 1}/{len(val) // 4 + 1} microbatches", flush=True)
    if len(object_rows) != 5381:
        raise RuntimeError("Unexpected number of diagnostic GT boxes")
    scores = {}
    for key, pred in predictions.items():
        scores[key] = dict(original=coco_score(truth, pred), input640=coco_score(truth, pred, True))
        write_json(args.out / (key + "_predictions.json"), pred)
    write_json(args.out / "objects.json", object_rows)
    write_json(args.out / "images.json", image_rows)
    write_json(args.out / "diagnostics.json", dict(
        checkpoint_sha256=P1_HASH, intervention_metrics=scores, groups=group_rows(object_rows),
        candidate_counts=dict(totals), error_scoring=dict(score=0.25, iou_correct=0.5, iou_localization=0.1),
        gt_association="highest weak IoU >=0.5 among same-class GT containing anchor; assigned once",
        routing_ring="25% expanded bbox, excluding all GT and letterbox padding",
        loss_attribution="sum of raw class/IoU/regression consistency losses per assigned position; gradient not measured",
    ))


if __name__ == "__main__":
    main()
