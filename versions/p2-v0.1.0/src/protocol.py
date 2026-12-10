"""Shared input pipeline, reproducibility and COCO scoring."""
import contextlib
import hashlib
import io
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression

SIZE = 640
MICRO = 4
EFFECTIVE = 8
EPOCHS = 100
CLASSES = ("holothurian", "echinus", "scallop", "starfish")
INIT_HASH = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"
P1_HASH = "76f3f6bbbeef9b0fbb2ae96d559833214d5829717dd65f3fb4a9210963257af5"
AUDIT_HASH = "cfe780ff45d515dba84fb28c5628c0d9f47b403f6a29080f6d4985a80711ca85"
LAB = Path("/home/user/Dete-UIE")
ANNOTATIONS = Path("/home/user/UnderWaterDataset/DUO/annotations/instances_train.json")
ANNOTATIONS_HASH = "129a102dc8c09020e762889a961b9f2f9fed8aecaded42ccf85a8e0e0c3129ee"
COCO_NAMES = ("AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, content):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def save_torch(path, content):
    tmp = path.with_suffix(".tmp")
    torch.save(content, tmp)
    os.replace(tmp, path)


def config(seed):
    return get_cfg(overrides=dict(
        imgsz=SIZE, batch=MICRO, nbs=EFFECTIVE, epochs=EPOCHS, seed=seed, workers=2,
        deterministic=True, amp=False, rect=False, cache=False,
        optimizer="AdamW", lr0=0.001, lrf=0.01, momentum=0.9, weight_decay=0.0005,
        warmup_epochs=3.0, cos_lr=True, mosaic=0.0, mixup=0.0, copy_paste=0.0,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, translate=0.1, scale=0.5, fliplr=0.5,
        degrees=0.0, shear=0.0, perspective=0.0, close_mosaic=0,
        conf=0.001, iou=0.7, max_det=300, plots=False,
    ))


def datasets(lab, cfg, training=True):
    source = lab / "data/duo/data.yaml"
    recorded = yaml.safe_load(source.read_text())
    expected = list(CLASSES)
    names = recorded["names"]
    actual = list(names.values()) if isinstance(names, dict) else list(names)
    if actual != expected:
        raise ValueError("Unexpected dataset class IDs: " + repr(actual))
    data = check_det_dataset(str(source), autodownload=False)
    val = build_yolo_dataset(cfg, data["val"], MICRO, data, mode="val", rect=False, stride=32)
    train = build_yolo_dataset(cfg, data["train"], MICRO, data, mode="train", rect=False, stride=32) if training else None
    if len(val) != 631 or (train is not None and len(train) != 5676):
        raise ValueError("Frozen split size differs")
    return train, val, data


def image_id(path):
    prefix, number = Path(path).stem.rsplit("_", 1)
    if prefix != "train":
        raise ValueError("Validation/training must use official train IDs")
    return int(number)


def split_manifest(dataset):
    entries = []
    for image, label in zip(dataset.im_files, dataset.label_files):
        label_path = Path(label)
        entries.append((image_id(image), sha(label_path) if label_path.exists() else None))
    return entries


def indices_for_epoch(length, seed):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(length, generator=generator).tolist()
    padding = -length % EFFECTIVE
    return indices + indices[:padding]


def seed_worker(worker):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    dataset = torch.utils.data.get_worker_info().dataset
    for transform in dataset.transforms.transforms:
        albumentations = getattr(transform, "transform", None)
        if hasattr(albumentations, "set_random_seed"):
            albumentations.set_random_seed(seed)


def loader(dataset, seed, training=False):
    sampler = indices_for_epoch(len(dataset), seed) if training else None
    return DataLoader(dataset, batch_size=MICRO, sampler=sampler, num_workers=2, pin_memory=True,
                      collate_fn=dataset.collate_fn, generator=torch.Generator().manual_seed(seed),
                      worker_init_fn=seed_worker)


def to_device(batch, device):
    for key in ("img", "cls", "bboxes", "batch_idx"):
        batch[key] = batch[key].to(device, non_blocking=True)
    batch["img"] = batch["img"].float().div_(255)
    return batch


def coco_data(dataset, annotations=ANNOTATIONS):
    index = {image_id(path) for path in dataset.im_files}
    if sha(annotations) != ANNOTATIONS_HASH:
        raise ValueError("Official training annotations do not match the frozen source")
    full = json.loads(Path(annotations).read_text())
    result = {key: full[key] for key in ("categories",)}
    result["info"] = full.get("info", {})
    result["images"] = [row for row in full["images"] if row["id"] in index]
    result["annotations"] = [row for row in full["annotations"] if row["image_id"] in index]
    if len(result["images"]) != 631 or len(result["annotations"]) != 5381:
        raise ValueError("Unexpected frozen COCO validation subset")
    if [row["name"] for row in sorted(result["categories"], key=lambda x: x["id"])] != list(CLASSES):
        raise ValueError("Unexpected COCO categories")
    return result


def coco_score(ground_truth, predictions, scale640=False):
    dataset = ground_truth
    if scale640:
        factors = {row["id"]: (SIZE / max(row["height"], row["width"])) ** 2 for row in ground_truth["images"]}
        dataset = dict(ground_truth, annotations=[dict(row, area=row["area"] * factors[row["image_id"]])
                                                 for row in ground_truth["annotations"]])
    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = dataset
        truth.createIndex()
        if predictions:
            detections = truth.loadRes([dict(row) for row in predictions])
            if scale640:
                for row in detections.anns.values():
                    row["area"] *= factors[row["image_id"]]
        else:
            detections = COCO()
            detections.dataset = dict(dataset, annotations=[])
            detections.createIndex()
        scores = COCOeval(truth, detections, iouType="bbox")
        scores.params.maxDets = [1, 10, 100]
        scores.evaluate()
        scores.accumulate()
        scores.summarize()
    output = {name: float(score) for name, score in zip(COCO_NAMES, scores.stats)}
    for position, name in enumerate(CLASSES):
        valid = scores.eval["precision"][:, :, position, 0, 2]
        output[name] = float(valid[valid >= 0].mean()) if (valid >= 0).any() else None
    return output


def detections_in_batch(output):
    return non_max_suppression(output, conf_thres=0.001, iou_thres=0.7, max_det=300, nc=4)


def predictions_in_coco(detections, batch):
    output = []
    for i, detection in enumerate(detections):
        boxes = ops.scale_boxes(batch["img"].shape[2:], detection[:, :4].clone(),
                                batch["ori_shape"][i], ratio_pad=batch["ratio_pad"][i])
        boxes = ops.xyxy2xywh(boxes)
        boxes[:, :2] -= boxes[:, 2:] / 2
        combined = torch.cat((boxes, detection[:, 4:]), dim=1).cpu().tolist()
        iid = image_id(batch["im_file"][i])
        output.extend(dict(image_id=iid, category_id=int(row[5]) + 1, bbox=row[:4], score=row[4])
                      for row in combined)
    return output


@torch.inference_mode()
def validate(model, dataloader, ground_truth, device, transform=None):
    model.eval()
    predictions = []
    for batch in dataloader:
        batch = to_device(batch, device)
        images = batch["img"] if transform is None else transform(batch["img"], batch["im_file"])
        output = model(images)
        detections = detections_in_batch(output)
        predictions.extend(predictions_in_coco(detections, batch))
    return coco_score(ground_truth, predictions), predictions
