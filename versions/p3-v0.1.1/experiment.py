"""P3: learn a deployable enhancer from detection-ranked candidate images."""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import box_iou
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.data.augment import LetterBox
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.nms import non_max_suppression
import protocol
import train_p2
from p2_model import P2Model

ROOT = protocol.LAB
DATA = ROOT / "data/duo"
OUT = ROOT / "runs/p3-v0.1.0"
NAMES = ["raw", "gray_world", "local_contrast", "gamma", "color_detail"]
DEVICE = "cuda"


def candidates(x):
    mean = x.mean((2, 3), keepdim=True)
    balanced = (x * (mean.mean(1, keepdim=True) / mean.clamp_min(.025)).clamp(.72, 1.55)).clamp(0, 1)
    # Local luminance detail is shared across RGB to limit color ringing.
    lum = x.mean(1, keepdim=True)
    detail = lum - F.avg_pool2d(F.pad(lum, (3, 3, 3, 3), mode="replicate"), 7, 1)
    return torch.stack((x, balanced, (x + .75 * detail).clamp(0, 1),
                        x.clamp_min(1e-8).pow(.82), (balanced + .65 * detail).clamp(0, 1)), 1)


class Enhancer(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(9, 24, 3, padding=1), nn.SiLU(),
                                  nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(), nn.Conv2d(24, len(NAMES), 1))

    def forward(self, x):
        small = F.adaptive_avg_pool2d(x, (16, 16))
        mean = small.mean((2, 3), keepdim=True).expand_as(small)
        local = F.avg_pool2d(small, 3, 1, 1, count_include_pad=False)
        logits = self.gate(torch.cat((small, mean, small-local), 1))
        weights = F.interpolate(logits, x.shape[-2:], mode="bilinear", align_corners=False).softmax(1)
        return (candidates(x) * weights[:, :, None]).sum(1)


def load_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(str(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def tensor(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().div_(255)


def teacher(arm):
    state = torch.load(ROOT / "runs/p2" / (arm+"_seed42") / "best.pt", map_location="cpu")
    model = P2Model(arm)
    model.load_state_dict(state["ema"])
    return model.eval().requires_grad_(False).cuda()


def quality(pred, boxes, cls):
    xyxy = xywh2xyxy(pred[:4].T)
    overlap = box_iou(boxes, xyxy)
    confidence = pred[4:][cls]
    # Best confidence x IoU per object, equal weight per class within image.
    hit = (overlap * confidence).amax(1)
    score = torch.stack([hit[cls == c].mean() for c in cls.unique()]).mean()
    background = overlap.amax(0) < .1
    if background.any():
        false_scores = pred[4:, background].amax(0)
        score = score - .1 * false_scores.topk(min(20, false_scores.numel())).values.mean()
    return score


@torch.inference_mode()
def rank():
    from collections import Counter
    judges = [teacher("R0"), teacher("R2")]
    dest = OUT / "references.jsonl"
    done = {r["image"] for r in rows(dest)}
    counts = Counter()
    files = sorted((DATA / "images/train").glob("*.jpg"))
    if len(files) != 5676:
        raise ValueError(len(files))
    with dest.open("a", buffering=1) as log:
        for i, path in enumerate(files):
            if path.name in done:
                continue
            rgb = load_rgb(path)
            h, w = rgb.shape[:2]
            ratio = 640 / max(h, w)
            rh, rw = round(h * ratio), round(w * ratio)
            top, left = round((640-rh)/2-.1), round((640-rw)/2-.1)
            x = tensor(cv2.resize(rgb, (rw, rh))).cuda()[None]
            views = candidates(x)[0]
            views = F.pad(views, (left, 640-rw-left, top, 640-rh-top), value=114/255)
            label = DATA / "labels/train" / (path.stem+".txt")
            labels = np.loadtxt(str(label), dtype=np.float32).reshape(-1, 5) if label.exists() else np.empty((0,5))
            scores = []
            if len(labels):
                gt = torch.as_tensor(labels, device=DEVICE)
                boxes = xywh2xyxy(gt[:,1:] * gt.new_tensor([rw,rh,rw,rh])) + gt.new_tensor([left,top,left,top])
                for judge in judges:
                    preds = judge(views)[0]
                    scores.append(torch.stack([quality(v,boxes,gt[:,0].long()) for v in preds]).tolist())
            winner = int(np.mean(scores, axis=0).argmax()) if scores else 0
            log.write(json.dumps(dict(image=path.name, winner=winner, scores=scores))+"\n")
            counts[NAMES[winner]] += 1
            if i % 100 == 0:
                print("reference", i+1, len(files), dict(counts), flush=True)


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s] if path.exists() else []


class ReferenceSet(torch.utils.data.Dataset):
    def __init__(self):
        self.items = rows(OUT/"references.jsonl")
        if len(self.items) != 5676 or len({x["image"] for x in self.items}) != 5676:
            raise ValueError("Incomplete reference set")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        rgb = cv2.resize(load_rgb(DATA/"images/train"/item["image"]), (256,256), interpolation=cv2.INTER_AREA)
        return tensor(rgb), item["winner"]


def fit():
    model = Enhancer().cuda()
    # R0 backbone up to stride 8 supplies the feature-distance term.
    features = teacher("R0").model[:5].eval()
    ds = ReferenceSet()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim,100)
    last = OUT/"enhancer.pt"
    start = 0
    if last.exists():
        state = torch.load(last)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = state["epoch"]
    for ep in range(start,100):
        gen = torch.Generator().manual_seed(42+ep)
        batches = torch.utils.data.DataLoader(ds,16,shuffle=True,generator=gen,num_workers=4,pin_memory=True)
        total = 0.
        for x, idx in batches:
            x = x.cuda()
            with torch.no_grad():
                ref = candidates(x)[torch.arange(len(x),device=DEVICE),idx.to(DEVICE)]
                target = features(ref)
            enhanced = model(x)
            loss = F.l1_loss(enhanced,ref) + .1*F.l1_loss(features(enhanced),target)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total += loss.item()*len(x)
        scheduler.step()
        protocol.save_torch(last, dict(epoch=ep+1, model=model.state_dict(), optimizer=optim.state_dict(), scheduler=scheduler.state_dict()))
        print("enhancer epoch",ep+1,"loss",total/len(ds),flush=True)


@torch.inference_mode()
def export():
    model = Enhancer().cuda().eval()
    ckpt = torch.load(OUT/"enhancer.pt")
    assert ckpt["epoch"] == 100
    model.load_state_dict(ckpt["model"])
    folder = OUT/"enhanced"
    for split in ("train","val","test"):
        path = folder/"images"/split
        path.mkdir(parents=True,exist_ok=True)
        for src in sorted((DATA/"images"/split).glob("*.jpg")):
            dest = path/(src.stem+".png")
            if dest.exists():
                continue
            x = tensor(load_rgb(src)).cuda()[None]
            rgb = model(x)[0].permute(1,2,0).mul(255).round().byte().cpu().numpy()
            tmp = dest.with_suffix(".tmp.png")
            if not cv2.imwrite(str(tmp), cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,2]):
                raise OSError(str(tmp))
            os.replace(tmp,dest)
        print("export",split,flush=True)
    import yaml
    lab = folder/"labels"
    lab.mkdir(exist_ok=True)
    for split in ("train","val","test"):
        if not (lab/split).exists():
            (lab/split).symlink_to(DATA/"labels"/split,target_is_directory=True)
    cfg = yaml.safe_load((DATA/"data.yaml").read_text())
    cfg["path"] = str(folder)
    (folder/"data.yaml").write_text(yaml.safe_dump(cfg))


def per_image_nms(output):
    pred = output[0] if isinstance(output,(tuple,list)) else output
    return [non_max_suppression(x[None].clone(),conf_thres=.001,iou_thres=.7,max_det=300,nc=4)[0] for x in pred]


def enhanced_sets(lab,cfg,training=True):
    data = check_det_dataset(str(OUT/"enhanced/data.yaml"),autodownload=False)
    def make(split):
        return build_yolo_dataset(cfg,data[split],4,data,mode=split,rect=False,stride=32)
    return make("train") if training else None, make("val"), data


@torch.inference_mode()
def compare():
    protocol.detections_in_batch = per_image_nms
    for arm,root,statepath in (("raw", DATA, ROOT/"runs/p2/R0_seed42/best.pt"),
                               ("enhanced",OUT/"enhanced",OUT/"detector/best.pt")):
        state = torch.load(statepath,map_location="cpu")
        model = P2Model("R0").cuda().eval()
        model.load_state_dict(state["ema"])
        data = check_det_dataset(str(root/"data.yaml"),autodownload=False)
        for split in ("val","test"):
            dataset = build_yolo_dataset(protocol.config(42),data[split],4,data,mode="val",rect=False,stride=32)
            if split == "val":
                gt = protocol.coco_data(dataset)
            else:
                gt = json.loads((protocol.ANNOTATIONS.parent/"instances_test.json").read_text())
            preds = []
            seen = set()
            for batch in protocol.loader(dataset,0):
                batch = protocol.to_device(batch,DEVICE)
                det = per_image_nms(model(batch["img"]))
                original = batch["im_file"]
                ids = [int(Path(p).stem.rsplit("_",1)[1]) for p in original]
                seen.update(ids)
                batch["im_file"] = ["train_"+str(i)+".jpg" for i in ids]
                preds.extend(protocol.predictions_in_coco(det,batch))
            assert seen == {r["id"] for r in gt["images"]}
            protocol.write_json(OUT/(arm+"_"+split+".json"),dict(epoch=state["epoch"],images=len(seen),sha256=protocol.sha(statepath),metrics=protocol.coco_score(gt,preds)))


if __name__ == "__main__":
    stage = argparse.ArgumentParser()
    stage.add_argument("stage",choices=["rank","fit","export","detect","compare"])
    stage = stage.parse_args().stage
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(0)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    if stage == "detect":
        train_p2.datasets = enhanced_sets
        protocol.detections_in_batch = per_image_nms
        sys.argv = ["train_p2.py","R0","--out",str(OUT/"detector")]
        train_p2.main()
    else:
        dict(rank=rank,fit=fit,export=export,compare=compare)[stage]()
