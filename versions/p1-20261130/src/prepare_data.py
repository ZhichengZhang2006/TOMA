"""Validate COCO DUO and derive train/validation split from perceptual groups."""
import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

ROOT = Path("D:/DataSet/DUO/DUO")
TARGET = Path("data/duo")
NAMES = ["holothurian", "echinus", "scallop", "starfish"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def inspect(item):
    split, record = item
    path = ROOT / "images" / split / record["file_name"]
    with Image.open(path) as image:
        image.load()
        if image.size != (record["width"], record["height"]):
            raise ValueError(f"COCO image size differs from image: {path}")
        thumb = np.asarray(image.convert("L").resize((32, 32)), dtype=np.float32)
        dct = cv2.dct(thumb)[:8,:8].flatten()
        bits = dct > np.median(dct[1:])
        bits[0] = False
        phash = sum(int(bit) << i for i, bit in enumerate(bits))
    return dict(split=split, id=record["id"], path=str(path), sha256=digest(path), phash=phash)


class BKTree:
    def __init__(self):
        self.root = None

    def find(self, value, radius):
        found, pending = [], [self.root] if self.root else []
        while pending:
            key, payload, children = pending.pop()
            distance = bin(value ^ key).count("1")
            if distance <= radius:
                found.extend(payload)
            pending.extend(child for offset, child in children.items()
                           if distance-radius <= offset <= distance+radius)
        return found

    def add(self, value, payload):
        if self.root is None:
            self.root = [value, [payload], {}]
            return
        node = self.root
        while True:
            distance = bin(value ^ node[0]).count("1")
            if distance == 0:
                node[1].append(payload)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [payload], {}]
                return
            node = node[2][distance]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def main():
    reports = Path("reports")
    if (reports / "data_ready.json").exists():
        print("Data ready already exists.")
        return
    documents = {split: json.loads((ROOT/"annotations"/f"instances_{split}.json").read_text())
                 for split in ("train","test")}
    for doc in documents.values():
        assert {item["id"]: item["name"] for item in doc["categories"]} == dict(enumerate(NAMES,1))
    tasks = [(split, record) for split, doc in documents.items() for record in doc["images"]]
    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(inspect, tasks))
    train = [row for row in records if row["split"] == "train"]
    test = [row for row in records if row["split"] == "test"]
    parent = {row["id"]: row["id"] for row in train}

    def find(key):
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    tree, test_tree = BKTree(), BKTree()
    for row in test:
        test_tree.add(row["phash"], row["id"])
    near_test, exact_test = [], {row["sha256"] for row in test}
    for row in train:
        if row["sha256"] in exact_test or test_tree.find(row["phash"], 4):
            near_test.append(row["id"])
        for other in tree.find(row["phash"], 4):
            parent[find(row["id"])] = find(other)
        tree.add(row["phash"], row["id"])
    groups = defaultdict(list)
    for row in train:
        groups[find(row["id"])].append(row["id"])
    blocked = set(near_test)
    allowed = [ids for ids in groups.values() if not blocked.intersection(ids)]
    excluded = {key for group in groups.values() if blocked.intersection(group) for key in group}
    rng = np.random.default_rng(42)
    rng.shuffle(allowed)
    val_ids = set()
    goal = round(sum(map(len, allowed)) * 0.1)
    for group in allowed:
        if len(val_ids) < goal:
            val_ids.update(group)
    train_ids = {row["id"] for row in train} - val_ids - excluded
    if len(train_ids) < 4000 or len(val_ids) < 300:
        raise ValueError("Unexpectedly large perceptual group exclusions. Review groups before continuing.")
    report = dict(names=NAMES, raw_images={k:len(v["images"]) for k,v in documents.items()},
                  raw_annotations={k:len(v["annotations"]) for k,v in documents.items()},
                  annotation_sha256={s:digest(ROOT/"annotations"/f"instances_{s}.json") for s in documents},
                  grouping="32px DCT perceptual hash, Hamming <=4 connected components, seed 42",
                  excluded_train_near_test=sorted(excluded), train_count=len(train_ids),val_count=len(val_ids),
                  test_count=len(test), limitations="Perceptual hashes approximate scene groups. Sequence IDs are unavailable.",
                  class_counts={}, ignored_annotations=[])
    class_counts = {}
    mapping = {}
    for split, doc in documents.items():
        lookup = defaultdict(list)
        for ann in doc["annotations"]:
            if ann.get("ignore",0) or ann.get("iscrowd",0):
                report["ignored_annotations"].append([split,ann["id"]])
                continue
            lookup[ann["image_id"]].append(ann)
        for image in doc["images"]:
            key = image["id"]
            dest_split = "test" if split=="test" else "val" if key in val_ids else "train" if key in train_ids else None
            if dest_split is None:
                continue
            width,height = image["width"],image["height"]
            labels = []
            for ann in lookup[key]:
                x,y,w,h = ann["bbox"]
                if not (w>0 and h>0 and x>=0 and y>=0 and x+w<=width+1 and y+h<=height+1):
                    raise ValueError(f"Invalid bbox in {split}/{key}: {ann}")
                x2,y2=min(x+w,width),min(y+h,height)
                labels.append(f"{ann['category_id']-1} {(x+x2)/2/width:.9f} {(y+y2)/2/height:.9f} {(x2-x)/width:.9f} {(y2-y)/height:.9f}")
                class_counts.setdefault(dest_split, Counter())[ann["category_id"]-1] += 1
            source = ROOT/"images"/split/image["file_name"]
            dest = TARGET/"images"/dest_split/f"{split}_{key}.jpg"
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                shutil.copyfile(source, dest)
            label_path=TARGET/"labels"/dest_split/(dest.stem+".txt")
            label_path.parent.mkdir(parents=True,exist_ok=True)
            label_path.write_text("\n".join(labels)+"\n",encoding="utf-8")
            mapping[dest.stem] = dict(source=source.as_posix(),source_id=key,source_split=split,
                                     group=find(key) if split=="train" else None)
    for split in ("train","val","test"):
        report["class_counts"][split] = [class_counts[split][i] for i in range(4)]
    descriptor=dict(path=str(TARGET.resolve()),train="images/train",val="images/val",test="images/test",
                    names=dict(enumerate(NAMES)))
    (TARGET/"data.yaml").write_text(yaml.safe_dump(descriptor,sort_keys=False),encoding="utf-8")
    with (reports/"image_audit.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(reports/"image_mapping.json",mapping)
    write_json(reports/"data_ready.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    main()

