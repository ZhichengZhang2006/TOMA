"""Run only the complete DUO-Task model on the local GPU."""
import argparse
import json
import os
import platform
import sys
from pathlib import Path

os.environ.setdefault("YOLO_AUTOINSTALL","false")
os.environ.setdefault("YOLO_OFFLINE","true")
os.environ.setdefault("WANDB_MODE","disabled")
import torch
import ultralytics
import yaml
from ultralytics import YOLO

from duo_trainer import build_trainer
from evaluation import final_evaluation


def digest(path):
    import hashlib
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--batch",type=int,default=2)
    args=parser.parse_args()
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires the checked local CUDA GPU.")
    if not Path("reports/data_ready.json").is_file():
        raise RuntimeError("Run prepare_data.py before training.")
    data="data/duo/data.yaml"
    if args.smoke:
        smoke_root=Path("data/smoke")
        smoke_root.mkdir(parents=True,exist_ok=True)
        for split,limit in (("train",16),("val",8)):
            paths=sorted((Path("data/duo/images")/split).glob("*.jpg"))[:limit]
            (smoke_root/f"{split}.txt").write_text("\n".join(str(p.resolve()) for p in paths)+"\n",encoding="utf-8")
        config=yaml.safe_load(Path(data).read_text())
        config.update(train=str((smoke_root/"train.txt").resolve()),val=str((smoke_root/"val.txt").resolve()))
        (smoke_root/"data.yaml").write_text(yaml.safe_dump(config),encoding="utf-8")
        data=str(smoke_root/"data.yaml")
    name="full_smoke" if args.smoke else "full"
    overrides=dict(model="weights/yolo11n.pt",data=data,epochs=1 if args.smoke else 100,
                   imgsz=640,batch=args.batch,nbs=8,device=0,workers=2,amp=False,
                   optimizer="AdamW",lr0=0.001,lrf=0.01,momentum=0.9,weight_decay=0.0005,
                   warmup_epochs=0 if args.smoke else 3,cos_lr=True,seed=42,deterministic=True,
                   project="runs",name=name,exist_ok=True,patience=0,save=True,save_period=10,
                   mosaic=0.0,mixup=0.0,copy_paste=0.0,hsv_h=0.0,hsv_s=0.0,hsv_v=0.0,
                   translate=0.1,scale=0.5,fliplr=0.5,degrees=0.0,shear=0.0,perspective=0.0,
                   close_mosaic=0,plots=True,cache=False,val=True,pretrained=True,
                   rect=False,half=False,conf=0.001,iou=0.7,max_det=300,verbose=True)
    destination=Path("runs")/name
    if args.resume:
        overrides.update(model=str(destination/"weights/last.pt"),resume=str(destination/"weights/last.pt"))
    elif (destination/"weights/last.pt").exists():
        raise FileExistsError("Training directory already has a checkpoint. Use --resume.")
    provenance=dict(python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
                    ultralytics=ultralytics.__version__,gpu=torch.cuda.get_device_name(0),
                    options=overrides,training_precision="BF16 autocast inside full model; native scaler disabled",
                    schedule="epochs 1-5 detection/routing, epochs 6-15 progressive consistency, epochs 16-100 all objectives",
                    label_mapping={"1":"holothurian","2":"echinus","3":"scallop","4":"starfish"},
                    source_sha256={p.name:digest(p) for p in Path(".").glob("*.py")},
                    pretrained_sha256=digest("weights/yolo11n.pt"),
                    data_audit_sha256=digest("reports/data_ready.json"))
    Path(f"reports/{name}_protocol.json").write_text(json.dumps(provenance,indent=2),encoding="utf-8")
    trainer=build_trainer(overrides,smoke=args.smoke)
    try:
        trainer.train()
        elapsed_path=Path("reports/full_train_complete.json")
        if not args.smoke:
            import csv
            with (destination/"results.csv").open(encoding="utf-8",newline="") as stream:
                epochs=list(csv.DictReader(stream))
            elapsed_path.write_text(json.dumps(dict(epochs=len(epochs),best=str(trainer.best)),indent=2))
        if not args.smoke:
            final_evaluation(trainer.best)
            Path("reports/status.json").write_text(json.dumps(dict(stage="complete",epochs=100,
                                                                  best=str(trainer.best)),indent=2))
    except torch.cuda.OutOfMemoryError:
        Path("reports/status.json").write_text(json.dumps(dict(stage="out_of_memory",run=str(destination)),indent=2))
        raise
    except Exception as exc:
        Path("reports/status.json").write_text(json.dumps(dict(stage="failed",error=str(exc),
                                                              run=str(destination)),indent=2))
        raise


if __name__=="__main__":
    main()

