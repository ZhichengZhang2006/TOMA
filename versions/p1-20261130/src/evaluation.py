"""Full-model held-out testing and official COCO metrics."""
import csv
import json
import statistics
import time
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import duo_model


def final_evaluation(best):
    rows=list(csv.DictReader(Path("runs/full/results.csv").open(encoding="utf-8")))
    if len(rows)!=100:
        raise ValueError("Full training budget is incomplete.")
    model=YOLO(str(best))
    result=model.val(data="data/duo/data.yaml",split="test",imgsz=640,batch=2,device=0,
                     half=False,conf=0.001,iou=0.7,max_det=300,save_json=True,plots=True,
                     project="runs",name="test_full",exist_ok=True,workers=0)
    test_directory=Path("runs/test_full")
    prediction_path=test_directory/"predictions.json"
    predictions=json.loads(prediction_path.read_text())
    coco=COCO("/home/user/UnderWaterDataset/DUO/annotations/instances_test.json")
    for item in predictions:
        item["image_id"]=int(str(item["image_id"]).split("_")[-1])
    converted=test_directory/"predictions_coco.json"
    converted.write_text(json.dumps(predictions),encoding="utf-8")
    dt=coco.loadRes(str(converted))
    evaluator=COCOeval(coco,dt,"bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    names=("AP","AP50","AP75","AP_small","AP_medium","AP_large","AR1","AR10","AR100","AR_small","AR_medium","AR_large")
    report=dict(ultralytics=result.results_dict,coco=dict(zip(names,evaluator.stats.tolist())),
                parameters=sum(p.numel() for p in model.model.parameters()),
                adapter_parameters=sum(p.numel() for p in model.model.adapter.parameters()),
                GFLOPs=get_flops(model.model,imgsz=640),class_ap={})
    precision=evaluator.eval["precision"]
    for index,cat in enumerate(coco.getCatIds()):
        table=precision[:,:,index,0,2]
        values=table[table>-1]
        report["class_ap"][coco.cats[cat]["name"]]=float(values.mean())
    network=model.model.float().cuda().eval()
    tensor=torch.rand(1,3,640,640,device="cuda")
    timings=[]
    with torch.inference_mode():
        for i in range(70):
            torch.cuda.synchronize()
            start=time.perf_counter()
            network(tensor)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            if i>=20:
                timings.append(elapsed)
    report["inference_640_fp32"]=dict(p50_ms=statistics.median(timings),
                                          p95_ms=sorted(timings)[47],
                                          fps=1000/statistics.mean(timings),
                                          scope="Full adapter + detector forward, batch 1, excludes IO and NMS")
    Path("reports/full_test.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    lines=["# DUO 完整模型实验", "", "完整模型训练 100 轮，并在封存的官方测试集评分。", "",
           "| 指标 | 数值 |","|---|---:|"]
    lines.extend(f"| {key} | {value:.6f} |" for key,value in report["coco"].items())
    lines.extend(["","每类 AP、参数量和完整模型推理时间见 full_test.json。"])
    Path("reports/REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")

