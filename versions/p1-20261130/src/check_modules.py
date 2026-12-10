"""Module checks for differentiability, routing and aligned consistency."""
import json
from pathlib import Path

import torch
from ultralytics.cfg import get_cfg

from duo_task_modules import TaskMultibandAdapter, boxes_to_heatmap, underwater_counterfactual
from duo_model import DUODetectionModel


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    adapter=TaskMultibandAdapter()
    image=torch.rand(2,3,65,79)
    output,aux=adapter(image)
    torch.testing.assert_close(output,image,rtol=0,atol=5e-7)
    assert torch.allclose(aux["q"],torch.full_like(aux["q"],torch.sigmoid(torch.tensor(-4.0))))
    boxes=[torch.tensor([[2,4.,8.,20.,25.]]),torch.empty(0,5)]
    target=boxes_to_heatmap(boxes,2,65,79,"cpu")
    assert target.shape==(2,1,17,20) and target[0].max()==1 and target[1].sum()==0
    viewed=underwater_counterfactual(image,strength=0)
    torch.testing.assert_close(viewed,image,rtol=0,atol=0)
    model=DUODetectionModel(nc=4,verbose=False)
    model.args=get_cfg()
    model.criterion=model.init_criterion()
    weak=[torch.zeros(1,68,h,h) for h in (4,2,1)]
    for feature in weak:
        feature[:,65]=8
    strong=[feature.clone() for feature in weak]
    for feature in strong:
        feature[:,65]=6
        feature.requires_grad_()
    gt=[torch.tensor([[1.,0.,0.,640.,640.]])]
    value,matches=model.prediction_consistency(weak,strong,gt,(640,640))
    assert matches>0 and torch.isfinite(value)
    value.backward()
    assert any(t.grad.abs().sum()>0 for t in strong)
    empty=[torch.empty(0,5)]
    value,matches=model.prediction_consistency(weak,strong,empty,(640,640))
    assert matches==0 and value==0
    weak[0][:,65]=-8
    cls_value,_=model.prediction_consistency(weak,strong,gt,(640,640))
    assert torch.isfinite(cls_value)
    report=dict(identity_odd_sizes=True,q_prior_checked=True,empty_boxes=True,
                zero_strength_identity=True,prediction_match_gradients=True,
                empty_foreground_prediction_guard=True,adapter_parameters=sum(p.numel() for p in adapter.parameters()))
    Path("reports/module_checks.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report)


if __name__=="__main__":
    main()

