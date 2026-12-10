"""Trainable multiband front-end integrated with the native YOLO11 loss."""
import math
from contextlib import nullcontext

import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.tal import make_anchors
from ultralytics.utils.ops import xywh2xyxy

from duo_task_modules import (TaskMultibandAdapter, boxes_to_heatmap, boxmap_loss,
                              class_frequency_weights, underwater_counterfactual,
                              box_feature_consistency, box_region_mask)

LOSS_NAMES = ("box_loss", "cls_loss", "dfl_loss", "boxmap", "feat_cons", "pred_cons", "adapter_reg")


class DUODetectionModel(DetectionModel):
    def __init__(self, cfg="yolo11n.yaml", ch=3, nc=4, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.adapter = TaskMultibandAdapter(width=64)
        self.register_buffer("frequency_weights", torch.ones(4))
        self.register_buffer("gradient_ema", torch.zeros(5))
        self.register_buffer("auxiliary_weights", torch.tensor([0.2, 0.05, 0.05, 0.01]))
        self.register_buffer("control_updates", torch.zeros((), dtype=torch.long))
        self.epoch_number = 0
        self.batch_number = 0
        self.last_diagnostics = {}
        self.epoch_diagnostics = {}
        self.epoch_samples = 0
        self.auxiliary_dominance = [0,0,0,0]
        self.disabled_auxiliaries = [False]*4
        self.bf16_training = True

    def _precision(self, x):
        return torch.autocast("cuda", dtype=torch.bfloat16) if self.training and self.bf16_training and x.is_cuda else nullcontext()

    def _branch(self, x, features=False):
        captured = []
        handle = self.model[16].register_forward_hook(lambda module, args, out: captured.append(out)) if features else None
        try:
            with self._precision(x):
                image, aux = self.adapter(x)
                prediction = super().predict(image.to(x.dtype))
        finally:
            if handle:
                handle.remove()
        return prediction, aux, captured[0] if captured else None

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        if not hasattr(self, "adapter"):
            return super().predict(x, profile, visualize, augment, embed)
        if augment:
            raise ValueError("This full-model protocol uses a single inference pass.")
        with self._precision(x):
            image, _ = self.adapter(x)
            return super().predict(image.to(x.dtype), profile, visualize, False, embed)

    def boxes(self, batch):
        h,w = batch["img"].shape[-2:]
        xyxy = xywh2xyxy(batch["bboxes"].float()) * batch["bboxes"].new_tensor([w,h,w,h])
        packed = torch.cat((batch["cls"].float().view(-1,1),xyxy),1)
        return [packed[batch["batch_idx"] == index] for index in range(len(batch["img"]))]

    def weighted_heatmap_loss(self, aux, boxes, shape):
        target = boxes_to_heatmap(boxes,len(boxes),*shape,aux["q_logit"].device)
        weight = torch.ones_like(target)
        for image_index, image_boxes in enumerate(boxes):
            for row in image_boxes:
                center = ((row[1:3]+row[3:5]) / 8).round().long()
                cx,cy = center[0].clamp(0,target.shape[-1]-1),center[1].clamp(0,target.shape[-2]-1)
                area = ((row[3]-row[1])*(row[4]-row[2])).clamp_min(1)
                scale = (32 / area.sqrt()).clamp(1,2)
                weight[image_index,0,cy,cx] = torch.maximum(
                    weight[image_index,0,cy,cx], self.frequency_weights[row[0].long()] * scale)
        probability = aux["q_logit"].float().sigmoid()
        positive = target.eq(1).float()
        loss_pos = -(probability.clamp(1e-6,1-1e-6).log())*(1-probability).square()*positive*weight
        loss_neg = -(1-probability).clamp(1e-6,1-1e-6).log()*probability.square()*(1-target).pow(4)
        return (loss_pos+0.75*loss_neg).mean()

    def prediction_consistency(self, weak, strong, boxes, shape, threshold=0.5):
        if isinstance(weak,tuple):
            weak, strong = weak[1], strong[1]
        raw_w = torch.cat([value.float().view(value.shape[0],self.criterion.no,-1) for value in weak],2)
        raw_s = torch.cat([value.float().view(value.shape[0],self.criterion.no,-1) for value in strong],2)
        distribution_w, logits_w = raw_w.split((self.criterion.reg_max*4,self.criterion.nc),1)
        distribution_s, logits_s = raw_s.split((self.criterion.reg_max*4,self.criterion.nc),1)
        anchors, strides = make_anchors(weak,self.stride,0.5)
        bw = self.criterion.bbox_decode(anchors,distribution_w.permute(0,2,1)).detach()*strides
        bs = self.criterion.bbox_decode(anchors,distribution_s.permute(0,2,1))*strides
        pw, ps = logits_w.permute(0,2,1).detach().sigmoid(),logits_s.permute(0,2,1).sigmoid()
        top_left=torch.maximum(bw[...,:2],bs[...,:2])
        bottom_right=torch.minimum(bw[...,2:],bs[...,2:])
        intersection=(bottom_right-top_left).clamp_min(0).prod(2)
        union=(bw[...,2:]-bw[...,:2]).clamp_min(0).prod(2)+(bs[...,2:]-bs[...,:2]).clamp_min(0).prod(2)-intersection
        iou=intersection/union.clamp_min(1e-6)
        foreground=torch.zeros_like(iou,dtype=torch.bool)
        centers=anchors*strides
        for index, gt in enumerate(boxes):
            for row in gt:
                foreground[index] |= ((centers[:,0]>=row[1]) & (centers[:,0]<=row[3]) &
                                      (centers[:,1]>=row[2]) & (centers[:,1]<=row[4]))
        accepted=(pw.amax(2)>=threshold)&(ps.detach().amax(2)>=threshold)&(pw.argmax(2)==ps.detach().argmax(2))
        accepted &= foreground & (iou.detach()>=0.5)
        if not accepted.any():
            return logits_s.sum()*0, accepted.float().sum()
        cls=F.binary_cross_entropy(ps[accepted].clamp(1e-5,1-1e-5),pw[accepted])
        scale=bs.new_tensor([shape[1],shape[0],shape[1],shape[0]])
        regression=((bs-bw).abs()/scale).mean(2)
        return cls+(1-iou[accepted]).mean()+regression[accepted].mean(), accepted.float().sum()

    def update_control(self, detection, auxiliaries):
        weight = self.adapter.head[-1].weight
        norms=[]
        for term in [detection,*auxiliaries]:
            gradient=torch.autograd.grad(term,weight,retain_graph=True,allow_unused=True)[0]
            norms.append(gradient.float().norm() if gradient is not None else detection.detach()*0)
        norms=torch.stack(norms).detach()
        if not torch.isfinite(norms).all():
            raise FloatingPointError("Nonfinite auxiliary control gradient")
        if self.control_updates.item()==0:
            self.gradient_ema.copy_(norms)
        else:
            self.gradient_ema.mul_(0.9).add_(norms,alpha=0.1)
        base=self.auxiliary_weights.new_tensor([0.2,0.05,0.05,0.01])
        cap=0.25*self.gradient_ema[0]/self.gradient_ema[1:].clamp_min(1e-12)
        self.auxiliary_weights.copy_(torch.minimum(base,cap))
        for index in range(4):
            dominance = bool(base[index]*norms[index+1] > 2*norms[0]) and norms[0]>0
            self.auxiliary_dominance[index] = self.auxiliary_dominance[index]+1 if dominance else 0
            if self.auxiliary_dominance[index]>=5:
                self.disabled_auxiliaries[index]=True
            if self.disabled_auxiliaries[index]:
                self.auxiliary_weights[index]=0
        self.control_updates.add_(1)

    def loss(self, batch, preds=None):
        if getattr(self,"criterion",None) is None:
            self.criterion=self.init_criterion()
        if not self.training:
            prediction=preds if preds is not None else self.predict(batch["img"])
            native,items=self.criterion(prediction,batch)
            return native,torch.cat((items,items.new_zeros(4)))
        images=batch["img"]
        boxes=self.boxes(batch)
        active=self.epoch_number>=5
        ramp=min(1.0,max(0.0,(self.epoch_number-4)/10))
        weak,aw,fw=self._branch(images,features=active)
        loss_w,items_w=self.criterion(weak,batch)
        feature=loss_w.sum()*0
        prediction=loss_w.sum()*0
        matches=images.new_zeros(())
        routing=self.weighted_heatmap_loss(aw,boxes,images.shape[-2:])
        regularization=aw["residual"].abs().mean()+0.01*F.relu(aw["gain"]-2).mean()
        detection=loss_w.sum()/len(images)
        items=items_w
        if active:
            view=underwater_counterfactual(images,strength=0.25+0.75*ramp)
            strong,ast,fs=self._branch(view,features=True)
            loss_s,items_s=self.criterion(strong,batch)
            detection=(loss_w.sum()+loss_s.sum())/(2*len(images))
            items=(items_w+items_s)/2
            routing=(routing+self.weighted_heatmap_loss(ast,boxes,images.shape[-2:]))/2
            regularization=(regularization+ast["residual"].abs().mean()+0.01*F.relu(ast["gain"]-2).mean())/2
            feature=box_feature_consistency(fw,fs,boxes,images.shape[-2:])
            prediction,matches=self.prediction_consistency(weak,strong,boxes,images.shape[-2:])
        terms=[routing,feature*ramp,prediction*ramp,regularization]
        if self.batch_number % 64==0:
            self.update_control(detection,terms)
        weights=self.auxiliary_weights.detach().clone()
        auxiliary=sum(w*value for w,value in zip(weights,terms))
        total=(detection+auxiliary)*len(images)
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite full-model loss")
        logs=dict(det=float(detection.detach()),boxmap=float(routing.detach()),feat=float(feature.detach()),
                  pred=float(prediction.detach()),reg=float(regularization.detach()),
                  q_mean=float(aw["q"].detach().mean()),residual_abs=float(aw["residual"].detach().abs().mean()),
                  pred_matches=float(matches.detach()),consistency_ramp=ramp)
        logs.update({f"lambda_{key}":float(value) for key,value in zip(("q","f","p","r"),weights)})
        self.last_diagnostics=logs
        for key,value in logs.items():
            self.epoch_diagnostics[key]=self.epoch_diagnostics.get(key,0.0)+value*len(images)
        self.epoch_samples+=len(images)
        self.batch_number+=1
        return total,torch.cat((items,torch.stack([value.detach() for value in terms])))

