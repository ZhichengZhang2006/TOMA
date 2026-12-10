"""Native Ultralytics training with the DUO full-model front-end."""
import json
from copy import copy
from pathlib import Path

import torch
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from duo_model import DUODetectionModel, LOSS_NAMES
from duo_task_modules import class_frequency_weights


class DUOTrainer(DetectionTrainer):
    smoke_mode = False

    def get_model(self, cfg=None, weights=None, verbose=True):
        model=DUODetectionModel(cfg or "yolo11n.yaml",nc=self.data["nc"],ch=self.data["channels"],verbose=verbose)
        if weights:
            model.load(weights)
            for name in ("batch_number", "auxiliary_dominance", "disabled_auxiliaries"):
                value=getattr(weights,name,getattr(model,name))
                setattr(model,name,copy(value))
        ready=json.loads(Path("reports/data_ready.json").read_text())
        model.frequency_weights.copy_(class_frequency_weights(ready["class_counts"]["train"]))
        return model

    def get_validator(self):
        self.loss_names=LOSS_NAMES
        return DetectionValidator(self.test_loader,save_dir=self.save_dir,args=copy(self.args),_callbacks=self.callbacks)

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        norm=torch.nn.utils.clip_grad_norm_(self.model.parameters(),10)
        if not torch.isfinite(norm):
            raise FloatingPointError("Nonfinite complete-model parameter gradients")
        self.last_gradient_norm=float(norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)
            # The control EMA is training state and must not be averaged a second time.
            for name in ("gradient_ema", "auxiliary_weights", "control_updates", "frequency_weights"):
                getattr(self.ema.ema,name).copy_(getattr(self.model,name))
            for name in ("batch_number", "auxiliary_dominance", "disabled_auxiliaries"):
                setattr(self.ema.ema,name,copy(getattr(self.model,name)))


def begin_epoch(trainer):
    model=trainer.model
    model.epoch_number=trainer.epoch+(5 if trainer.smoke_mode else 0)
    model.epoch_diagnostics={}
    model.epoch_samples=0
    if not trainer.smoke_mode:
        progress=Path("reports/status.json")
        progress.write_text(json.dumps(dict(stage="training",epoch=trainer.epoch+1,budget=trainer.epochs,
                                           run=str(trainer.save_dir)),indent=2),encoding="utf-8")


def log_epoch(trainer):
    model=trainer.model
    count=model.epoch_samples
    if not count:
        return
    report=dict(epoch=trainer.epoch+1,samples=count,
                **{k:v/count for k,v in model.epoch_diagnostics.items()},
                disabled=model.disabled_auxiliaries,control_updates=int(model.control_updates),
                gradient_ema=model.gradient_ema.tolist(),
                parameter_grad_norm=getattr(trainer,"last_gradient_norm",None),
                peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    with (trainer.save_dir/"module_diagnostics.jsonl").open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(report,allow_nan=False)+"\n")
    print("MODULE_DIAGNOSTICS "+json.dumps(report,allow_nan=False),flush=True)


def build_trainer(overrides, smoke=False):
    trainer=DUOTrainer(overrides=overrides)
    trainer.smoke_mode=smoke
    trainer.add_callback("on_train_epoch_start",begin_epoch)
    trainer.add_callback("on_train_epoch_end",log_epoch)
    return trainer

