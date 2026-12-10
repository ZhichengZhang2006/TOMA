"""P2 training modes and legacy-checkpoint interventions."""
import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel

from duo_model import DUODetectionModel
from duo_task_modules import box_feature_consistency, underwater_counterfactual

MODES = {
    "R0": (False, False, False, False),
    "R1": (False, False, True, False),
    "R2": (False, False, True, True),
    "R3": (True, False, False, False),
    "R4": (True, True, False, False),
    "R5": (True, True, True, False),
    "R6": (True, True, True, True),
}


def schedule(epoch):
    return min(1.0, max(0.0, (epoch - 5) / 10))


class P2Model(DUODetectionModel):
    def __init__(self, mode):
        super().__init__(nc=4, verbose=False)
        adapter, self.routing, self.dual, self.consistency = MODES[mode]
        if not adapter:
            del self.adapter
        self.intervention = "normal" if self.routing else "ones"
        self.mode = mode

    def adapt(self, image, **kwargs):
        if not hasattr(self, "adapter") or self.intervention == "bypass":
            return image, None
        return self.adapter(image, routing=self.intervention, **kwargs)

    def _branch(self, image, features=False):
        captured = []
        layer = self.model[16]
        handle = layer.register_forward_hook(lambda module, args, out: captured.append(out)) if features else None
        try:
            with self._precision(image):
                adapted, aux = self.adapt(image)
                output = DetectionModel.predict(self, adapted.to(image.dtype))
        finally:
            if handle is not None:
                handle.remove()
        return output, aux, captured[0] if captured else None

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        if not hasattr(self, "bf16_training"):
            return DetectionModel.predict(self, x, profile, visualize, augment, embed)
        with self._precision(x):
            adapted, _ = self.adapt(x)
            return DetectionModel.predict(self, adapted.to(x.dtype), profile, visualize, augment, embed)

    def objective(self, batch, epoch, effective_batch, counterfactual_seed):
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        images = batch["img"]
        ramp = schedule(epoch) if self.dual else 0
        need_features = self.consistency and ramp > 0
        boxes = self.boxes(batch) if self.routing or need_features else None
        weak, aux_weak, feature_weak = self._branch(images, features=need_features)
        native_weak, components = self.criterion(weak, batch)
        detection = native_weak.sum()
        zeros = images.new_zeros(())
        routing, regularization, feature, prediction, matches = [zeros] * 5
        if aux_weak is not None:
            routing, regularization = self.adapter_losses(aux_weak, boxes, images.shape[-2:])
        q_mean = aux_weak["q"].detach().mean() if aux_weak is not None else zeros
        if ramp:
            devices = [images.device.index] if images.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                if images.is_cuda:
                    torch.cuda.manual_seed(counterfactual_seed)
                else:
                    torch.random.default_generator.manual_seed(counterfactual_seed)
                strong_view = underwater_counterfactual(images, strength=0.25 + 0.75 * ramp)
            strong, aux_strong, feature_strong = self._branch(strong_view, features=need_features)
            native_strong, strong_components = self.criterion(strong, batch)
            detection = (detection + native_strong.sum()) / 2
            components = (components + strong_components) / 2
            if aux_strong is not None:
                strong_routing, strong_reg = self.adapter_losses(aux_strong, boxes, images.shape[-2:])
                routing = (routing + strong_routing) / 2
                regularization = (regularization + strong_reg) / 2
            if need_features:
                feature = box_feature_consistency(feature_weak, feature_strong, boxes, images.shape[-2:])
                prediction, matches = self.prediction_consistency(weak, strong, boxes, images.shape[-2:])
        auxiliary = 0.2 * routing + 0.01 * regularization + 0.05 * ramp * (feature + prediction)
        total = (detection + len(images) * auxiliary) / effective_batch
        stats = torch.cat((components.reshape(-1), torch.stack([
            detection / len(images), routing, regularization, feature, prediction, matches, q_mean, total
        ]))).detach()
        return total, stats, 2 if ramp else 1

    def adapter_losses(self, aux, boxes, shape):
        routing = self.weighted_heatmap_loss(aux, boxes, shape) if self.routing else aux["q"].new_zeros(())
        regularization = aux["residual"].abs().mean() + 0.01 * F.relu(aux["gain"] - 2).mean()
        return routing, regularization
