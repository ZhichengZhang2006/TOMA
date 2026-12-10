# DUO-Task：核心模块代码

本文件给出三个创新点的核心 PyTorch 代码。代码以 detector-agnostic 方式实现适配器、box heatmap、光学反事实视图与一致性损失；需要把 `TaskMultibandAdapter` 接在 YOLO11n（或其他 nano detector）输入前，并在 detector 原生训练器中调用其 loss。**这里不是一份已经适配你本地 DUO 标注路径的完整 Ultralytics 工程**：用户尚未提供 DUO 实际目录/标注格式及 detector 版本，数据解析和 trainer hook 需据此完成。

依赖：Python 3.10+、PyTorch 2.x、torchvision（可选用于 detector）。不依赖 PyWavelets、CLIP、SAM、Mamba 或 diffusion。

## 1. `duo_task_modules.py`

```python
import math
import torch
from torch import nn
from torch.nn import functional as F


# ---------- Tiny multiband adapter: reuses the original model's design ----------
class DWBlock(nn.Module):
    def __init__(self, c, dilation=1):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, groups=c)
        self.pw = nn.Conv2d(c, c, 1)
        self.norm = nn.GroupNorm(4, c)

    def forward(self, x):
        return x + self.pw(F.silu(self.norm(self.dw(x))))


def resize(x, size):
    if x.shape[-2:] == tuple(size):
        return x
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def pool_bands(x):
    """Perfectly telescoping 2/4/8 average-pool difference bands."""
    h, w = x.shape[-2:]
    # Training inputs should be divisible by 8; pad if needed.
    ph, pw = (-h) % 8, (-w) % 8
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
    low = x
    bands = []
    for s in (2, 4, 8):
        smooth = resize(F.avg_pool2d(x, s), x.shape[-2:])
        bands.append(low - smooth)
        low = smooth
    return low, bands, (h, w)


class TaskMultibandAdapter(nn.Module):
    """Detection-supervised front-end; no paired clear image is required.

    Outputs task-adapted RGB and a foreground routing logit map.
    Zero-init coefficient head makes initial RGB output exactly identity.
    """
    def __init__(self, width=64, gain_max=3.0, max_detail_gain=0.5):
        super().__init__()
        if width % 4:
            raise ValueError("width must be divisible by 4")
        self.gain_max = float(gain_max)
        self.max_detail_gain = float(max_detail_gain)
        self.stem = nn.Conv2d(51, width, 3, padding=1)
        self.local = nn.Sequential(DWBlock(width), DWBlock(width, 2), DWBlock(width))
        self.down = nn.Conv2d(width, width, 3, stride=2, padding=1)
        self.context = nn.Sequential(DWBlock(width), DWBlock(width, 2),
                                     DWBlock(width, 4), DWBlock(width))
        self.summary = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(width, width, 1), nn.SiLU())
        # 6 color coefficients + 27 RGB matrix coefficients + 1 task routing logit.
        self.head = nn.Sequential(nn.Conv2d(width * 2, width, 1), nn.SiLU(),
                                  nn.Conv2d(width, 34, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        # Low initial foreground prior; detail coefficients are zero, so RGB stays identity.
        with torch.no_grad():
            self.head[-1].bias[33] = -4.0

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError("image must be Bx3xHxW RGB")
        h, w = image.shape[-2:]
        x = image.float()
        ph, pw = (-h) % 8, (-w) % 8
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        packed = F.pixel_unshuffle(x, 4)
        tile = packed.unflatten(1, (3, 16)).mean(2)
        scene = tile.mean((-2, -1), keepdim=True).expand_as(tile)
        f = self.local(self.stem(torch.cat((2 * packed - 1, 2 * scene - 1), 1)))
        c = self.context(self.down(f))
        c = c + self.summary(c)
        coeff = self.head(torch.cat((f, resize(c, f.shape[-2:])), 1)).float()
        q_logit_coarse = coeff[:, 33:34]
        coeff = resize(coeff, x.shape[-2:])

        g, offset = coeff[:, :3], coeff[:, 3:6]
        gain = torch.exp(math.log(self.gain_max) * torch.tanh(g))
        z = gain * x + offset
        low, bands, _ = pool_bands(z)

        matrices = coeff[:, 6:33].chunk(3, 1)
        q_logit = coeff[:, 33:34]
        # Zero-init q_logit=0 -> q=0.5. Detail matrices are zero, so identity init.
        q = torch.sigmoid(q_logit)
        out = low
        for band, raw_a in zip(bands, matrices):
            a = (self.max_detail_gain * torch.tanh(raw_a)).unflatten(1, (3, 3))
            correction = (a * band[:, None]).sum(2)
            # q only controls the learned correction, never masks raw pixels.
            out = out + band + q * correction
        return out[..., :h, :w].clamp(0, 1), {
            "q_logit": q_logit_coarse,
            "q": q[..., :h, :w],
            "gain": gain[..., :h, :w],
            "residual": (out - x)[..., :h, :w],
        }


# ---------- Innovation 2: box-supervised foreground-frequency routing ----------
def boxes_to_heatmap(boxes, batch_size, height, width, device,
                     sigma_ratio=0.20, min_sigma=1.5, stride=4):
    """Create a soft Gaussian center map from per-image xyxy boxes.

    boxes: list of Tensor[N,5] (class_id,x1,y1,x2,y2) in input pixel coordinates.
    Returns Bx1xceil(H/stride)xceil(W/stride), values in [0,1].
    The same target supervises q at adapter's low-resolution grid.
    """
    oh, ow = math.ceil(height / stride), math.ceil(width / stride)
    yy, xx = torch.meshgrid(torch.arange(oh, device=device),
                            torch.arange(ow, device=device), indexing="ij")
    result = torch.zeros(batch_size, 1, oh, ow, device=device)
    for bi, bxs in enumerate(boxes):
        if bxs.numel() == 0:
            continue
        bxs = bxs.to(device).float()
        for row in bxs:
            _, x1, y1, x2, y2 = row[:5]
            cx, cy = (x1 + x2) * 0.5 / stride, (y1 + y2) * 0.5 / stride
            bw, bh = (x2 - x1).clamp_min(1) / stride, (y2 - y1).clamp_min(1) / stride
            sigma = max(min_sigma, sigma_ratio * float(torch.sqrt(bw * bh)))
            g = torch.exp(-((xx - cx).square() + (yy - cy).square()) / (2 * sigma * sigma))
            # Guarantee one exact positive center even when box center is fractional.
            ix = int(torch.round(cx).clamp(0, ow - 1))
            iy = int(torch.round(cy).clamp(0, oh - 1))
            g[iy, ix] = 1.0
            result[bi, 0] = torch.maximum(result[bi, 0], g)
    return result


def boxmap_loss(q_logit, target, alpha=0.75, gamma=2.0):
    """Gaussian focal-style loss; target is generated from GT boxes."""
    target = resize(target, q_logit.shape[-2:])
    p = torch.sigmoid(q_logit)
    pos = target.eq(1).float()
    neg = (1 - target).pow(4)
    pos_loss = -(p.clamp(1e-6, 1-1e-6).log()) * (1-p).pow(gamma) * pos
    neg_loss = -((1-p).clamp(1e-6, 1-1e-6).log()) * p.pow(gamma) * neg
    return (pos_loss + alpha * neg_loss).mean()


def class_frequency_weights(counts, power=0.5, min_w=0.5, max_w=3.0):
    """Square-root inverse-frequency weights, normalized to mean one."""
    c = torch.as_tensor(counts, dtype=torch.float32).clamp_min(1)
    w = c.pow(-power)
    w = w / w.mean()
    return w.clamp(min_w, max_w)


# ---------- Innovation 3: counterfactual underwater appearance views ----------
def underwater_counterfactual(x, strength=1.0):
    """Differentiable-ish RGB-code-value perturbation; geometry is unchanged.

    This is a training augmentation proxy, NOT a calibrated underwater renderer.
    The caller can use different strengths for weak/strong views.
    """
    b, c, h, w = x.shape
    device, dtype = x.device, x.dtype
    # Channel-dependent attenuation and veiling light.
    atten = torch.empty(b, 3, 1, 1, device=device, dtype=dtype).uniform_(0.65, 1.0)
    atten[:, 0] *= torch.empty(b, 1, 1, 1, device=device, dtype=dtype).uniform_(0.55, 0.95).squeeze(1)
    veil = torch.empty(b, 3, 1, 1, device=device, dtype=dtype).uniform_(0.0, 0.16) * strength
    y = x * (1 - strength * (1 - atten)) + veil
    # Spatially smooth illumination field.
    field = torch.rand(b, 1, 4, 4, device=device, dtype=dtype)
    field = F.interpolate(field, (h, w), mode="bilinear", align_corners=False)
    field = 0.85 + 0.3 * field
    y = y * (1 + strength * (field - 1))
    # Mild blur mixture; no geometric transform, so boxes remain aligned.
    if strength > 0:
        blur = F.avg_pool2d(F.pad(y, (1,1,1,1), mode="reflect"), 3, 1)
        amount = torch.rand(b, 1, 1, 1, device=device, dtype=dtype) * 0.25 * strength
        y = y * (1 - amount) + blur * amount
    # Heteroscedastic code-value noise proxy.
    read = torch.rand(b, 3, 1, 1, device=device, dtype=dtype) * 0.008 * strength
    shot = torch.rand(b, 3, 1, 1, device=device, dtype=dtype) * 0.018 * strength
    var = read.square() + shot * y.clamp(0, 1)
    y = y + torch.randn_like(y) * var.sqrt()
    return y.clamp(0, 1)


# ---------- Feature and prediction consistency ----------
def box_region_mask(boxes, batch_size, feat_h, feat_w, image_h, image_w, device):
    """Binary feature-grid mask for GT boxes; boxes list contains [N,5] xyxy."""
    yy, xx = torch.meshgrid(torch.arange(feat_h, device=device) + 0.5,
                            torch.arange(feat_w, device=device) + 0.5, indexing="ij")
    xx = xx * (image_w / feat_w)
    yy = yy * (image_h / feat_h)
    mask = torch.zeros(batch_size, 1, feat_h, feat_w, device=device)
    for bi, bxs in enumerate(boxes):
        for row in bxs.to(device).float():
            _, x1, y1, x2, y2 = row[:5]
            inside = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
            mask[bi, 0] = torch.maximum(mask[bi, 0], inside.float())
    return mask


def box_feature_consistency(f_weak, f_strong, boxes, image_size, eps=1e-6):
    """Cosine consistency only inside annotated object regions."""
    h, w = image_size
    mask = box_region_mask(boxes, f_weak.shape[0], *f_weak.shape[-2:], h, w, f_weak.device)
    a = F.normalize(f_weak.float(), dim=1, eps=eps)
    b = F.normalize(f_strong.float(), dim=1, eps=eps)
    error = 1 - (a * b).sum(1, keepdim=True)
    return (error * mask).sum() / mask.sum().clamp_min(1)


def adapter_regularization(aux, gain_limit=2.0):
    """Small residual and extreme-gain penalty; does not impose image GT."""
    gain = aux["gain"]
    residual = aux["residual"]
    gain_penalty = F.relu(gain - gain_limit).mean()
    residual_penalty = residual.abs().mean()
    return 0.01 * gain_penalty + 0.002 * residual_penalty


class TaskAdapterDetector(nn.Module):
    """Generic wrapper. detector must accept RGB tensor and return its native output.

    In the training loop, use the detector framework's native criterion on output.
    `feature_fn` should return a differentiable P3 (or equivalent) feature map.
    """
    def __init__(self, detector, adapter=None):
        super().__init__()
        self.detector = detector
        self.adapter = adapter or TaskMultibandAdapter()

    def forward(self, images):
        adapted, aux = self.adapter(images)
        predictions = self.detector(adapted)
        return predictions, aux, adapted
```

## 2. `train_step_template.py`

```python
import torch
import torch.nn.functional as F
from duo_task_modules import (
    underwater_counterfactual, boxes_to_heatmap, boxmap_loss,
    box_feature_consistency, adapter_regularization
)


def train_duo_step(model, batch, detector_criterion, detector_feature_fn,
                   optimizer, epoch, use_counterfactual=False,
                   lambda_boxmap=0.2, lambda_feat=0.05,
                   lambda_reg=1.0):
    """Framework adapter template; detector_criterion is native YOLO criterion.

    batch keys:
      images: Bx3xHxW float RGB [0,1]
      boxes: list of B tensors [N,5] = class,x1,y1,x2,y2 in pixel coordinates
      detector_targets: native target format required by detector_criterion
    detector_criterion(predictions, targets) -> scalar or dict of losses
    detector_feature_fn(detector, images) -> differentiable P3 feature map

    Note: adapt detector_criterion and feature hook to the exact Ultralytics
    version/model YAML. Do not call detector under no_grad during student pass.
    """
    x = batch["images"].cuda(non_blocking=True)
    boxes = batch["boxes"]
    targets = batch["detector_targets"]
    optimizer.zero_grad(set_to_none=True)

    # Weak/original view.
    pred_w, aux_w, y_w = model(x)
    det_w = detector_criterion(pred_w, targets)
    if isinstance(det_w, dict):
        det_w = sum(det_w.values())
    q_target = boxes_to_heatmap(boxes, x.shape[0], x.shape[-2], x.shape[-1],
                                x.device, stride=4)
    l_box = boxmap_loss(aux_w["q_logit"], q_target)
    l_reg = adapter_regularization(aux_w)

    loss = det_w + lambda_boxmap * l_box + lambda_reg * l_reg
    log = {"det": float(det_w.detach()), "boxmap": float(l_box.detach()),
           "adapter_reg": float(l_reg.detach())}

    if use_counterfactual:
        # Same geometry, altered underwater appearance.
        x_s = underwater_counterfactual(x, strength=min(1.0, 0.25 + 0.05 * epoch))
        pred_s, aux_s, y_s = model(x_s)
        det_s = detector_criterion(pred_s, targets)
        if isinstance(det_s, dict):
            det_s = sum(det_s.values())
        f_w = detector_feature_fn(model.detector, y_w)
        f_s = detector_feature_fn(model.detector, y_s)
        l_feat = box_feature_consistency(f_w, f_s, boxes, x.shape[-2:])
        # Keep native detection supervision on both views; consistency is auxiliary.
        loss = loss + det_s + lambda_feat * l_feat
        log.update({"det_strong": float(det_s.detach()),
                    "feature_consistency": float(l_feat.detach())})

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()
    log["total"] = float(loss.detach())
    return log
```

## 3. DUO 类别统计与数据检查

```python
# Class order must match your annotation IDs.
DUO_NAMES = ["holothurian", "echinus", "scallop", "starfish"]

# Published DUO instance counts are often reported as below; recompute from
# your actual local annotations before training.
PUBLISHED_COUNTS = [7887, 50156, 1924, 14548]

from duo_task_modules import class_frequency_weights
weights = class_frequency_weights(PUBLISHED_COUNTS, power=0.5)
print(dict(zip(DUO_NAMES, weights.tolist())))
```

## 4. Detector 接入要求

1. 输入：RGB float `[B,3,H,W]`，YOLO 原生归一化与 letterbox 流程必须保持一致。建议在 letterbox 后、归一化后的位置接 adapter，确保 box 坐标和图像张量同一坐标系。
2. Detector：先用 YOLO11n 作为 baseline。`TaskAdapterDetector` 只是通用包装器；Ultralytics 不同版本的 `model.model(images)` 在 train/eval 下输出格式不同，必须调用其原生 loss/criterion，不能直接把 NMS 后结果用于训练损失。
3. 特征：用 forward hook 获取 P3 特征；弱/强视图的 hook 结果都必须保留梯度。`detector_feature_fn` 是项目接入点。
4. GT：`boxes` 统一为输入图坐标的 `[class,x1,y1,x2,y2]`。如果使用 Mosaic/MixUp，必须同步变换 box；双视图 consistency 阶段建议关闭 Mosaic/MixUp，只使用相同几何的颜色/退化扰动。
5. q heatmap：训练时从 GT box 生成；推理时只用 adapter 预测。不得在推理时使用标注框。
6. 类别权重：只作用于辅助热图/类别损失的对应项；优先用 sqrt inverse frequency，避免直接 inverse frequency 过度放大 scallop 噪声。
7. 计时：分别报告 detector-only、adapter+detector；训练期双视图不计入部署时延。

## 5. 最小 smoke test

```python
import torch
from duo_task_modules import TaskMultibandAdapter, boxes_to_heatmap, boxmap_loss

x = torch.rand(2, 3, 640, 640)
net = TaskMultibandAdapter()
y, aux = net(x)
assert y.shape == x.shape
boxes = [torch.tensor([[1,100,120,160,190.]], dtype=torch.float32),
         torch.tensor([[2,300,280,340,325.]], dtype=torch.float32)]
t = boxes_to_heatmap(boxes, 2, 640, 640, x.device, stride=4)
loss = boxmap_loss(aux["q_logit"], t) + aux["residual"].abs().mean()
loss.backward()
print("params", sum(p.numel() for p in net.parameters()),
      "output", tuple(y.shape), "loss", float(loss))
```

## 6. 必须报告的消融

- detector only / frozen original Multiband / finetuned original Multiband / TDMA；
- no routing / heatmap-only / routing-only / routing + box supervision；
- no counterfactual / color-only / color+veil / full optical perturbation；
- no feature consistency / GT-box feature consistency / feature + prediction consistency；
- 640 vs 960 resolution；
- class-balanced loss on/off；
- parameter/FLOPs/latency overhead。

**关键原则：**若增强器让 PSNR 变差但 DUO mAP、APs、scallop AP 与定位精度稳定提高，这仍然可能是成功的任务导向视觉模型；反之，若图像更鲜艳但检测不提升，则不应保留该改动。
