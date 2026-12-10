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

    def forward(self, image, routing="normal", routing_seed=0, return_details=False):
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
        z = gain * x + 0.25 * torch.tanh(offset)
        low, bands, _ = pool_bands(z)

        matrices = coeff[:, 6:33].chunk(3, 1)
        q_logit = coeff[:, 33:34]
        # Zero-init q_logit=0 -> q=0.5. Detail matrices are zero, so identity init.
        q = torch.sigmoid(q_logit)
        if routing == "ones":
            q = torch.ones_like(q)
        elif routing == "color":
            q = torch.zeros_like(q)
        elif routing == "mean":
            q = q[..., :h, :w].mean((-2, -1), keepdim=True).expand_as(q)
        elif routing == "shuffle":
            g = torch.Generator(device=q.device).manual_seed(routing_seed)
            q_valid = q[..., :h, :w].flatten(2)
            order = torch.rand(q_valid.shape, generator=g, device=q.device).argsort(dim=-1)
            q = F.pad(q_valid.gather(2, order).reshape(len(q), 1, h, w), (0, pw, 0, ph), mode="replicate")
        elif routing != "normal":
            raise ValueError("Unknown routing intervention: " + routing)
        detail = torch.zeros_like(z) if return_details else None
        out = low
        for band, raw_a in zip(bands, matrices):
            a = (self.max_detail_gain * torch.tanh(raw_a)).unflatten(1, (3, 3))
            correction = (a * band[:, None]).sum(2)
            # q only controls the learned correction, never masks raw pixels.
            contribution = q * correction
            out = out + band + contribution
            if return_details:
                detail = detail + contribution
        return out[..., :h, :w].clamp(0, 1), {
            "q_logit": q_logit_coarse,
            "q": q[..., :h, :w],
            "gain": gain[..., :h, :w],
            "residual": (out - x)[..., :h, :w],**({"detail": detail[..., :h, :w]} if return_details else {}),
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
