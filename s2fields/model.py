"""Модели. Вход (B,T,5,h,w) 10 м, выход 5 м.

RoadFieldNet - общий для всех дат энкодер, слияние по времени инвариантно к порядку и числу кадров.
PRUEStyle    - рецепт PRUE: ранний стек дат, U-Net, три класса (фон / поле / граница).
"""
from torch.utils.checkpoint import checkpoint
import torch, timm, torch.nn as nn, torch.nn.functional as F
ENC = "convnext_tiny.dinov3_lvd1689m"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def cbr(i, o, k=3): return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.GroupNorm(8, o), nn.GELU())


class Encoder(nn.Module):
    def __init__(self, inch, pretrained=True):
        super().__init__()
        self.net = timm.create_model(ENC, pretrained=pretrained, features_only=True)
        old = self.net.stem_0; new = nn.Conv2d(inch, old.out_channels, old.kernel_size, old.stride)
        with torch.no_grad():                        # R,G,B <- B4,B3,B2; ИК-каналы <- среднее
            w = old.weight; per = torch.stack([w[:, 2], w[:, 1], w[:, 0], w.mean(1), w.mean(1)], 1) * 3 / 5
            n = inch // 5; new.weight.copy_(per.repeat(1, n, 1, 1) / n); new.bias.copy_(old.bias)
        self.net.stem_0 = new
        self.hi = nn.Sequential(cbr(inch, 16), cbr(16, 16)); self.mid = nn.Sequential(nn.Conv2d(16, 64, 3, 2, 1), nn.GELU(), cbr(64, 64))
        self.ch = [16, 64, 96, 192, 384, 768]

    def forward(self, x):
        ck = self.training and x.requires_grad is False and torch.is_grad_enabled()
        run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if ck else (lambda f, *a: f(*a))
        h = run(self.hi, x); return [h, run(self.mid, h), *run(self.net, x)]


class TemporalFuse(nn.Module):
    """Взвешенное среднее + максимум + разброс: дорога постоянна по датам, граница посевов - нет."""
    def __init__(self, c):
        super().__init__(); self.a = nn.Conv2d(c, 1, 1); self.o = nn.Conv2d(3 * c, c, 1)

    def forward(self, f, b):
        a = self.a(f); f = f.unflatten(0, (b, -1)); a = a.unflatten(0, (b, -1)).softmax(1)
        m = (f * a).sum(1); return self.o(torch.cat([m, f.amax(1), ((f - m[:, None]) ** 2 * a).sum(1).clamp_min(1e-6).sqrt()], 1))


class Decoder(nn.Module):
    def __init__(self, ch, out):
        super().__init__(); d = [32, 64, 96, 160, 256]
        self.up = nn.ModuleList(); p = ch[-1]
        for s, o in zip(ch[-2::-1], d[::-1]): self.up.append(nn.Sequential(cbr(p + s, o), cbr(o, o))); p = o
        self.head = nn.Conv2d(p, out, 1)

    def forward(self, f):
        x = f[-1]
        for s, u in zip(f[-2::-1], self.up): x = u(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="bilinear"), s], 1))
        return self.head(x)


class RoadFieldNet(nn.Module):
    """Выходы: логиты поля, логиты границы, логиты нормированного расстояния."""
    def __init__(self, pretrained=True):
        super().__init__(); self.enc = Encoder(5, pretrained); self.fuse = nn.ModuleList(TemporalFuse(c) for c in self.enc.ch); self.dec = Decoder(self.enc.ch, 3)

    def forward(self, x):
        b = x.shape[0]; x = F.interpolate(x.flatten(0, 1), scale_factor=2, mode="bilinear")
        f = self.enc(x)
        if self.training: return self.dec([checkpoint(m, v, b, use_reentrant=False) for m, v in zip(self.fuse, f)])
        return self.dec([m(v, b) for m, v in zip(self.fuse, f)])

    def probs(self, x): return self(x).sigmoid()


class PRUEStyle(nn.Module):
    def __init__(self, frames, pretrained=True):
        super().__init__(); self.enc = Encoder(5 * frames, pretrained); self.dec = Decoder(self.enc.ch, 3)

    def forward(self, x): return self.dec(self.enc(F.interpolate(x.flatten(1, 2), scale_factor=2, mode="bilinear")))

    def probs(self, x):                              # -> поле, граница, поле (расстояния нет)
        p = self(x).softmax(1); return torch.stack([p[:, 1] + p[:, 2] * 0, p[:, 2], p[:, 1]], 1)


def _dice(p, y, w):
    i = (p * y * w).sum((-2, -1)); return 1 - (2 * i + 1) / ((p * w).sum((-2, -1)) + (y * w).sum((-2, -1)) + 1)


def _soft_dilate(p): return F.max_pool2d(p[:, None], 3, 1, 1)[:, 0]


def loss_road(o, y, topo=True):
    o = o.float(); e, b, d, w = y.unbind(1); pe, pb, pd = o.sigmoid().unbind(1)
    bce = lambda l, t, pw: (F.binary_cross_entropy_with_logits(l, t, pos_weight=l.new_tensor(pw), reduction="none") * w).sum() / w.sum().clamp_min(1)
    L = bce(o[:, 0], e, 1.) + _dice(pe, e, w).mean() + bce(o[:, 1], b, 3.) + _dice(pb, b, w).mean() + 2 * ((pd - d).abs() * w * e).sum() / (w * e).sum().clamp_min(1)
    if topo:                                         # разрыв тонкой линии штрафуется сильнее, чем её толщина
        core = (-F.max_pool2d(-b[:, None], 3, 1, 1))[:, 0] * w; L = L + (1 - ((pb * core).sum((-2, -1)) + 1) / (core.sum((-2, -1)) + 1)).mean()
    return L


def loss_prue(o, y):
    p = o.float().softmax(1); e, b, _, w = y.unbind(1); t = torch.stack([(1 - e) * (1 - b), e * (1 - b), b], 1)
    return sum(k * torch.log(torch.cosh(_dice(p[:, i], t[:, i], w))).mean() for i, k in enumerate((.05, .20, .75)))
