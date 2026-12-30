"""Прогноз плитки: окна 256 с перекрытием 50 %, веса Ханна, по желанию повороты/отражения."""
import numpy as np, torch
from .config import *; from .data import load_x, norm; from .model import *


def load_net(ck, dev=DEV):
    c = torch.load(ck, map_location=dev); a = c["args"]
    m = RoadFieldNet(False) if a["model"] == "road" else PRUEStyle(len(a["years"]) * len(PERIODS), False)
    m.load_state_dict(c["model"]); return m.to(dev).eval(), a


@torch.no_grad()
def predict(net, x, size=256, step=128, bs=4, tta=False):
    """x: (T,5,H,W) uint8 -> (3, 2H, 2W) float32"""
    T, B, H, W = x.shape; P = 64; x = np.pad(x, ((0, 0), (0, 0), (P, P), (P, P)), "reflect"); h, w = H + 2 * P, W + 2 * P
    dev = next(net.parameters()).device; pos = [(i, j) for i in sorted({*range(0, h - size, step), h - size}) for j in sorted({*range(0, w - size, step), w - size})]
    k = torch.hann_window(size * UP + 2, device=dev)[1:-1]; k = k[:, None] * k[None] + 1e-4; o = torch.zeros(3, h * UP, w * UP, device=dev); n = torch.zeros(h * UP, w * UP, device=dev)
    for s in range(0, len(pos), bs):
        b = torch.from_numpy(np.stack([norm(x[:, :, i:i+size, j:j+size]) for i, j in pos[s:s+bs]]).astype(np.float32)).to(dev)
        with torch.autocast(dev.type, torch.bfloat16):
            p = net.probs(b).float()
            if tta:
                for d in ((-1,), (-2,), (-2, -1)): p = p + net.probs(b.flip(d)).float().flip(d)
                p = p / 4
        for (i, j), q in zip(pos[s:s+bs], p): o[:, i*UP:(i+size)*UP, j*UP:(j+size)*UP] += q * k; n[i*UP:(i+size)*UP, j*UP:(j+size)*UP] += k
    return (o / n)[:, P*UP:-P*UP, P*UP:-P*UP].cpu().numpy()


@torch.no_grad()
def predict_grid(net, x, size=512, step=250):
    """x с полосой соседей >= size: окна от начала массива через step. Если начала кратны step в общей сетке, соседние куски карты совпадают на стыке точно. Крайние size пикселей надо отбросить."""
    H, W = x.shape[-2:]; dev = next(net.parameters()).device; k = torch.hann_window(size * UP + 2, device=dev)[1:-1]; k = k[:, None] * k[None] + 1e-4
    o = torch.zeros(3, H * UP, W * UP, device=dev); n = torch.zeros(H * UP, W * UP, device=dev)
    for i in range(0, H - size + 1, step):
        for j in range(0, W - size + 1, step):
            b = x[:, :, i:i+size, j:j+size]
            if not b.any(): continue
            with torch.autocast(dev.type, torch.bfloat16): q = net.probs(torch.from_numpy(norm(b).astype(np.float32))[None].to(dev))[0].float()
            s = np.s_[..., i*UP:(i+size)*UP, j*UP:(j+size)*UP]; o[s] += q * k; n[s] += k
    return (o / n.clamp(min=1e-6)).cpu().numpy()
