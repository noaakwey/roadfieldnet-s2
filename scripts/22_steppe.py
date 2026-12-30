"""Слабые метки для сухой степи: python scripts/22_steppe.py LIST.csv PROBDIR
Признак, не зависящий от сети: разброс NDVI одного месяца (май, июль) между пятью годами. Поле в севообороте меняется, целина нет.
Продукты пашни (WorldCover, GLAD, Dynamic World) + разброс дают «точно поле» / «точно нет»; деление на поля берётся из границ учителя. Спорное (старая залежь) вес 0.
Выход тот же, что у 14_pseudo.py: pseudo/<r>_<c>.npy"""
import sys, importlib, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "."); sys.path.insert(0, "scripts"); from s2fields.config import *; from s2fields.post import *; M = importlib.import_module("14_pseudo")


def spread(r, c):
    nd = [[], []]
    for y in range(2022, 2027):
        x = np.load(TILES / f"{r}_{c}_{y}.npy", mmap_mode="r")
        for t in (0, 1): a, b = x[t][2] * (MAXV[2] / 255), x[t][3] * (MAXV[3] / 255); nd[t].append(np.where(a + b > 0, (b - a) / (a + b + 1e-6), np.nan))
    return np.nan_to_num(np.nanmean([np.nanstd(z, 0) for z in nd], 0))


def evidence(r, c):                                   # 10 м: точно поле, точно нет
    a = np.load(DATA / f"aux/{r}_{c}.npy"); wc, gl, dw = a[0] == 40, a[2] == 1, a[1] > 90; v = wc.astype(int) + gl + dw; s = ndi.median_filter(spread(r, c), 5)
    m = lambda z: ndi.uniform_filter(z.astype(np.float32), 9) > .6
    return m(((v >= 2) & (s > .10)) | ((v == 3) & (s > .07))), m(((v == 0) & (s < .10)) | (~wc & ~gl & (s < .08)) | ((v <= 1) & (s < .06)))


def make(k):
    r, c, d = k; p = np.load(f"{d}/{r}_{c}.npy").astype(np.float32) / 255; up = lambda z: z.repeat(2, 0).repeat(2, 1); pos, neg = map(up, evidence(r, c))
    q = p.copy(); q[0] = np.where(pos, np.maximum(p[0], .9), np.where(neg, 0, p[0])); q[0] = np.where(pos & (p[1] > .3), p[0], q[0]); l, bad = M.clean(segment(q, **M.KW).astype(np.int32), p[1])
    n = np.maximum(np.bincount(l.ravel()), 1); ok = (np.bincount(l.ravel(), pos.ravel()) / n > .6) & (n > 400); ok[0] = False; l2 = np.where(ok[l], l, 0)
    e = np.zeros(l.shape, bool); e[:, 1:] |= l2[:, 1:] != l2[:, :-1]; e[1:] |= l2[1:] != l2[:-1]; b = ndi.binary_dilation(e); f = l2 > 0
    dt = np.minimum(ndi.distance_transform_edt(f & ~e), 40); mx = ndi.maximum(dt, l2, np.arange(l2.max() + 1)) if l2.max() else np.ones(1); dt = np.where(f, dt / np.maximum(mx[l2], 1), 0)
    w = ndi.binary_dilation(f, iterations=3) & ~ndi.binary_dilation(bad, iterations=3); w &= ~(ndi.binary_dilation((p[1] > .2) & (p[1] < .8) & ~b, iterations=2) & f)
    rim = b & ~((p[1] > .3) | ndi.binary_dilation(neg & ~f, iterations=8)); w &= ~ndi.binary_dilation(rim, iterations=3)    # край поля, который не подтверждён ни сетью, ни целиной
    g = neg & ~ndi.binary_dilation(f, iterations=6); w |= g; f &= ~g; b &= ~g
    np.save(M.PS / f"{r}_{c}.npy", np.stack([f, b, dt * 255, w]).astype(np.uint8)); return r, c, round(f[w].mean() if w.any() else 0, 2), round(w.mean(), 2), round(g.mean(), 2), round((f & (p[0] < .5) & w).mean(), 3), round((g & (p[0] > .5)).mean(), 3)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: d = pd.DataFrame(ex.map(make, [(r, c, sys.argv[2]) for r, c in pd.read_csv(sys.argv[1])[["r", "c"]].values]), columns=["r", "c", "поле", "вес", "минус", "добавлено", "снято"])
    print(d.mean().round(3).to_string()); print(d.nlargest(8, "добавлено").to_string())
