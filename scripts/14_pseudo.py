"""Метки для дообучения в зонах без эталона. python scripts/14_pseudo.py CKPT LIST.csv
Минус: WorldCover, GLAD и Dynamic World согласны, что пашни нет -> поле = 0, граница = 0 (целина, лес, пойма).
       Где WorldCover и GLAD не видят пашни на 2 км вокруг, Dynamic World не спрашиваем: он путает сухую степь с пашней.
Плюс:  хотя бы два продукта «за» и сеть уверена -> поля сети после чистки: петли и острова внутри поля залиты, рваные куски сняты.
Остальное вес 0. Выход: pseudo/<r>_<c>.npy (4, 2000, 2000) uint8: поле, граница, расстояние*255, вес."""
import sys, json, os, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "."); from s2fields.config import *; from s2fields.post import *
from skimage.measure import regionprops
PS = DATA / "pseudo"


def clean(l, pb):
    """Заливает внутри поля всё, что не отделено от него сильной внешней границей; возвращает номера и маску «сомнительно»."""
    bad = np.zeros(l.shape, bool); out = l.copy()
    for q in sorted(regionprops(l), key=lambda q: -q.area):
        s = q.slice; f = ndi.binary_fill_holes(q.image); hole = f & ~q.image
        if hole.any():                                # остров мельче 4 га заливаем, крупный оставляем
            h, n = ndi.label(hole); a = np.bincount(h.ravel()); k = a < 1600; k[0] = False; out[s][k[h]] = q.label
    for q in regionprops(out):                        # рваная форма: периметр велик для площади
        if q.area < 8000 and q.perimeter ** 2 / (4 * np.pi * q.area) > 6: bad[q.slice] |= q.image
    return out, bad


def make(k):
    r, c = k; p = np.load(PS / f"p_{r}_{c}.npy").astype(np.float32) / 255; a = np.load(DATA / f"aux/{r}_{c}.npy").repeat(2, 1).repeat(2, 2)
    wc, dw, gl = a[0] == 40, a[1], a[2] == 1; neg = ~wc & ~gl & (dw < 90); neg = ndi.uniform_filter(neg.astype(np.float32), 41) > .9; wild = ndi.uniform_filter((wc | gl).astype(np.float32), 401) < .02; neg |= wild & ~wc & ~gl; pos = ndi.uniform_filter((wc.astype(np.float32) + gl + (dw > 90)) / 3, 21) > .5
    l, bad = clean(segment(p, **KW).astype(np.int32), p[1]); n = np.bincount(l.ravel()); fp = np.bincount(l.ravel(), pos.ravel()) / np.maximum(n, 1); ok = fp > .6; ok[0] = False; l2 = np.where(ok[l], l, 0)
    e = np.zeros(l.shape, bool); e[:, 1:] |= l2[:, 1:] != l2[:, :-1]; e[1:] |= l2[1:] != l2[:-1]; b = ndi.binary_dilation(e); f = l2 > 0
    d = np.minimum(ndi.distance_transform_edt(f & ~e), 40); mx = ndi.maximum(d, l2, np.arange(l2.max() + 1)) if l2.max() else np.ones(1); d = np.where(f, d / np.maximum(mx[l2], 1), 0)
    w = np.zeros(l.shape, bool); w[ndi.binary_dilation(f, iterations=3) & ~ndi.binary_dilation(bad, iterations=3)] = 1
    weak = (p[1] > .2) & (p[1] < .8) & ~b; w[ndi.binary_dilation(weak, iterations=2) & f] = 0     # слабая линия внутри поля: не учим ни так, ни так
    g = neg & ~ndi.binary_dilation(f, iterations=6); w |= g; f &= ~g; b &= ~g
    np.save(PS / f"{r}_{c}.npy", np.stack([f, b, d * 255, w]).astype(np.uint8)); return r, c, round(f[w].mean() if w.any() else 0, 2), round(w.mean(), 2), round(g.mean(), 2)


KW = json.load(open("models/post.json")) if os.path.exists("models/post.json") else dict(te=.3, a=1., tm=.95, tc=.4)
if __name__ == "__main__":
    from s2fields.infer import *; from s2fields.data import load_x
    PS.mkdir(exist_ok=True); q = pd.read_csv(sys.argv[2])[["r", "c"]].values.tolist(); net, a = load_net(sys.argv[1])
    for r, c in q:
        if not (PS / f"p_{r}_{c}.npy").exists():
            y = [y for y in range(2022, 2027) if (TILES / f"{r}_{c}_{y}.npy").exists()]; np.save(PS / f"p_{r}_{c}.npy", (predict(net, np.concatenate(load_x(r, c, y, False)), tta=True) * 255).round().astype(np.uint8))
    with ProcessPoolExecutor(8) as ex: d = pd.DataFrame(ex.map(make, q), columns=["r", "c", "поле", "вес", "минус"]); d.to_csv(DATA / "pseudo_stat.csv", index=False); print(d.to_string())
