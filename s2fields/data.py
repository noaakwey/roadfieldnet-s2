"""Метки 5 м и выборка окон. Метки на плитку: inst (int32), bnd (полоса границы), dist (0..1 внутри поля), far (вне эталона дальше 30 м)."""
import numpy as np, pandas as pd, geopandas as gpd, torch
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from torch.utils.data import Dataset
from .config import *


MEAN = np.array([.30, .33, .33, .50, .45], np.float32)[None, :, None, None]; STD = np.float32(.18)


def make_label(g, r, c):
    x0, y0, x1, y1 = tile_bounds(r, c); tr = from_origin(x0, y1, 10 / UP, 10 / UP)
    s = g.iloc[g.sindex.query(gpd.GeoSeries.from_wkt([f"POLYGON(({x0} {y0},{x1} {y0},{x1} {y1},{x0} {y1},{x0} {y0}))"]).iloc[0], predicate="intersects")]
    inst = features.rasterize(zip(s.geometry, s.index + 1), (N, N), transform=tr, dtype="int32")
    line = features.rasterize(((b, 1) for b in s.boundary), (N, N), transform=tr, dtype="uint8", all_touched=True)
    bnd = ndi.binary_dilation(line, iterations=1)                       # ~15 м: грунтовка 1-2 пикселя S2
    d = np.minimum(ndi.distance_transform_edt((inst > 0) & (line == 0)), 40).astype(np.float32)
    mx = ndi.maximum(d, inst, np.arange(inst.max() + 1)) if inst.max() else np.ones(1)
    dist = np.where(inst > 0, d / np.maximum(mx[inst], 1), 0)
    far = ndi.distance_transform_edt((inst == 0) & (line == 0)) > 6
    return inst, np.stack([bnd, (dist * 255), far]).astype(np.uint8)


def build_labels():
    LAB.mkdir(exist_ok=True); g = gpd.read_file(DATA / "labels.gpkg")
    for r, c in pd.read_csv(DATA / "tiles.csv")[["r", "c"]].values:
        i, t = make_label(g, r, c); np.save(LAB / f"{r}_{c}_inst.npy", i); np.save(LAB / f"{r}_{c}_tgt.npy", t)


def load_x(r, c, years, mm=True):
    return [np.load(TILES / f"{r}_{c}_{y}.npy", mmap_mode="r" if mm else None) for y in years]


def norm(x):
    """x: (T,5,h,w) uint8 -> float; дыры кадра заполняются средним по остальным кадрам."""
    ok = (x > 0).any(1, keepdims=True); f = x.astype(np.float32) / 255
    if not ok.all():
        m = (f * ok).sum(0) / np.maximum(ok.sum(0), 1); f = np.where(ok, f, m[None]).astype(np.float32)
    return (f - MEAN) / STD


class Windows(Dataset):
    def __init__(self, split, years, n, size=256, max_frames=None, ignore=None, extra=(), fold=None, pseudo=None, pfrac=.3):
        q = pd.read_csv(DATA / "tiles.csv"); q = q[q.split.isin([split, *extra])]; q = q if fold is None else q[(q.r + q.c) % 2 != fold]
        self.t = q[["r", "c"]].values; self.p = np.sqrt(q.ha.values); self.p /= self.p.sum()
        self.years, self.n, self.s, self.mf, self.ign = years, n, size, max_frames, ignore
        self.ps, self.pf = (pd.read_csv(pseudo)[["r", "c"]].values if pseudo else None), pfrac   # плитки со слабыми метками, scripts/14_pseudo.py

    def __len__(self): return self.n

    def __getitem__(self, k):
        g = np.random.default_rng([k, torch.initial_seed() % 2**32])
        s = self.s; weak = self.ps is not None and g.random() < self.pf
        for _ in range(20):
            if weak:
                r, c = self.ps[g.integers(len(self.ps))]; i, j = g.integers(0, TPX - s + 1, 2); y = np.load(DATA / f"pseudo/{r}_{c}.npy", mmap_mode="r")[:, i*UP:(i+s)*UP, j*UP:(j+s)*UP]
                if (y[3] > 0).mean() > .4: break
                continue
            r, c = self.t[g.choice(len(self.t), p=self.p)]; i, j = g.integers(0, TPX - s + 1, 2)
            inst = np.load(LAB / f"{r}_{c}_inst.npy", mmap_mode="r")[i*UP:(i+s)*UP, j*UP:(j+s)*UP]
            if (inst > 0).mean() > .15: break
        x = np.concatenate([a[:, :, i:i+s, j:j+s] for a in load_x(r, c, self.years)])
        if self.mf:                                  # случайное подмножество кадров -> устойчивость к числу лет
            m = self.mf; x = x[g.permutation(len(x))[:m]]
        x = norm(x)
        if weak: y = y.astype(np.float32); y[2] /= 255
        else:
            tg = np.load(LAB / f"{r}_{c}_tgt.npy", mmap_mode="r")[:, i*UP:(i+s)*UP, j*UP:(j+s)*UP]; w = np.ones(inst.shape, np.float32)
            if self.ign:                             # неразмеченная пашня по внеобучающему прогнозу
                w[(tg[2] > 0) & (np.load(self.ign / f"{r}_{c}.npy", mmap_mode="r")[0, i*UP:(i+s)*UP, j*UP:(j+s)*UP] > 89)] = 0
            y = np.stack([inst > 0, tg[0], tg[1] / 255., w]).astype(np.float32)
        x = x * g.uniform(.85, 1.15, (len(x), x.shape[1], 1, 1)).astype(np.float32) + g.normal(0, .15, (len(x), 1, 1, 1)).astype(np.float32)
        k = g.integers(4); x, y = np.rot90(x, k, (-2, -1)), np.rot90(y, k, (-2, -1))
        if g.random() < .5: x, y = x[..., ::-1], y[..., ::-1]
        return torch.from_numpy(x.astype(np.float32).copy()), torch.from_numpy(y.copy())
