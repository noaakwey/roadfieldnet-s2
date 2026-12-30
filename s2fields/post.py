"""Экземпляры полей из вероятностей: водораздел с избытком семян, затем слияние соседей со слабой общей границей."""
import heapq, numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.morphology import local_minima


def cc_instances(p, t=.5, min_px=40):
    """Базовый способ FTW/PRUE: связные компоненты класса «поле»."""
    lab, _ = ndi.label(p[0] > np.maximum(p[1], t if t != .5 else 1 - p[0] - p[1]))
    n = np.bincount(lab.ravel()); k = n >= min_px; k[0] = False; return np.where(k[lab], lab, 0)


def oversegment(p, te=.5, a=.5):
    e = ndi.gaussian_filter(p[1] - a * p[2], 1.5); mask = (p[0] > te) | ((p[1] > .5) & (ndi.uniform_filter(p[0], 5) > te))
    mk, _ = ndi.label(local_minima(np.round(e / .005).astype(np.int16)) & mask, np.ones((3, 3))); return watershed(e, mk, mask=mask)


def merge(lab, pb, tm=.35, min_px=40, max_small=.7):
    """Жадное слияние по средней силе общей границы; осколки < min_px уходят к соседу с самой слабой границей."""
    s = ndi.maximum_filter(pb, 3); n = lab.max() + 1; area = np.bincount(lab.ravel(), minlength=n).astype(float); area[0] = 0
    A, B, V = [], [], []
    for u, v, x, y in ((lab[:, :-1], lab[:, 1:], s[:, :-1], s[:, 1:]), (lab[:-1], lab[1:], s[:-1], s[1:])):
        m = (u != v) & (u > 0) & (v > 0); A.append(np.minimum(u, v)[m]); B.append(np.maximum(u, v)[m]); V.append(np.maximum(x, y)[m])
    A, B, V = map(np.concatenate, (A, B, V)); key, ix = np.unique(A.astype(np.int64) * n + B, return_inverse=True)  # только граничные пиксели
    S, C = np.bincount(ix, V), np.bincount(ix); nb = [dict() for _ in range(n)]
    for k, q, c in zip(key, S, C): i, j = divmod(int(k), n); nb[i][j] = nb[j][i] = (q, c)
    par = np.arange(n); cost = lambda i, j: nb[i][j][0] / nb[i][j][1]
    def prio(i, j):
        v = cost(i, j); return v - 1 if min(area[i], area[j]) < min_px and v < max_small else v
    hp = [(prio(i, j), i, j) for i in range(n) for j in nb[i] if i < j]; heapq.heapify(hp)
    while hp:
        v, i, j = heapq.heappop(hp)
        if v >= tm: break
        if par[i] != i or par[j] != j or j not in nb[i] or abs(prio(i, j) - v) > 1e-9: continue
        if len(nb[i]) < len(nb[j]): i, j = j, i
        par[j] = i; area[i] += area[j]; del nb[i][j]
        for k, (q, c) in nb[j].items():
            if k == i: continue
            q0, c0 = nb[i].get(k, (0, 0)); nb[i][k] = nb[k][i] = (q0 + q, c0 + c); nb[k].pop(j, None)
        nb[j] = {}
        for k in nb[i]: heapq.heappush(hp, (prio(i, k), min(i, k), max(i, k)))
    for i in range(n):
        while par[i] != par[par[i]]: par[i] = par[par[i]]
    out = par[lab]; k = np.bincount(out.ravel(), minlength=n) >= min_px; k[0] = False; return np.where(k[out], out, 0)


def confident(lab, p, tc):
    """Отсев полос дороги и огородов: средняя уверенность «поле и не граница» по полигону."""
    if not tc: return lab
    n = np.maximum(np.bincount(lab.ravel()), 1); k = np.bincount(lab.ravel(), (p[0] * (1 - p[1])).ravel()) / n >= tc; k[0] = False; return np.where(k[lab], lab, 0)


def segment(p, te=.5, tm=.35, a=.5, min_px=40, tc=0., clip=.35):
    """clip вырезает из полей саму дорогу: пиксели, где «поле» менее вероятно."""
    return np.where(p[0] >= clip, confident(merge(oversegment(p, te, a), p[1], tm, min_px), p, tc), 0)
