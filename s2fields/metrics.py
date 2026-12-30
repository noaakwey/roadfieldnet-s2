"""Метрики, честные при неполной разметке.

Полнота - по эталонным полям >= 1 га. Точность - только по предсказанным полям, лежащим в размеченной зоне
не менее чем на половину площади: предсказание на неразмеченной пашне не штрафуется и не засчитывается.
"""
import numpy as np
from scipy import ndimage as ndi
PX_HA = 25 / 1e4


def pairs(inst, max_gap_px=5, min_len=20):
    """Пары соседних эталонных полей с зазором <= 25 м и длиной контакта >= 100 м: здесь лежит дорога/межа."""
    d, (iy, ix) = ndi.distance_transform_edt(inst == 0, return_indices=True); lab = np.where(d <= max_gap_px / 2 + .5, inst[iy, ix], 0)
    K = []
    for u, v in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:])):
        m = (u != v) & (u > 0) & (v > 0); K.append(np.stack([np.minimum(u, v)[m], np.maximum(u, v)[m]], 1))
    k, n = np.unique(np.concatenate(K), axis=0, return_counts=True); return k[n >= min_len]


def compact(a):
    n = np.bincount(a.ravel()); n[0] = max(n[0], 1); k = np.flatnonzero(n); lut = np.zeros(len(n), np.int64); lut[k] = np.arange(len(k)); return k, lut[a]


def evaluate(pred, inst, far, bnd, ext=None, min_ha=1., light=False):
    g, gi = compact(inst); q, qi = compact(pred)
    M = np.bincount((gi * len(q) + qi).ravel(), minlength=len(g) * len(q)).reshape(len(g), len(q)).astype(float); ga, qa = M.sum(1), M.sum(0)
    if g[0] != 0 or q[0] != 0: raise ValueError("нет фона")
    iou = M / np.maximum(ga[:, None] + qa[None] - M, 1); iou[0] = 0; iou[:, 0] = 0
    big = ga * PX_HA >= min_ha; big[0] = False
    inz = np.bincount(qi.ravel(), (far == 0).ravel(), len(q)) / np.maximum(qa, 1); cand = (inz >= .5) & (qa * PX_HA >= min_ha); cand[0] = False
    best, bq = iou.max(1), iou.argmax(1); r = {"n_gt": int(big.sum()), "n_pred": int(cand.sum())}
    for t in (.5, .7, .8): r[f"tp{int(t*100)}"] = int((best[big] >= t).sum()); r[f"tpp{int(t*100)}"] = int((iou.max(0)[cand] >= t).sum())
    if light: return r
    r["iou_sum"] = float(best[big].sum()); r["iou_area"] = float((best * ga)[big].sum()); r["area"] = float(ga[big].sum())
    m = np.where(np.arange(len(q)) > 0, M, 0); mq = m.argmax(1); mv = m.max(1)
    r["over_sum"] = float((1 - mv / ga)[big].sum()); r["under_sum"] = float((1 - mv / np.maximum(qa[mq], 1))[big].sum())
    ix = {v: i for i, v in enumerate(g)}; P = [(ix[a], ix[b]) for a, b in pairs(inst) if big[ix[a]] and big[ix[b]]]
    r["n_pairs"] = len(P); r["pairs_split"] = int(sum(mq[a] != mq[b] and mv[a] > 0 and mv[b] > 0 for a, b in P))
    # граница: допуск 10 м, внутри размеченной зоны
    e = np.zeros(pred.shape, bool); e[:, 1:] |= pred[:, 1:] != pred[:, :-1]; e[1:] |= pred[1:] != pred[:-1]
    t = np.zeros(pred.shape, bool); t[:, 1:] |= inst[:, 1:] != inst[:, :-1]; t[1:] |= inst[1:] != inst[:-1]
    z = far == 0; de, dt = ndi.distance_transform_edt(~e), ndi.distance_transform_edt(~t)
    r["b_tp_p"], r["b_p"] = int((dt[e & z] <= 2).sum()), int((e & z).sum()); r["b_tp_r"], r["b_r"] = int((de[t] <= 2).sum()), int(t.sum())
    x = pred > 0 if ext is None else ext; y = inst > 0
    r["tp"], r["fp"], r["fn"] = int((x & y).sum()), int((x & ~y).sum()), int((~x & y).sum()); return r


def f1sel(rs):
    s = {k: sum(r[k] for r in rs) for k in rs[0]}
    return sum(2 * s[f"tp{t}"] / s["n_gt"] * s[f"tpp{t}"] / max(s["n_pred"], 1) / max(s[f"tp{t}"] / s["n_gt"] + s[f"tpp{t}"] / max(s["n_pred"], 1), 1e-9) for t in (50, 70)) / 2


def summary(rs):
    s = {k: sum(r[k] for r in rs) for k in rs[0]}; f = lambda p, r: 2 * p * r / max(p + r, 1e-9); o = {"n_gt": s["n_gt"], "n_pred": s["n_pred"]}
    for t in (50, 70, 80): o[f"R{t}"] = s[f"tp{t}"] / s["n_gt"]; o[f"P{t}"] = s[f"tpp{t}"] / max(s["n_pred"], 1); o[f"F1_{t}"] = f(o[f"R{t}"], o[f"P{t}"])
    o["mIoU_obj"] = s["iou_sum"] / s["n_gt"]; o["mIoU_area"] = s["iou_area"] / s["area"]; o["overseg"] = s["over_sum"] / s["n_gt"]; o["underseg"] = s["under_sum"] / s["n_gt"]
    o["pairs_split"] = s["pairs_split"] / max(s["n_pairs"], 1); o["n_pairs"] = s["n_pairs"]
    o["bF1_10m"] = f(s["b_tp_p"] / max(s["b_p"], 1), s["b_tp_r"] / max(s["b_r"], 1)); o["pixIoU"] = s["tp"] / (s["tp"] + s["fp"] + s["fn"]); o["pixR"] = s["tp"] / (s["tp"] + s["fn"])
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in o.items()}
