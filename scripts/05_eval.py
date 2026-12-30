"""Подбор постобработки на val, затем одна оценка на test и ext. python scripts/05_eval.py --name r3 [--tag prob]"""
import sys, argparse, json, itertools, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "."); from s2fields.config import *; from s2fields.post import *; from s2fields.metrics import *


def one(k):
    d, r, c, method, kw = k; p = np.load(f"{d}/{r}_{c}.npy").astype(np.float32) / 255
    i = np.load(LAB / f"{r}_{c}_inst.npy"); far = np.load(LAB / f"{r}_{c}_tgt.npy", mmap_mode="r")[2].copy()
    if "tms" in kw:                                  # подбор: пересегментация одна на все tm
        l = oversegment(p, kw["te"], kw["a"]); ms = [merge(l, p[1], tm) for tm in kw["tms"]]; return [evaluate(confident(m, p, tc), i, far, None, light=True) for m in ms for tc in kw["tcs"]]
    if method == "cct": return [evaluate(cc_instances(p, t), i, far, None, light=True) for t in kw["ts"]]
    return evaluate((cc_instances if method == "cc" else segment)(p, **kw), i, far, None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--tag", default="prob"); ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--methods", nargs="+", default=["cc", "ws"]); a = ap.parse_args(); d = DATA / "runs" / a.name / a.tag; q = pd.read_csv(DATA / "tiles.csv"); res = {}
    TS = (.4, .5, .6, .7); TM = (.4, .6, .7, .8, .88, .92, .95); TC = (.4, .5, .6)
    grid = {"cc": [("cct", dict(ts=TS), [dict(t=t) for t in TS])],
            "ws": [("ws", dict(te=te, a=al, tms=TM, tcs=TC), [dict(te=te, a=al, tm=t, tc=tc) for t in TM for tc in TC]) for te in (.3, .4, .5) for al in (1.,)]}
    with ProcessPoolExecutor(a.workers) as ex:
        def run(sp, m, kws):
            ks = q[q.split == sp][["r", "c", "region"]].values; R = list(ex.map(one, [(str(d), r, c, m, kw) for kw in kws for r, c, _ in ks])); n = len(ks)
            return [(R[i*n:(i+1)*n], ks[:, 2]) for i in range(len(kws))]
        for m in a.methods:
            v = []
            for mm, kws, names in grid[m]:
                R = run("val", mm, [kws])[0][0]; v += [(f1sel([x[j] for x in R]), n) for j, n in enumerate(names)]
            best, kw = max(v, key=lambda z: z[0]); res[m] = {"params": kw, "val_score": best, "grid": [(round(x, 4), n) for x, n in v]}
            for sp in ("val", "test", "ext"):
                R, reg = run(sp, m, [kw])[0]; res[m][sp] = summary(R)
                if sp == "test":
                    for g in "TS": res[m][f"test_{g}"] = summary([x for x, y in zip(R, reg) if y == g])
                json.dump(R, open(DATA / "runs" / a.name / f"{a.tag}_{m}_{sp}_tiles.json", "w"))
    json.dump(res, open(DATA / "runs" / a.name / f"{a.tag}_eval.json", "w"), indent=1)
    for m in res: print(a.name, a.tag, m, res[m]["params"]); print(pd.DataFrame({s: v for s, v in res[m].items() if s not in ("params", "val_score", "grid")}).T.to_string())
