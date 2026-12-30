"""Способ применения с общей сеткой окон на эталоне: python scripts/21_eval_grid.py --name volga_ft --size 512 --tag prob512 [--shard i n]; затем 05_eval.py --tag prob512"""
import sys, argparse, importlib, numpy as np, pandas as pd
sys.path.insert(0, "."); sys.path.insert(0, "scripts"); from s2fields.config import *; from s2fields.infer import *; M = importlib.import_module("10_map")
ap = argparse.ArgumentParser(); A = ap.add_argument; A("--name", required=True); A("--size", type=int, default=512); A("--tag", required=True); A("--shard", type=int, nargs=2, default=[0, 1]); A("--list"); a = ap.parse_args()
net, ar = load_net(DATA / "runs" / a.name / "last.pt"); Y = ar["years"]; C = 500 if a.size > 250 else 250; out = DATA / "runs" / a.name / a.tag; out.mkdir(exist_ok=True); q = pd.read_csv(a.list or DATA / "tiles.csv"); q = q if a.list else q[q.split.isin(["val", "test", "ext"])]
class Have:
    def __contains__(s, k): return all((TILES / f"{k[0]}_{k[1]}_{y}.npy").exists() for y in Y)
for r, c in q[["r", "c"]].values[a.shard[0]::a.shard[1]]:
    x = M.nb(lambda i, j: np.concatenate(load_x(i, j, Y)), r, c, Have(), C, TPX, (len(Y) * len(PERIODS), len(BANDS))); k = C * UP
    np.save(out / f"{r}_{c}.npy", (predict_grid(net, x, a.size)[:, k:-k, k:-k] * 255).round().astype(np.uint8))
print("DONE")
