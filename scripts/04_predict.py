"""Вероятности по плиткам сплита -> runs/<name>/prob/<r>_<c>.npy (uint8, 3 канала, 5 м)."""
import sys, argparse, numpy as np, pandas as pd, torch
sys.path.insert(0, "."); from s2fields.config import *; from s2fields.infer import *
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--splits", nargs="+", default=["val", "test", "ext"])
ap.add_argument("--years", type=int, nargs="+"); ap.add_argument("--tag", default="prob"); ap.add_argument("--tta", action="store_true"); ap.add_argument("--fold", type=int); ap.add_argument("--out"); a = ap.parse_args()
net, ar = load_net(DATA / "runs" / a.name / "last.pt"); out = DATA / a.out if a.out else DATA / "runs" / a.name / a.tag; out.mkdir(exist_ok=True); q = pd.read_csv(DATA / "tiles.csv")
if a.fold is not None: q = q[(q.r + q.c) % 2 == a.fold]
for r, c in q[q.split.isin(a.splits)][["r", "c"]].values:
    p = predict(net, np.concatenate(load_x(r, c, a.years or ar["years"], False)), tta=a.tta); np.save(out / f"{r}_{c}.npy", (p * 255).round().astype(np.uint8))
print("DONE", a.name, a.tag)
