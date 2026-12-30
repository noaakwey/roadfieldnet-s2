"""Среднее весов нескольких дообучений от одной основы: python scripts/24_soup.py --out soup steppe_256 steppe_512"""
import sys, argparse, shutil, torch
sys.path.insert(0, "."); from s2fields.config import *
ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--out", required=True); a = ap.parse_args(); R = DATA / "runs"
q = [torch.load(R / n / "last.pt", map_location="cpu", weights_only=False) for n in a.runs]; m = q[0]["model"]
for n, v in m.items():
    if v.is_floating_point(): m[n] = sum(z["model"][n] for z in q) / len(q)
(R / a.out).mkdir(exist_ok=True); torch.save(q[0], R / a.out / "last.pt"); shutil.copy(R / a.runs[0] / "args.json", R / a.out / "args.json")
