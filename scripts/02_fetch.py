"""Композиты S2 L2A из Earth Engine по плиткам из tiles.csv: (год, сезон, канал, 1000, 1000) uint8, 0 = нет данных.

Возобновляемо.
python scripts/02_fetch.py [--splits ext test val train] [--threads 12]
"""
import sys, argparse, time, os, numpy as np, pandas as pd, ee
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, "."); from s2fields.config import *


def composite(year, region):
    s2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED"); csp = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    out = []
    for a, b in PERIODS:
        end = ee.Date(f"{year}-{b}").advance(1, "day")
        col = (s2.filterBounds(region).filterDate(f"{year}-{a}", end).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", 95))
               .linkCollection(csp, ["cs_cdf"]).map(lambda i: i.updateMask(i.select("cs_cdf").gte(.85))))
        med = col.select(list(BANDS)).median()
        # 1..255 для данных, 0 оставляем под «нет снимка»
        out += [med.select(n).divide(m).clamp(0, 1).multiply(254).add(1).round().rename(f"{n}_{a[:2]}") for n, m in zip(BANDS, MAXV)]
    return ee.Image.cat(out).unmask(0).toUint8()


def fetch(year, r, c):
    x0, y0, x1, y1 = tile_bounds(r, c)
    reg = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=f"EPSG:{EPSG}", geodesic=False)
    req = {"expression": composite(year, reg), "fileFormat": "NUMPY_NDARRAY", "grid": {
        "dimensions": {"width": TPX, "height": TPX}, "crsCode": f"EPSG:{EPSG}",
        "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -10, "translateY": y1}}}
    for k in range(6):
        try:
            a = ee.data.computePixels(req); return np.stack([a[n] for n in a.dtype.names])
        except Exception as e:
            err = e; time.sleep(5 * 2 ** k)
    raise err


def job(year, r, c):
    p = TILES / f"{r}_{c}_{year}.npy"
    if p.exists(): return "skip"
    a = fetch(year, r, c)
    tmp = p.with_suffix(".tmp.npy"); np.save(tmp, a.reshape(len(PERIODS), len(BANDS), TPX, TPX)); os.replace(tmp, p)
    return "ok"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--splits", nargs="+", default=["ext", "test", "val", "train"]); ap.add_argument("--threads", type=int, default=12); ap.add_argument("--list", help="csv со столбцами r,c"); ap.add_argument("--grid", type=int, nargs=4, help="r0 r1 c0 c1 включительно, вместо сплитов"); ap.add_argument("--years", type=int, nargs="+", default=list(YEARS)); a = ap.parse_args()
    ee.Initialize(project=EE_PROJECT); q = pd.read_csv(DATA / "tiles.csv"); TILES.mkdir(parents=True, exist_ok=True)
    jobs = [(y, r, c) for s in a.splits for r, c in q[q.split == s][["r", "c"]].values.tolist() for y in a.years]
    if a.grid: jobs = [(y, r, c) for r in range(a.grid[0], a.grid[1] + 1) for c in range(a.grid[2], a.grid[3] + 1) for y in a.years]
    if a.list: jobs = [(y, r, c) for r, c in pd.read_csv(a.list)[["r", "c"]].values.tolist() for y in a.years]
    t = time.time(); fail = 0
    with ThreadPoolExecutor(a.threads) as ex:
        fs = {ex.submit(job, *j): j for j in jobs}
        for n, f in enumerate(as_completed(fs), 1):
            try: f.result()
            except Exception as e: fail += 1; print("FAIL", fs[f], str(e)[:200], flush=True)
            if n % 40 == 0: print(n, len(jobs), round(time.time() - t), "s", flush=True)
    print("DONE fail", fail, flush=True)
