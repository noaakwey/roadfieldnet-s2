"""Независимые признаки пашни из GEE по плиткам: aux/<r>_<c>.npy (3,1000,1000) uint8.
0: класс ESA WorldCover 2021; 1: средняя вероятность crops Dynamic World за май-сентябрь 2023-2025, *255; 2: пашня GLAD 2019 (1), 255 - нет.
python scripts/13_aux.py LIST.csv"""
import sys, time, os, numpy as np, pandas as pd, ee
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "."); from s2fields.config import *
AUX = DATA / "aux"; AUX.mkdir(exist_ok=True); ee.Initialize(project=EE_PROJECT)


def job(k):
    r, c = k; p = AUX / f"{r}_{c}.npy"
    if p.exists(): return
    x0, y0, x1, y1 = tile_bounds(r, c); g = ee.Geometry.Rectangle([x0, y0, x1, y1], proj=f"EPSG:{EPSG}", geodesic=False)
    dw = ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1").filterBounds(g).filterDate("2023-05-01", "2025-10-01").filter(ee.Filter.calendarRange(5, 9, "month")).select("crops").mean().multiply(255)
    im = ee.Image.cat([ee.ImageCollection("ESA/WorldCover/v200").mosaic().select("Map").rename("a"), dw.rename("b"), ee.ImageCollection("users/potapovpeter/Global_cropland_2019").mosaic().rename("c")]).unmask(0).round().toUint8()
    req = {"expression": im, "fileFormat": "NUMPY_NDARRAY", "grid": {"dimensions": {"width": TPX, "height": TPX}, "crsCode": f"EPSG:{EPSG}", "affineTransform": {"scaleX": 10, "shearX": 0, "translateX": x0, "shearY": 0, "scaleY": -10, "translateY": y1}}}
    for i in range(6):
        try: a = ee.data.computePixels(req); np.save(p, np.stack([a[n] for n in a.dtype.names])); return
        except Exception as e: err = e; time.sleep(5 * 2 ** i)
    print("FAIL", k, str(err)[:200], flush=True)


if __name__ == "__main__":
    q = pd.concat([pd.read_csv(f)[["r", "c"]] for f in sys.argv[1:]]).drop_duplicates().values.tolist(); t = time.time()
    with ThreadPoolExecutor(12) as ex: list(ex.map(job, q))
    print("DONE", len(q), round(time.time() - t), "с")
