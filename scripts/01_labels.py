"""Чистка и объединение эталонов, разбиение плиток 10 км на train/val/test/ext.

T - выверенные контуры (Татарстан), S - оцифровка студентов (Чувашия). Где они перекрываются, берётся T.
ext - кластеры T восточнее x = 390 км: в обучении, подборе порогов и выборе модели не участвуют.
"""
import sys, json, numpy as np, geopandas as gpd, pandas as pd
from shapely.geometry import box
sys.path.insert(0, "."); from s2fields.config import *

def polys(g):
    g = g[~g.geometry.isna()].copy(); g["geometry"] = g.geometry.make_valid()
    g = g.explode(ignore_index=True); g = g[g.geom_type == "Polygon"].reset_index(drop=True)
    return g.to_crs(EPSG)

rep = {}
t = polys(gpd.read_file(T_SHP)); rep["T_in"] = len(t)
t = t[t.kod == 1]
t["ha"] = t.area / 1e4
# заглушки: огромные почти выпуклые оболочки, внутри которых лежат другие поля или нет деталей
nv = t.geometry.apply(lambda p: len(p.exterior.coords)); hull = t.area / t.convex_hull.area
bad = (t.ha > 1000) & (hull > .97) | (t.ha > 2500)
print(t[t.ha > 700].assign(nv=nv, hull=hull, bad=bad)[["ha", "nv", "hull", "bad"]].sort_values("ha").to_string())
rep["T_dummy"] = int(bad.sum()); dummy = t[bad]; t = t[~bad & (t.ha > .3)]
s = polys(gpd.read_file(S_GPKG)); rep["S_in"] = len(s)
rej = set(gpd.read_file(S_QC, layer="rejected").uid); s = s[~s.uid.isin(rej)]; s["ha"] = s.area / 1e4
s = s[(s.ha > .3) & (s.ha < 2500)].reset_index(drop=True)
# S уступает T: вычитаем и бросаем то, где потеряно больше 20 %
inter = gpd.overlay(s.reset_index()[["index", "geometry"]], t[["geometry"]], how="intersection", keep_geom_type=True)
lost = inter.assign(a=inter.area).groupby("index").a.sum() / s.area
drop = lost[lost > .2].index; rep["S_overT"] = len(drop); s = s.drop(drop)
g = pd.concat([t.assign(src="T")[["src", "geometry"]], s.assign(src=s.source.str[:2].radd("S"))[["src", "geometry"]]], ignore_index=True)
g = gpd.GeoDataFrame(g, crs=EPSG)
# дубли внутри объединения: полигон, накрытый другим более чем на 60 %
i, j = g.sindex.query(g.geometry, predicate="intersects"); m = i < j; i, j = i[m], j[m]
a = g.geometry.iloc[i].reset_index(drop=True).intersection(g.geometry.iloc[j].reset_index(drop=True)).area.values
ar = g.area.values; small = np.where(ar[i] < ar[j], i, j); d = np.unique(small[a / ar[small] > .6])
rep["nested_removed"] = len(d); g = g.drop(g.index[d]).reset_index(drop=True)
g["ha"] = g.area / 1e4
c = g.centroid; g["r"] = ((Y1 - c.y) // TILE_M).astype(int); g["c"] = ((c.x - X0) // TILE_M).astype(int)
g.to_file(DATA / "labels.gpkg", driver="GPKG"); dummy[["geometry"]].to_file(DATA / "dummy.gpkg", driver="GPKG")

q = g.assign(T=g.src == "T").groupby(["r", "c"]).agg(n=("ha", "size"), ha=("ha", "sum"), T=("T", "mean")).reset_index()
q = q[(q.ha > 300) & (q.n >= 5)].reset_index(drop=True)
rng = np.random.default_rng(42); q["split"] = "train"
ext = X0 + q.c * TILE_M >= 390000 - TILE_M / 2; q.loc[ext, "split"] = "ext"
for k in (True, False):       # отдельно по регионам: 12 % val, 18 % test
    ix = rng.permutation(q.index[(~ext) & ((q["T"] > .5) == k)]); n = len(ix)
    q.loc[ix[:round(.12 * n)], "split"] = "val"; q.loc[ix[round(.12 * n):round(.30 * n)], "split"] = "test"
q["region"] = np.where(q["T"] > .5, "T", "S"); q.to_csv(DATA / "tiles.csv", index=False)
print(q.groupby(["region", "split"]).agg(tiles=("n", "size"), n=("n", "sum"), ha=("ha", "sum")).round(0))
rep["out"] = len(g); json.dump(rep, open(DATA / "labels_report.json", "w"), indent=1); print(rep)
