"""Карта полей для произвольной территории. Три стадии, каждую можно прервать и продолжить.

  prob    снимки (кэш, недостающее из GEE) -> вероятности по плиткам 10 км
          python scripts/10_map.py prob --out map/имя --bounds 180090 6062410 477510 6316450 --ckpt models/fields_s2.pt
          (на двух картах: CUDA_VISIBLE_DEVICES=0 ... --shard 0 2 и CUDA_VISIBLE_DEVICES=1 ... --shard 1 2)
  raster  плитки -> единая мозаика prob_5m.tif, byte, 5 м: каналы поле, граница, расстояние (0..255) с пирамидами; после сверки плитки удаляются
  vector  мозаика -> поля, GeoParquet: контуры без пиксельных ступеней, дырки мельче 0,5 га закрыты
Координаты --bounds в EPSG:32639. Вместо них можно дать контур территории: --area region.gpkg (карта обрезается по нему). Несколько --ckpt = ансамбль.
"""
import sys, argparse, importlib, json, time, numpy as np, pandas as pd, geopandas as gpd, rasterio
from pathlib import Path; from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from rasterio.transform import from_origin; from rasterio.windows import Window; from rasterio.enums import Resampling
import shapely, shutil; from shapely.geometry import box; from shapely import prepare; from contourpy import contour_generator
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from s2fields.config import *; from s2fields.post import *
CTX, BL = 500, 3                                      # полоса соседей, пикселей 10 м; сторона блока плиток, считаемых за раз


def grid(a):
    x0, y0, x1, y1 = a.bounds; q = [(r, c) for r in range(int((Y1 - y1) // TILE_M), int((Y1 - y0 - 1) // TILE_M) + 1) for c in range(int((x0 - X0) // TILE_M), int((x1 - 1 - X0) // TILE_M) + 1)]
    if not a.area: return q
    u = area(a); prepare(u); return [k for k in q if u.intersects(box(*tile_bounds(*k)))]


def area(a): return gpd.read_file(a.area).to_crs(EPSG).geometry.make_valid().union_all()


def nb(load, r, c, S, k, n, shp):                     # плитка n x n с полосой соседей k <= n
    o = np.zeros((*shp, n + 2 * k, n + 2 * k), np.uint8); sl = lambda d: slice(-k, None) if d < 0 else slice(0, k) if d > 0 else slice(None); at = {-1: 0, 0: k, 1: k + n}
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if (r + i, c + j) in S: v = load(r + i, c + j)[..., sl(i), sl(j)]; o[..., at[i]:at[i] + v.shape[-2], at[j]:at[j] + v.shape[-1]] = v
    return o


def prob(a):
    from s2fields.infer import load_net, predict_grid; from s2fields.data import load_x
    nets = [load_net(c) for c in a.ckpt]; yrs = a.years or nets[0][1]["years"]; rc = grid(a); S = set(rc); P = Path(a.out) / "prob"; P.mkdir(parents=True, exist_ok=True); t = time.time()
    json.dump(dict(bounds=a.bounds, ckpt=a.ckpt, years=yrs), open(Path(a.out) / "run.json", "w"), indent=1)
    need = [(y, r, c) for r, c in rc for y in yrs if not (TILES / f"{r}_{c}_{y}.npy").exists()]
    if a.ready:                                       # снимки качает другой процесс: берём плитки, у которых они уже есть вместе с соседями
        miss = {(r, c) for _, r, c in need}; hold = {(r + i, c + j) for r, c in miss for i in (-1, 0, 1) for j in (-1, 0, 1)}; print("ждут снимков", len(hold & S), flush=True)
    elif need:
        import ee; ee.Initialize(project=EE_PROJECT); f = importlib.import_module("02_fetch"); print("докачать", len(need), flush=True)
        with ThreadPoolExecutor(12) as ex: list(ex.map(lambda j: f.job(*j), need))
    todo = [k for k in rc if not (P / f"{k[0]}_{k[1]}.npy").exists() and not (a.ready and k in hold)]; B = {}
    for r, c in todo: B.setdefault((r // BL, c // BL), []).append((r, c))
    keys = sorted({(r // BL, c // BL) for r, c in rc})[a.shard[0]::a.shard[1]]; keys = [k for k in keys if k in B]; done = 0; tot = sum(len(B[k]) for k in keys); W = BL * TPX + 2 * CTX
    for n, (R, C) in enumerate(keys, 1):                  # окна 512 идут по сетке, общей для всей карты: на стыках плиток и блоков прогноз совпадает точно
        x = np.zeros((len(yrs) * len(PERIODS), len(BANDS), W, W), np.uint8)
        for i in range(-1, BL + 1):
            for j in range(-1, BL + 1):
                k = (R * BL + i, C * BL + j)
                if k not in S: continue
                y0, x0 = CTX + i * TPX, CTX + j * TPX; u0, v0, u1, v1 = max(y0, 0), max(x0, 0), min(y0 + TPX, W), min(x0 + TPX, W)
                x[..., u0:u1, v0:v1] = np.concatenate([q[..., u0-y0:u1-y0, v0-x0:v1-x0] for q in load_x(*k, yrs)])
        p = sum(predict_grid(m, x) for m, _ in nets) / len(nets)
        for r, c in B[R, C]:
            y0, x0 = CTX + (r - R * BL) * TPX, CTX + (c - C * BL) * TPX; w = np.s_[..., y0*UP:(y0+TPX)*UP, x0*UP:(x0+TPX)*UP]; q = (p[w] * 255).round().astype(np.uint8); ok = (x[..., y0:y0+TPX, x0:x0+TPX] > 0).any((0, 1)); q[:, ~ok.repeat(2, 0).repeat(2, 1)] = 0
            np.save(P / f"tmp{a.shard[0]}.npy", q); (P / f"tmp{a.shard[0]}.npy").replace(P / f"{r}_{c}.npy")
        done += len(B[R, C]); print(done, tot, round((time.time() - t) / done, 2), "с/плитка", flush=True)
    print("DONE prob", flush=True)


def raster(a):
    rc = grid(a); (r0, c0), (r1, c1) = np.min(rc, 0), np.max(rc, 0); R, C = int(r1 - r0 + 1), int(c1 - c0 + 1)
    with rasterio.open(Path(a.out) / "prob_5m.tif", "w", driver="GTiff", width=C * N, height=R * N, count=3, dtype="uint8", crs=f"EPSG:{EPSG}", transform=from_origin(X0 + c0 * TILE_M, Y1 - r0 * TILE_M, 5, 5), tiled=True, compress="deflate", BIGTIFF="YES", num_threads=16, SPARSE_OK="TRUE") as o:
        for r, c in rc: o.write(np.load(Path(a.out) / f"prob/{r}_{c}.npy"), window=Window((c - c0) * N, (r - r0) * N, N, N))
        for i, d in enumerate(("field", "boundary", "distance"), 1): o.set_band_description(i, d)
        o.build_overviews([2, 4, 8, 16, 32], Resampling.average)
    with rasterio.open(Path(a.out) / "prob_5m.tif") as o: bad = [k for k in rc if not np.array_equal(o.read(window=Window((k[1] - c0) * N, (k[0] - r0) * N, N, N)), np.load(Path(a.out) / f"prob/{k[0]}_{k[1]}.npy"))]
    if bad: sys.exit(f"мозаика не совпала с плитками, плитки оставлены: {bad[:5]}")
    shutil.rmtree(Path(a.out) / "prob"); print("DONE raster")


def outline(l, x0, y0, s=2, tol=3):                   # контуры без ступеней: сглаженная маска поля (s, пикселей 5 м), изолиния 0,5, упрощение tol, м. Граница соседей остаётся общей
    G, I = [], []
    for i, o in enumerate(ndi.find_objects(l), 1):
        if o is None: continue
        u, v = [slice(max(z.start - 4 * s, 0), z.stop + 4 * s) for z in o]; P, O = contour_generator(z=ndi.gaussian_filter(np.pad((l[u, v] == i).astype(np.float32), 1), s), fill_type="OuterOffset").filled(.5, 2)
        for q, f in zip(P, O): R = [q[j:k] * [5, -5] + [x0 + 5 * (v.start - .5), y0 - 5 * (u.start - .5)] for j, k in zip(f[:-1], f[1:])]; G.append(shapely.Polygon(R[0], R[1:])); I.append(i)
    return shapely.set_precision(shapely.make_valid(shapely.simplify(np.array(G, dtype=object), tol)), .1), np.array(I, int)


def fill(g, m2):                                      # закрыть дырки меньше m2, если внутри нет другого поля
    k = np.flatnonzero(shapely.get_num_interior_rings(g.geometry.values)); own, H = [], []
    for i in k: q = [shapely.Polygon(r) for r in g.geometry.values[i].interiors]; H += q; own += [i] * len(q)
    H, own = np.array(H, dtype=object), np.array(own, int); m = shapely.area(H) < m2; H, own = H[m], own[m]; busy = np.unique(shapely.STRtree(shapely.point_on_surface(g.geometry.values)).query(H, predicate="contains")[0]); ok = np.ones(len(H), bool); ok[busy] = False
    drop = {(i, h.exterior.coords[0]) for i, h in zip(own[ok], H[ok])}; v = g.geometry.values.copy()
    for i in np.unique(own[ok]): v[i] = shapely.Polygon(v[i].exterior, [r for r in v[i].interiors if (i, r.coords[0]) not in drop])
    g["geometry"] = v; return len(drop)


def vec(k):                                           # поле принадлежит плитке, где лежит его внутренняя точка
    f, r, c, kw, h = k; b = tile_bounds(r, c); x0, y0 = b[0] - h * 5, b[3] + h * 5
    with rasterio.open(f) as o: p = o.read(window=Window(round((x0 - o.transform.c) / 5), round((o.transform.f - y0) / 5), N + 2 * h, N + 2 * h), boundless=True, fill_value=0).astype(np.float32) / 255
    if p[0].max() < .3: return None
    l = segment(p, **kw).astype(np.int32)
    if not l.max(): return None
    n = np.maximum(np.bincount(l.ravel()), 1); cf = np.bincount(l.ravel(), (p[0] * (1 - p[1])).ravel()) / n
    g, i = outline(l, x0, y0); g = gpd.GeoDataFrame({"conf": cf[i]}, geometry=g, crs=EPSG); g = g[g.area > 3000]; q = g.representative_point()
    g = g[(q.x >= b[0]) & (q.x < b[2]) & (q.y > b[1]) & (q.y <= b[3])]; w = g.bounds; g["cut"] = (w.minx < x0 + 15) | (w.maxx > b[2] + h * 5 - 15) | (w.miny < b[1] - h * 5 + 15) | (w.maxy > y0 - 15)
    return vec((f, r, c, kw, 1000)) if h < 1000 and g.cut.any() else g    # очень большое поле упёрлось в край окна: повтор с окном шире


def vector(a):
    e = json.load(open(a.params)); kw = e["ws"]["params"] if "ws" in e else e; rc = grid(a); t = time.time()
    with ProcessPoolExecutor(a.workers) as ex: G = [g for g in ex.map(vec, [(str(Path(a.out) / "prob_5m.tif"), r, c, kw, 500) for r, c in rc]) if g is not None and len(g)]
    g = gpd.GeoDataFrame(pd.concat(G, ignore_index=True), crs=EPSG); g = g.explode(ignore_index=True); g = g[g.geom_type == "Polygon"].reset_index(drop=True)
    i, j = g.sindex.query(g.geometry, predicate="intersects"); m = i < j; i, j = i[m], j[m]; ar = g.area.values   # дубли крупных полей на швах
    ov = g.geometry.iloc[i].reset_index(drop=True).intersection(g.geometry.iloc[j].reset_index(drop=True)).area.values; sm = np.where(ar[i] < ar[j], i, j); dup = np.unique(sm[ov > .5 * ar[sm]])
    g = g.drop(g.index[dup]).reset_index(drop=True); nh = fill(g, 5000); u = area(a) if a.area else box(*a.bounds); prepare(u); g = g[u.intersects(g.geometry.values)]; g["area_ha"] = (g.to_crs(6933).area / 1e4).round(2); g["conf"] = g.conf.round(3); g = g[g.area_ha >= .3]; g = g.loc[g.hilbert_distance().sort_values().index].reset_index(drop=True); cut = int(g.pop("cut").sum()); g.insert(0, "id", g.index + 1)
    g.to_parquet(Path(a.out) / "fields.parquet", compression="zstd", write_covering_bbox=True); print("полей", len(g), "га", round(g.area_ha.sum()), "медиана", g.area_ha.median(), "дублей на швах", len(dup), "закрыто дырок", nh, "обрезано краем окна", cut, "время, с", round(time.time() - t))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("stage", choices=["prob", "raster", "vector"]); A("--out", required=True)
    A("--bounds", type=float, nargs=4, default=[180090, 6062410, 477510, 6316450]); A("--area"); A("--ckpt", nargs="+", default=["models/fields_s2.pt"]); A("--years", type=int, nargs="+"); A("--ready", action="store_true")
    A("--shard", type=int, nargs=2, default=[0, 1]); A("--params", default="models/post.json"); A("--workers", type=int, default=10); a = ap.parse_args()
    if a.area: a.bounds = [float(v) for v in gpd.read_file(a.area).to_crs(EPSG).total_bounds]
    globals()[a.stage](a)
