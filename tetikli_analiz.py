# -*- coding: utf-8 -*-
"""Tetikli Mekân – Genelleştirilmiş Yüzey Akışı ve Tehlike Analiz Araç Seti.

Yalnızca analiz üretir; çözüm, müdahale veya eşik/kademe seçimi yapmaz.
Herhangi bir çalışma alanı (alan sınırı + DEM + OSM) ve H3 çözünürlüğü ile çalışır.
"""

from __future__ import annotations

import argparse
import heapq
import os
import time
from datetime import datetime
from typing import Any, Dict, List, Tuple

import geopandas as gpd
import h3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import requests
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch
from rasterio.features import rasterize, shapes
from rasterio.warp import Resampling, calculate_default_transform, reproject
from rasterio.windows import from_bounds
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, shape
from shapely.ops import polygonize, unary_union

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------------------
# Çevrimdışı YAML okuyucu
# ---------------------------------------------------------------------------
def _parse_scalar(val: str) -> Any:
    v = val.strip()
    if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
        return v[1:-1]
    if v.lower() in ("true", "evet"):
        return True
    if v.lower() in ("false", "hayir", "hayır"):
        return False
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        return [_parse_scalar(x) for x in inner.split(",")] if inner else []
    try:
        if "." in v or "e" in v.lower():
            return float(v)
        return int(v)
    except ValueError:
        return v


def _strip_comment(line: str) -> str:
    in_s = in_d = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_d:
            in_s = not in_s
        elif ch == '"' and not in_s:
            in_d = not in_d
        elif ch == "#" and not in_s and not in_d:
            return line[:i]
    return line


def load_config(path: str) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except ImportError:
        pass
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            clean = _strip_comment(raw).rstrip()
            if not clean.strip():
                continue
            indent = len(clean) - len(clean.lstrip(" "))
            stripped = clean.strip()
            if ":" not in stripped:
                continue
            k, rest = stripped.split(":", 1)
            k, rest = k.strip(), rest.strip()
            while len(stack) > 1 and indent <= stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            if rest == "":
                nd: Dict[str, Any] = {}
                parent[k] = nd
                stack.append((indent, nd))
            else:
                parent[k] = _parse_scalar(rest)
    return root


OVERPASS_ENDPOINTS = [
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
OVERPASS_HDR = {"User-Agent": "TetikliMekanAnaliz/1.0", "Accept": "application/json"}


def _overpass_query(query: str, timeout: int = 75) -> List[Dict[str, Any]]:
    last_err = None
    for ep in OVERPASS_ENDPOINTS:
        try:
            r = requests.post(ep, data={"data": query}, headers=OVERPASS_HDR, timeout=timeout)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                return r.json().get("elements", [])
            last_err = f"HTTP {r.status_code}"
        except requests.Timeout:
            last_err = f"Zaman aşımı ({ep})"
            continue
        except Exception as exc:
            last_err = str(exc)
            continue
    raise RuntimeError(f"HATA: Overpass sunucularına erişilemedi veya zaman aşımına uğradı (son durum: {last_err}).")


def _download_area_inputs(il: str, ilce: str | None, mahalle: str, out_dir: str) -> Tuple[str, str, str]:
    """--il, --ilce, --mahalle ile OSM sınırı (admin_level 8/9), OSM katmanları ve Copernicus DEM indirir."""
    dl_dir = os.path.join(out_dir, "_indirilen_veri")
    os.makedirs(dl_dir, exist_ok=True)
    sinir_path = os.path.join(dl_dir, "alan_siniri.gpkg")
    osm_path = os.path.join(dl_dir, "osm.gpkg")
    dem_path = os.path.join(dl_dir, "dem_copernicus.tif")

    # 1. Mahalle sınırı (admin_level=8 veya 9)
    mah_clean = mahalle.replace(" Mahallesi", "").strip()
    if ilce:
        q_bnd = f"""
[out:json][timeout:45];
area["name"="{il}"]["admin_level"~"4|6"]->.il;
area["name"="{ilce}"](area.il)->.ilce;
(
  rel(area.ilce)["boundary"="administrative"]["admin_level"~"8|9"]["name"~"{mah_clean}"];
  rel(area.il)["boundary"="administrative"]["admin_level"~"8|9"]["name"~"{mah_clean}"];
);
out geom;
"""
    else:
        q_bnd = f"""
[out:json][timeout:45];
area["name"="{il}"]["admin_level"~"4|6"]->.il;
rel(area.il)["boundary"="administrative"]["admin_level"~"8|9"]["name"~"{mah_clean}"];
out geom;
"""
    els = []
    try:
        els = _overpass_query(q_bnd, timeout=50)
    except RuntimeError:
        els = []
    bnd_geom = None
    for rel in els:
        lines = []
        for m in rel.get("members", []):
            if m.get("type") == "way" and m.get("geometry"):
                coords = [(pt["lon"], pt["lat"]) for pt in m["geometry"]]
                if len(coords) >= 2:
                    lines.append(LineString(coords))
        polys = list(polygonize(lines))
        if polys:
            bnd_geom = unary_union(polys)
            break

    # Overpass bulamazsa Nominatim idari sınır araması
    if bnd_geom is None or bnd_geom.is_empty:
        try:
            q_nom = ", ".join([x for x in [mahalle, ilce, il, "Türkiye"] if x])
            nr = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": q_nom, "format": "json", "polygon_geojson": 1, "limit": 5},
                headers={"User-Agent": "TetikliMekanAnaliz/1.0"},
                timeout=25,
            )
            if nr.status_code == 200:
                for item in nr.json():
                    gj = item.get("geojson", {})
                    if item.get("class") == "boundary" and gj.get("type") in ("Polygon", "MultiPolygon"):
                        bnd_geom = shape(gj)
                        break
        except Exception:
            pass

    if bnd_geom is None or bnd_geom.is_empty:
        raise RuntimeError(
            f"HATA: '{il} / {ilce or '-'} / {mahalle}' için OpenStreetMap'te (admin_level=8 veya 9) idari sınır bulunamadı. "
            "Lütfen mahalle adını kontrol edin veya --alan-siniri ile yerel GPKG verin."
        )

    gpd.GeoDataFrame([{"mahalle": mahalle, "geometry": bnd_geom}], crs="EPSG:4326").to_file(sinir_path, layer="sinir", driver="GPKG")

    # 2. OSM katmanları
    minx, miny, maxx, maxy = bnd_geom.buffer(0.0025).bounds
    bbox_str = f"{miny},{minx},{maxy},{maxx}"
    els_b = _overpass_query(f'[out:json][timeout:75];way["building"]({bbox_str});out geom;')
    els_y = _overpass_query(f'[out:json][timeout:75];way["highway"]({bbox_str});out geom;')
    els_a = _overpass_query(
        f'[out:json][timeout:75];(way["leisure"="park"]({bbox_str});way["amenity"~"school|parking"]({bbox_str});way["landuse"~"grass|recreation_ground|brownfield|greenfield"]({bbox_str}););out geom;'
    )

    b_rows, y_rows, p_rows, o_rows, ot_rows, bos_rows = [], [], [], [], [], []
    for el in els_b + els_y + els_a:
        coords = [(pt["lon"], pt["lat"]) for pt in el.get("geometry", [])]
        if len(coords) < 2:
            continue
        tags = el.get("tags", {})
        ad = tags.get("name", "")
        if "building" in tags and len(coords) >= 4 and coords[0] == coords[-1]:
            b_rows.append({"osm_id": el["id"], "ad": ad, "geometry": Polygon(coords)})
        elif "highway" in tags:
            y_rows.append({"osm_id": el["id"], "highway": tags["highway"], "ad": ad, "geometry": LineString(coords)})
        elif len(coords) >= 4 and coords[0] == coords[-1]:
            poly = Polygon(coords)
            if tags.get("leisure") == "park":
                p_rows.append({"osm_id": el["id"], "ad": ad, "tur": "park", "geometry": poly})
            elif tags.get("amenity") == "school":
                o_rows.append({"osm_id": el["id"], "ad": ad, "tur": "okul", "geometry": poly})
            elif tags.get("amenity") == "parking":
                ot_rows.append({"osm_id": el["id"], "ad": ad, "tur": "otopark", "geometry": poly})
            else:
                bos_rows.append({"osm_id": el["id"], "ad": ad, "tur": "bos_yesil", "geometry": poly})

    for lyr, rows in [("binalar", b_rows), ("yollar", y_rows), ("parklar", p_rows), ("okullar", o_rows), ("otoparklar", ot_rows), ("bos_alanlar", bos_rows)]:
        gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326") if rows else gpd.GeoDataFrame(columns=["osm_id", "ad", "geometry"], crs="EPSG:4326")
        gdf.to_file(osm_path, layer=lyr, driver="GPKG")

    # 3. Copernicus GLO-30 DEM
    d_minx, d_miny, d_maxx, d_maxy = bnd_geom.buffer(0.012).bounds
    lat_i = int(np.floor((d_miny + d_maxy) / 2.0))
    lon_i = int(np.floor((d_minx + d_maxx) / 2.0))
    tile_name = f"Copernicus_DSM_COG_10_N{lat_i:02d}_00_E{lon_i:03d}_00_DEM"
    url = f"https://copernicus-dem-30m.s3.amazonaws.com/{tile_name}/{tile_name}.tif"
    with rasterio.open(url) as src:
        win = from_bounds(d_minx, d_miny, d_maxx, d_maxy, src.transform)
        arr = src.read(1, window=win)
        meta = src.meta.copy()
        meta.update({"height": arr.shape[0], "width": arr.shape[1], "transform": src.window_transform(win)})
        with rasterio.open(dem_path, "w", **meta) as dst:
            dst.write(arr, 1)

    return sinir_path, dem_path, osm_path


def _auto_utm_epsg(gdf: gpd.GeoDataFrame) -> int:
    """Alan merkezine göre otomatik UTM EPSG kodu üretir."""
    g4326 = gdf.to_crs("EPSG:4326") if gdf.crs and gdf.crs.to_epsg() != 4326 else gdf
    c = g4326.geometry.union_all().centroid
    zone = int((c.x + 180.0) // 6.0) + 1
    return (32600 + zone) if c.y >= 0 else (32700 + zone)


def _generate_h3_grid(boundary_gdf: gpd.GeoDataFrame, res: int, mahalle_col: str | None, target_epsg: int) -> gpd.GeoDataFrame:
    """Verilen alan sınırı içinde H3 ızgarası üretir ve mahalle/bölge etiketini atar."""
    b4326 = boundary_gdf.to_crs("EPSG:4326")
    union_4326 = b4326.geometry.union_all()
    polys = list(union_4326.geoms) if isinstance(union_4326, MultiPolygon) else [union_4326]

    cell_ids = set()
    for p in polys:
        if not isinstance(p, Polygon):
            continue
        ext = [(lat, lon) for lon, lat in p.exterior.coords]
        holes = [[(lat, lon) for lon, lat in h.coords] for h in p.interiors]
        hpoly = h3.LatLngPoly(ext, *holes)
        cell_ids |= set(h3.polygon_to_cells(hpoly, res))

    # Küçük alanlarda merkezler sınırı kaçırabilir: dış sınır tamponuyla güvenceye al
    if not cell_ids:
        c = union_4326.centroid
        cell_ids = set(h3.grid_disk(h3.latlng_to_cell(c.y, c.x, res), 1))

    rows = []
    for hid in sorted(cell_ids):
        bnd = h3.cell_to_boundary(hid)
        rows.append({"h3_id": hid, "geometry": Polygon([(lon, lat) for lat, lon in bnd])})

    grid = gpd.GeoDataFrame(rows, crs="EPSG:4326").to_crs(f"EPSG:{target_epsg}")
    b_metric = boundary_gdf.to_crs(f"EPSG:{target_epsg}")
    grid = grid[grid.geometry.intersects(b_metric.geometry.union_all())].reset_index(drop=True)

    # Mahalle / alt bölge etiketi
    if mahalle_col and mahalle_col in b_metric.columns:
        labels = []
        for geom in grid.geometry:
            pt = geom.centroid
            hit = b_metric[b_metric.geometry.contains(pt)]
            if len(hit) > 0:
                labels.append(str(hit[mahalle_col].iloc[0]))
            else:
                dists = b_metric.geometry.distance(pt)
                labels.append(str(b_metric[mahalle_col].iloc[int(dists.idxmin())]))
        grid["mahalle"] = labels
    else:
        grid["mahalle"] = "Çalışma Alanı"

    grid["alan_m2"] = grid.geometry.area.astype(float)
    grid["alan_ha"] = np.round(grid["alan_m2"] / 10000.0, 4)
    return grid


def _reproject_dem_if_needed(dem_path: str, target_epsg: int, out_dir: str) -> str:
    """DEM coğrafi koordinattaysa (örn. EPSG:4326) metrik CRS'e yeniden projekte eder."""
    with rasterio.open(dem_path) as src:
        if src.crs and src.crs.to_epsg() == target_epsg:
            return dem_path
        dst_crs = f"EPSG:{target_epsg}"
        transform, width, height = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        kwargs = src.meta.copy()
        kwargs.update({"crs": dst_crs, "transform": transform, "width": width, "height": height})
        out_tif = os.path.join(out_dir, f"_dem_{target_epsg}.tif")
        with rasterio.open(out_tif, "w", **kwargs) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )
        return out_tif


def _priority_flood_d8(dem: np.ndarray, res_x: float, res_y: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows, cols = dem.shape
    filled = dem.astype(float).copy()
    nan_mask = ~np.isfinite(filled)
    if nan_mask.any():
        filled[nan_mask] = float(np.nanmax(filled)) + 100.0 if np.isfinite(filled).any() else 100.0

    visited = np.zeros((rows, cols), dtype=bool)
    pq: List[Tuple[float, int, int]] = []
    for r in range(rows):
        for c in (0, cols - 1):
            if not visited[r, c]:
                visited[r, c] = True
                heapq.heappush(pq, (filled[r, c], r, c))
    for c in range(cols):
        for r in (0, rows - 1):
            if not visited[r, c]:
                visited[r, c] = True
                heapq.heappush(pq, (filled[r, c], r, c))

    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    eps = 1e-4
    while pq:
        elev, r, c = heapq.heappop(pq)
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc]:
                visited[nr, nc] = True
                if filled[nr, nc] <= elev:
                    filled[nr, nc] = elev + eps
                heapq.heappush(pq, (filled[nr, nc], nr, nc))

    dists = [np.hypot(dr * res_x, dc * res_y) for dr, dc in nbrs]
    d8_next = np.full(rows * cols, -1, dtype=int)
    for r in range(1, rows - 1):
        for c in range(1, cols - 1):
            e0 = filled[r, c]
            best_s = 0.0
            best_idx = -1
            for (dr, dc), d in zip(nbrs, dists):
                nr, nc = r + dr, c + dc
                s = (e0 - filled[nr, nc]) / d
                if s > best_s:
                    best_s = s
                    best_idx = nr * cols + nc
            d8_next[r * cols + c] = best_idx

    order = np.argsort(-filled.ravel(), kind="mergesort")
    acc = np.ones(rows * cols, dtype=float)
    for idx in order:
        nxt = d8_next[idx]
        if nxt >= 0:
            acc[nxt] += acc[idx]
    return filled, d8_next, acc.reshape(rows, cols)


def _topological_order(downstream: np.ndarray) -> List[int]:
    n = len(downstream)
    indeg = np.zeros(n, dtype=int)
    for j in downstream:
        if 0 <= j < n:
            indeg[j] += 1
    q = [i for i in range(n) if indeg[i] == 0]
    order: List[int] = []
    k = 0
    while k < len(q):
        u = q[k]
        k += 1
        order.append(u)
        j = int(downstream[u])
        if 0 <= j < n:
            indeg[j] -= 1
            if indeg[j] == 0:
                q.append(j)
    if len(order) < n:
        seen = set(order)
        order.extend([i for i in range(n) if i not in seen])
    return order


def _add_scale_north(ax: plt.Axes, bounds: Tuple[float, float, float, float]) -> None:
    minx, miny, maxx, maxy = bounds
    w, h = max(maxx - minx, 1.0), max(maxy - miny, 1.0)
    step = min((50.0, 100.0, 200.0, 250.0, 500.0, 1000.0), key=lambda c: abs(c - w * 0.2))
    x0, y0 = maxx - w * 0.06 - step, miny + h * 0.05
    ax.plot([x0, x0 + step], [y0, y0], color="black", linewidth=2.2, zorder=20)
    ax.text(x0 + step / 2.0, y0 + h * 0.015, f"{int(step)} m", ha="center", va="bottom", fontsize=7.5, fontweight="bold", zorder=20)
    nx, ny = maxx - w * 0.06, maxy - h * 0.11
    ax.add_patch(FancyArrowPatch((nx, ny), (nx, ny + h * 0.055), arrowstyle="-|>", mutation_scale=11, linewidth=1.6, color="black", zorder=20))
    ax.text(nx, ny + h * 0.062, "K", ha="center", va="bottom", fontsize=8.5, fontweight="bold", zorder=20)


def run_analiz(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    cfg = load_config(args.config if os.path.isabs(args.config) else os.path.join(base_dir, args.config))
    genel = cfg.get("genel", {})
    hid = cfg.get("hidroloji", {})
    egri_cfg = cfg.get("esik_egrisi", {})
    gor_cfg = cfg.get("gorsel", {})

    cikti = os.path.abspath(args.cikti_dizini)
    os.makedirs(cikti, exist_ok=True)
    varsayim_yol = os.path.join(cikti, genel.get("varsayimlar_dosyasi", "varsayimlar.txt"))
    if os.path.exists(varsayim_yol):
        os.remove(varsayim_yol)

    # --cevrimdisi veya --il / --ilce / --mahalle veya yerel dosya girdileri
    if args.cevrimdisi:
        demo_root = os.path.join(base_dir, "demo_verisi")
        if not os.path.isdir(demo_root):
            raise FileNotFoundError(f"HATA: Çevrimdışı demo klasörü bulunamadı: {demo_root}")
        hedef = f"{args.ilce or ''}_{args.mahalle or ''}".lower().replace("ı", "i").replace("ğ", "g").replace("ü", "u").replace("ş", "s").replace("ö", "o").replace("ç", "c")
        secili_dir = None
        for dname in sorted(os.listdir(demo_root)):
            cand = os.path.join(demo_root, dname)
            if os.path.isdir(cand) and (dname.lower() in hedef or (args.mahalle and args.mahalle.lower()[:4] in dname.lower())):
                secili_dir = cand
                break
        if secili_dir is None:
            mevcut = ", ".join(sorted(os.listdir(demo_root)))
            raise FileNotFoundError(f"HATA: '{args.ilce or ''} / {args.mahalle or ''}' için çevrimdışı demo bulunamadı. Mevcut demolar: {mevcut}")
        alan_siniri = os.path.join(secili_dir, "alan_siniri.gpkg")
        dem_yol = os.path.join(secili_dir, "dem_copernicus.tif")
        osm_yol = os.path.join(secili_dir, "osm.gpkg")
        mahalle_col = args.mahalle_sutunu or "mahalle"
    elif args.mahalle and args.il:
        alan_siniri, dem_yol, osm_yol = _download_area_inputs(args.il, args.ilce, args.mahalle, cikti)
        mahalle_col = args.mahalle_sutunu or "mahalle"
    else:
        if not (args.alan_siniri and args.dem and args.osm_gpkg):
            raise ValueError("HATA: Ya (--il ve --mahalle), ya --cevrimdisi, ya da (--alan-siniri, --dem, --osm-gpkg) verilmelidir.")
        alan_siniri, dem_yol, osm_yol = args.alan_siniri, args.dem, args.osm_gpkg
        mahalle_col = args.mahalle_sutunu

    if not os.path.exists(alan_siniri):
        raise FileNotFoundError(f"HATA: Alan sınırı dosyası bulunamadı: {alan_siniri}")
    if not os.path.exists(dem_yol):
        raise FileNotFoundError(f"HATA: DEM dosyası bulunamadı: {dem_yol}")
    if not os.path.exists(osm_yol):
        raise FileNotFoundError(f"HATA: OSM GeoPackage dosyası bulunamadı: {osm_yol}")

    h3_res = int(args.h3_cozunurluk if args.h3_cozunurluk is not None else genel.get("h3_cozunurluk", 10))
    sinir_gdf = gpd.read_file(alan_siniri, layer=args.alan_katman) if args.alan_katman else gpd.read_file(alan_siniri)
    if len(sinir_gdf) == 0 or sinir_gdf.geometry.is_empty.all():
        raise ValueError("HATA: Çalışma alanı sınırı boş veya geçerli geometri içermiyor.")
    crs_cfg = args.crs_epsg or genel.get("crs_epsg", "auto")
    target_epsg = _auto_utm_epsg(sinir_gdf) if str(crs_cfg).lower() == "auto" else int(crs_cfg)

    cells = _generate_h3_grid(sinir_gdf, h3_res, mahalle_col, target_epsg)
    n = len(cells)

    # Binalar ve yollar
    binalar = gpd.read_file(osm_yol, layer=args.binalar_katman)
    if binalar.crs != cells.crs:
        binalar = binalar.to_crs(cells.crs)
    yollar = gpd.read_file(osm_yol, layer=args.yollar_katman)
    if yollar.crs != cells.crs:
        yollar = yollar.to_crs(cells.crs)

    yol_genislik = float(args.yol_genislik_m if args.yol_genislik_m is not None else hid.get("yol_genislik_m", 7.0))
    bina_say = np.zeros(n, dtype=int)
    bina_oran = np.zeros(n, dtype=float)
    yol_uzunluk = np.zeros(n, dtype=float)
    yol_oran = np.zeros(n, dtype=float)

    b_sindex = binalar.sindex
    y_sindex = yollar.sindex
    for i, geom in enumerate(cells.geometry):
        a_m2 = max(float(cells["alan_m2"].iloc[i]), 1.0)
        cb = list(b_sindex.intersection(geom.bounds))
        if cb:
            sub_b = binalar.iloc[cb]
            inter_b = sub_b.geometry.intersection(geom)
            bina_oran[i] = min(1.0, float(inter_b.area.sum()) / a_m2)
            bina_say[i] = int(sub_b.geometry.centroid.within(geom).sum())
        cy = list(y_sindex.intersection(geom.bounds))
        if cy:
            inter_len = float(yollar.iloc[cy].geometry.intersection(geom).length.sum())
            yol_uzunluk[i] = inter_len
            yol_oran[i] = min(1.0, (inter_len * yol_genislik) / a_m2)

    gecirimsiz = np.clip(bina_oran + yol_oran, 0.0, 1.0)

    # Açık alanlar (park, okul, otopark, boş/yeşil alanlar)
    acik_list = []
    if args.acik_alan_katmanlari:
        for lyr in [x.strip() for x in args.acik_alan_katmanlari.split(",") if x.strip()]:
            try:
                ag = gpd.read_file(osm_yol, layer=lyr)
                if len(ag) == 0:
                    continue
                if ag.crs != cells.crs:
                    ag = ag.to_crs(cells.crs)
                ag["kaynak_katman"] = lyr
                acik_list.append(ag)
            except Exception:
                continue
    acik_gdf = gpd.GeoDataFrame(pd.concat(acik_list, ignore_index=True), crs=cells.crs) if acik_list else gpd.GeoDataFrame(columns=["ad", "kaynak_katman", "geometry"], crs=cells.crs)

    yesil_oran = np.zeros(n, dtype=float)
    if len(acik_gdf) > 0:
        a_sindex = acik_gdf.sindex
        for i, geom in enumerate(cells.geometry):
            ca = list(a_sindex.intersection(geom.bounds))
            if ca:
                yesil_oran[i] = min(1.0, float(acik_gdf.iloc[ca].geometry.intersection(geom).area.sum()) / max(float(cells["alan_m2"].iloc[i]), 1.0))

    # Çift sayımsız CN
    toprak = str(args.toprak_grubu or hid.get("hidrolojik_toprak_grubu", "C")).upper()
    fark = float(hid.get("toprak_grubu_fark", {}).get(toprak, 0))
    cn_tab = hid.get("cn_tablosu", {})
    cn_cati = float(cn_tab.get("cati_asfalt", 98))
    cn_avlu = float(np.clip(float(cn_tab.get("konut_avlusu", 86)) + fark, 30.0, 98.0))
    cn_park = float(np.clip(float(cn_tab.get("park_yesil", 74)) + fark, 30.0, 98.0))

    yesil_pay = np.minimum(yesil_oran, np.maximum(0.0, 1.0 - gecirimsiz))
    avlu_pay = np.maximum(0.0, 1.0 - gecirimsiz - yesil_pay)
    cn = np.clip(gecirimsiz * cn_cati + avlu_pay * cn_avlu + yesil_pay * cn_park, 30.0, 99.0)

    # DEM yeniden projeksiyon + D8 akış + havza + giriş noktaları
    dem_metric = _reproject_dem_if_needed(dem_yol, target_epsg, cikti)
    with rasterio.open(dem_metric) as src:
        dem_arr = src.read(1).astype(float)
        if src.nodata is not None:
            dem_arr[dem_arr == src.nodata] = np.nan
        transform = src.transform
        res_x, res_y = abs(transform.a), abs(transform.e)
    rows_r, cols_r = dem_arr.shape
    filled, d8_next, acc = _priority_flood_d8(dem_arr, res_x, res_y)

    cell_grid = rasterize([(g, i) for i, g in enumerate(cells.geometry)], out_shape=(rows_r, cols_r), transform=transform, fill=-1, dtype="int32")
    flat_cell = cell_grid.ravel()

    elev_mean = np.zeros(n, dtype=float)
    acc_mean = np.zeros(n, dtype=float)
    rep_pixel = np.full(n, -1, dtype=int)
    for i in range(n):
        m = cell_grid == i
        if m.any():
            ys, xs = np.where(m)
            elev_mean[i] = float(np.mean(filled[ys, xs]))
            acc_mean[i] = float(np.mean(acc[ys, xs]))
            rep_pixel[i] = int(ys[int(np.argmax(acc[ys, xs]))] * cols_r + xs[int(np.argmax(acc[ys, xs]))])
        else:
            pt = cells.geometry.iloc[i].centroid
            r, c = rasterio.transform.rowcol(transform, pt.x, pt.y)
            r, c = int(np.clip(r, 0, rows_r - 1)), int(np.clip(c, 0, cols_r - 1))
            elev_mean[i] = float(filled[r, c])
            acc_mean[i] = float(acc[r, c])
            rep_pixel[i] = r * cols_r + c

    downstream = np.full(n, -1, dtype=int)
    path_recs = []
    for i in range(n):
        cur = int(rep_pixel[i])
        coords = []
        seen_px = set()
        target_cell = -1
        while cur >= 0 and cur not in seen_px:
            seen_px.add(cur)
            r, c = divmod(cur, cols_r)
            coords.append(rasterio.transform.xy(transform, r, c))
            cid = int(flat_cell[cur])
            if cid >= 0 and cid != i:
                target_cell = cid
                break
            cur = int(d8_next[cur])
        downstream[i] = target_cell
        if len(coords) >= 2:
            path_recs.append({"h3_id": cells["h3_id"].iloc[i], "hedef_hucre": target_cell, "geometry": LineString(coords)})
    paths_gdf = gpd.GeoDataFrame(path_recs, crs=cells.crs) if path_recs else gpd.GeoDataFrame(columns=["h3_id", "hedef_hucre", "geometry"], crs=cells.crs)

    # Ters D8 memba havzası ve giriş noktaları
    rev_adj: List[List[int]] = [[] for _ in range(rows_r * cols_r)]
    for u in range(rows_r * cols_r):
        v = int(d8_next[u])
        if v >= 0:
            rev_adj[v].append(u)
    ic_px = np.where(flat_cell >= 0)[0]
    basin_mask = np.zeros(rows_r * cols_r, dtype=bool)
    stk = list(ic_px)
    for px in stk:
        basin_mask[px] = True
    while stk:
        u = stk.pop()
        for p_up in rev_adj[u]:
            if not basin_mask[p_up]:
                basin_mask[p_up] = True
                stk.append(p_up)
    basin_2d = basin_mask.reshape(rows_r, cols_r)
    px_ha = (res_x * res_y) / 10000.0
    havza_toplam_ha = float(basin_2d.sum() * px_ha)
    havza_ic_ha = float((basin_2d & (cell_grid >= 0)).sum() * px_ha)
    havza_dis_ha = float((basin_2d & (cell_grid < 0)).sum() * px_ha)

    basin_polys = [shape(g) for g, v in shapes(basin_2d.astype(np.uint8), mask=basin_2d, transform=transform) if v == 1]
    basin_geom = unary_union(basin_polys) if basin_polys else cells.geometry.union_all()
    basin_gdf = gpd.GeoDataFrame([{"ad": "Memba_Havzasi", "toplam_ha": round(havza_toplam_ha, 2), "alan_ici_ha": round(havza_ic_ha, 2), "alan_disi_ha": round(havza_dis_ha, 2), "geometry": basin_geom}], crs=cells.crs)

    giris_recs = []
    seen_g = set()
    for r in range(rows_r):
        for c in range(cols_r):
            if cell_grid[r, c] >= 0:
                continue
            v = int(d8_next[r * cols_r + c])
            if v >= 0 and flat_cell[v] >= 0 and acc[r, c] >= 10.0:
                vr, vc = divmod(v, cols_r)
                if (vr, vc) in seen_g:
                    continue
                seen_g.add((vr, vc))
                gx, gy = rasterio.transform.xy(transform, vr, vc)
                giris_recs.append({
                    "dugum_id": f"HG_{len(giris_recs):03d}",
                    "tur": "havza_girisi",
                    "akis_birikimi": float(acc[r, c]),
                    "hedef_h3_id": str(cells["h3_id"].iloc[int(flat_cell[v])]),
                    "geometry": Point(gx, gy),
                })
    giris_gdf = gpd.GeoDataFrame(giris_recs, crs=cells.crs) if giris_recs else gpd.GeoDataFrame(columns=["dugum_id", "tur", "akis_birikimi", "hedef_h3_id", "geometry"], crs=cells.crs)

    # SCS-CN Ana Senaryo
    p_mm = float(args.yagis_mm if args.yagis_mm is not None else hid.get("yagis_mm", 80.0))
    ia_k = float(hid.get("ia_katsayisi", 0.2))
    s_mm = 25400.0 / cn - 254.0
    ia_mm = ia_k * s_mm
    q_mm = np.where(p_mm > ia_mm, ((p_mm - ia_mm) ** 2) / (p_mm - ia_mm + s_mm), 0.0)
    yerel_m3 = (q_mm / 1000.0) * cells["alan_m2"].values

    order = _topological_order(downstream)
    gelen_m3 = np.zeros(n, dtype=float)
    toplam_m3 = yerel_m3.copy()
    for i in order:
        toplam_m3[i] = yerel_m3[i] + gelen_m3[i]
        j = int(downstream[i])
        if 0 <= j < n:
            gelen_m3[j] += toplam_m3[i]

    # Göreli Tehlike, Maruziyet ve Risk Puanı (Yalnızca gösterge, çözüm/seçim yok)
    def pct_rank(arr: np.ndarray) -> np.ndarray:
        return pd.Series(arr).rank(pct=True, method="average").values

    tehlike = (pct_rank(toplam_m3) + pct_rank(np.log1p(acc_mean)) + pct_rank(-elev_mean)) / 3.0
    maruziyet = (pct_rank(bina_say) + pct_rank(bina_oran) + pct_rank(yol_uzunluk)) / 3.0
    risk = 0.5 * tehlike + 0.5 * maruziyet

    cells["bina_sayisi"] = bina_say
    cells["bina_oran"] = np.round(bina_oran, 4)
    cells["yol_uzunluk_m"] = np.round(yol_uzunluk, 1)
    cells["gecirimsiz_oran"] = np.round(gecirimsiz, 4)
    cells["cn_agirlikli"] = np.round(cn, 2)
    cells["ort_yukseklik_m"] = np.round(elev_mean, 2)
    cells["ort_akis_birikimi"] = np.round(acc_mean, 1)
    cells["yerel_hacim_m3"] = np.round(yerel_m3, 1)
    cells["gelen_hacim_m3"] = np.round(gelen_m3, 1)
    cells["toplam_hacim_m3"] = np.round(toplam_m3, 1)
    cells["cikis_noktasi"] = (downstream == -1).astype(int)
    cells["tehlike_puan"] = np.round(tehlike, 4)
    cells["maruziyet_puan"] = np.round(maruziyet, 4)
    cells["risk_puan"] = np.round(risk, 4)
    cells["risk_sira"] = pd.Series(risk).rank(ascending=False, method="min").astype(int).values

    # (a) yidep_risk_tablosu.csv (istenen tam sütunlar + detay dosyası)
    risk_sinif = np.where(risk >= 0.67, "Yüksek", np.where(risk >= 0.33, "Orta", "Düşük"))
    yidep_df = pd.DataFrame({
        "hücre_id": cells["h3_id"],
        "mahalle": cells["mahalle"],
        "tehlike": cells["tehlike_puan"],
        "maruziyet": cells["maruziyet_puan"],
        "kırılganlık": "",
        "risk_sinifi": risk_sinif,
        "gosterge_adi": "toplam_hacim_m3",
        "gosterge_degeri": cells["toplam_hacim_m3"],
        "veri_kaynagi": "OpenStreetMap (ODbL), Copernicus GLO-30 DEM",
    })
    yidep_df.to_csv(os.path.join(cikti, "yidep_risk_tablosu.csv"), index=False, encoding="utf-8")
    cells.drop(columns=["geometry"]).sort_values("risk_sira").to_csv(os.path.join(cikti, "hucre_detay.csv"), index=False, encoding="utf-8")

    # (b) izsu_havza_giris.gpkg
    izsu_gpkg = os.path.join(cikti, "izsu_havza_giris.gpkg")
    basin_gdf.to_file(izsu_gpkg, layer="memba_havzasi", driver="GPKG")
    giris_gdf.to_file(izsu_gpkg, layer="havza_giris_noktalari", driver="GPKG")
    if len(paths_gdf) > 0:
        paths_gdf.to_file(izsu_gpkg, layer="akis_yollari", driver="GPKG")

    # (c) akom_esik_egrisi.csv & akom_esik_egrisi.png (eşik seçmez)
    p_min, p_maks, adim = float(egri_cfg.get("p_min", 5.0)), float(egri_cfg.get("p_maks", 100.0)), float(egri_cfg.get("adim", 5.0))
    dis_85 = float(np.clip(85.0 + fark, 30.0, 98.0))
    dis_90 = float(np.clip(90.0 + fark, 30.0, 98.0))
    egri_rows = []
    for pv in np.arange(p_min, p_maks + 1e-6, adim):
        qv = np.where(pv > ia_mm, ((pv - ia_mm) ** 2) / (pv - ia_mm + s_mm), 0.0)
        ym = (qv / 1000.0) * cells["alan_m2"].values
        gm = np.zeros(n, dtype=float)
        tm = ym.copy()
        for i in order:
            tm[i] = ym[i] + gm[i]
            j = int(downstream[i])
            if 0 <= j < n:
                gm[j] += tm[i]
        yh = (pv / 1000.0) * float(cells["alan_m2"].sum())
        ai = float(ym.sum())
        cik = float(tm[downstream == -1].sum())
        q85 = float(((pv - ia_k * (25400.0 / dis_85 - 254.0)) ** 2) / (pv - ia_k * (25400.0 / dis_85 - 254.0) + (25400.0 / dis_85 - 254.0))) if pv > ia_k * (25400.0 / dis_85 - 254.0) else 0.0
        q90 = float(((pv - ia_k * (25400.0 / dis_90 - 254.0)) ** 2) / (pv - ia_k * (25400.0 / dis_90 - 254.0) + (25400.0 / dis_90 - 254.0))) if pv > ia_k * (25400.0 / dis_90 - 254.0) else 0.0
        egri_rows.append({
            "yagis_mm": round(float(pv), 1),
            "yagis_hacmi_m3": round(yh, 1),
            "alan_ici_toplam_akis_m3": round(ai, 1),
            "cikis_alan_ici_m3": round(cik, 1),
            "havza_dahil_cn85_m3": round(cik + (q85 / 1000.0) * havza_dis_ha * 10000.0, 1),
            "havza_dahil_cn90_m3": round(cik + (q90 / 1000.0) * havza_dis_ha * 10000.0, 1),
            "akis_katsayisi": round(ai / yh if yh > 0 else 0.0, 4),
        })
    edf = pd.DataFrame(egri_rows)
    edf.to_csv(os.path.join(cikti, "akom_esik_egrisi.csv"), index=False, encoding="utf-8")

    dpi = int(gor_cfg.get("dpi", 200))
    kaynak_notu = str(gor_cfg.get("kaynak_notu", "OSM (ODbL), Copernicus GLO-30 DEM"))
    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=dpi)
    ax.plot(edf["yagis_mm"], edf["alan_ici_toplam_akis_m3"], color="#0284c7", linewidth=2.2, label="Alan içi toplam akış (m³)")
    ax.plot(edf["yagis_mm"], edf["havza_dahil_cn85_m3"], color="#f59e0b", linewidth=1.8, label="Havza dahil (Dış CN=85)")
    ax.plot(edf["yagis_mm"], edf["havza_dahil_cn90_m3"], color="#dc2626", linewidth=2.0, label="Havza dahil (Dış CN=90)")
    ax.fill_between(edf["yagis_mm"], edf["havza_dahil_cn85_m3"], edf["havza_dahil_cn90_m3"], color="#fca5a5", alpha=0.25)
    ax.set_title(f"Yağış–Akış İlişkisi Eğrisi (SCS-CN, Grup {toprak}, P = {p_min:.0f}–{p_maks:.0f} mm)", fontsize=12, fontweight="bold")
    ax.set_xlabel("24 Saatlik Toplam Yağış P (mm)")
    ax.set_ylabel("Akış Hacmi (m³)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.text(0.01, 0.01, f"{kaynak_notu} | Not: 24 saatlik toplam yağışa dayanır; saatlik şiddet verisi yoktur.", fontsize=7.5, color="#444444")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(os.path.join(cikti, "akom_esik_egrisi.png"), dpi=dpi)
    plt.close(fig)

    # (d) ilce_acik_alanlar.gpkg (seçim yok, yalnızca listeleme)
    acik_out = os.path.join(cikti, "ilce_acik_alanlar.gpkg")
    if len(acik_gdf) > 0:
        acik_sub = acik_gdf[acik_gdf.geometry.intersects(basin_geom.buffer(50.0))].copy().reset_index(drop=True)
        acik_sub["alan_m2"] = np.round(acik_sub.geometry.area, 1)
        acik_sub["havza_icinde"] = acik_sub.geometry.intersects(basin_geom).astype(int)
        c_sindex = cells.sindex
        akis_vals = []
        for g in acik_sub.geometry:
            cand = list(c_sindex.intersection(g.bounds))
            akis_vals.append(round(float(cells.iloc[cand]["toplam_hacim_m3"].max()), 1) if cand else 0.0)
        acik_sub["hucre_maks_akis_m3"] = akis_vals
        acik_sub.to_file(acik_out, layer="acik_alanlar", driver="GPKG")
    else:
        gpd.GeoDataFrame(columns=["ad", "kaynak_katman", "alan_m2", "havza_icinde", "hucre_maks_akis_m3", "geometry"], crs=cells.crs).to_file(acik_out, layer="acik_alanlar", driver="GPKG")

    # (e) muhtar_sel_karti.pdf (A4, sade Türkçe, koordinat eksensiz, OSM yol/bina altlıklı, 3 risk sınıfı, akış okları)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    cells["risk_sinifi_kart"] = np.where(cells["risk_puan"] >= 0.67, "Yüksek", np.where(cells["risk_puan"] >= 0.33, "Orta", "Düşük"))
    sinif_renk = {"Düşük": "#bae6fd", "Orta": "#fbbf24", "Yüksek": "#dc2626"}

    pdf_path = os.path.join(cikti, "muhtar_sel_karti.pdf")
    with PdfPages(pdf_path) as pdf:
        for mah, grp in cells.groupby("mahalle"):
            fig_m = plt.figure(figsize=(8.27, 11.69), dpi=160)
            ax_map = fig_m.add_axes([0.05, 0.37, 0.90, 0.55])
            grp_union = grp.geometry.union_all()
            minx, miny, maxx, maxy = grp.total_bounds
            pad = max(maxx - minx, maxy - miny) * 0.08

            # OSM binalar ve yollar (çevrimdışı altlık)
            b_sub = binalar[binalar.geometry.intersects(grp_union.buffer(pad))]
            if len(b_sub) > 0:
                b_sub.plot(ax=ax_map, facecolor="#e2e8f0", edgecolor="#cbd5e1", linewidth=0.3, zorder=1)
            y_sub = yollar[yollar.geometry.intersects(grp_union.buffer(pad))]
            if len(y_sub) > 0:
                y_sub.plot(ax=ax_map, color="#94a3b8", linewidth=0.7, alpha=0.8, zorder=2)

            # 3 risk sınıfı
            for sinif, renk in sinif_renk.items():
                sub_s = grp[grp["risk_sinifi_kart"] == sinif]
                if len(sub_s) > 0:
                    sub_s.plot(ax=ax_map, facecolor=renk, edgecolor="#475569", linewidth=0.6, alpha=0.58, zorder=3)

            # Akış yönü okları
            if len(paths_gdf) > 0:
                p_sub = paths_gdf[paths_gdf.geometry.intersects(grp_union.buffer(30.0))]
                for _, prow in p_sub.iterrows():
                    coords = list(prow.geometry.coords)
                    if len(coords) >= 2:
                        ax_map.annotate(
                            "", xy=coords[-1], xytext=coords[0],
                            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.2, alpha=0.85),
                            zorder=6,
                        )

            # Havza giriş noktaları (mavi noktalar)
            has_giris = False
            if len(giris_gdf) > 0:
                g_sub = giris_gdf[giris_gdf.geometry.intersects(grp_union.buffer(40.0))]
                if len(g_sub) > 0:
                    g_sub.plot(ax=ax_map, color="#0284c7", markersize=60, edgecolor="white", linewidth=1.0, zorder=10)
                    has_giris = True

            ax_map.set_xlim(minx - pad, maxx + pad)
            ax_map.set_ylim(miny - pad, maxy + pad)
            ax_map.set_axis_off()
            _add_scale_north(ax_map, (minx - pad, miny - pad, maxx + pad, maxy + pad))

            handles = [
                Patch(facecolor=sinif_renk["Yüksek"], edgecolor="#475569", alpha=0.7, label="Yüksek Risk"),
                Patch(facecolor=sinif_renk["Orta"], edgecolor="#475569", alpha=0.7, label="Orta Risk"),
                Patch(facecolor=sinif_renk["Düşük"], edgecolor="#475569", alpha=0.7, label="Düşük Risk"),
                Line2D([0], [0], color="#1d4ed8", lw=1.5, label="Yüzey Akış Yönü"),
            ]
            if has_giris:
                handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#0284c7", markersize=8, label="Dış Havzadan Su Giriş Noktası"))
            ax_map.legend(handles=handles, loc="upper left", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)
            ax_map.set_title(f"{mah} Mahallesi – Yağış ve Yüzey Akışı Bilgi Kartı", fontsize=13, fontweight="bold", pad=8)

            # En riskli hücrelerden geçen sokak/cadde adları
            yuksek_grup = grp.nsmallest(5, "risk_sira").geometry.union_all()
            sokaklar = []
            if len(y_sub) > 0 and "ad" in y_sub.columns:
                adlar = y_sub[y_sub.geometry.intersects(yuksek_grup)]["ad"].dropna().astype(str).str.strip()
                sokaklar = sorted({s for s in adlar if s})[:6]
            sokak_metin = ", ".join(sokaklar) if sokaklar else "OSM'de isimlendirilmemiş sokaklar"

            # Alt kutular: Özet + "Bu kart ne işe yarar?" (A4 genişliğine uygun satır kırma)
            import textwrap
            ax_txt = fig_m.add_axes([0.05, 0.16, 0.90, 0.19])
            ax_txt.axis("off")
            satir1 = textwrap.fill(f"Öncelikli Sokak ve Caddeler (en yüksek akış/maruziyet): {sokak_metin}", width=86)
            satir4 = textwrap.fill("Not: Bu kart yalnızca mevcut su akışı ve yapılaşma durumunu gösterir; müdahale/çözüm içermez.", width=86)
            from kullanici_paketi import tr_fmt
            ozet_txt = (
                f"{satir1}\n"
                f"İncelenen Alan: {tr_fmt(grp['alan_ha'].sum(), 1)} ha | Bina Sayısı: {tr_fmt(grp['bina_sayisi'].sum(), 0)} | "
                f"Sert Zemin Oranı: %{tr_fmt(grp['gecirimsiz_oran'].mean()*100, 0)}\n"
                f"Şiddetli Yağış Örneği ({tr_fmt(p_mm, 0)} mm, 24 saat): Mahalle içi yüzey akışı {tr_fmt(grp['yerel_hacim_m3'].sum(), 0)} m³\n"
                f"{satir4}"
            )
            ax_txt.text(0.0, 0.95, ozet_txt, va="top", ha="left", fontsize=9.0, linespacing=1.45,
                        bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e1"))

            ax_ne = fig_m.add_axes([0.05, 0.05, 0.90, 0.10])
            ax_ne.axis("off")
            ne_raw = (
                "Bu kart ne işe yarar? Sağanak yağışlarda suyun hangi sokaklarda toplandığını ve mahalle dışından "
                "hangi noktalardan su girişi olduğunu sade biçimde gösterir. Muhtarlık ve belediye ekiplerinin "
                "yağış öncesi mazgal temizliği ve saha kontrolü yapacağı öncelikli sokakları belirlemesine yardımcı olur."
            )
            ne_txt = textwrap.fill(ne_raw, width=90)
            ax_ne.text(0.0, 0.95, ne_txt, va="top", ha="left", fontsize=8.6, linespacing=1.4,
                       bbox=dict(boxstyle="round,pad=0.5", facecolor="#eff6ff", edgecolor="#93c5fd"))

            fig_m.text(0.05, 0.02, kaynak_notu, fontsize=7.5, color="#475569")
            fig_m.savefig(os.path.join(cikti, "muhtar_sel_karti_onizleme.png"), dpi=160)
            pdf.savefig(fig_m)
            plt.close(fig_m)

    # (a..f) Muhtar + Vatandaş + Erişilebilir + Okul + Esnaf + Çevrimdışı Web Harita
    from kullanici_paketi import generate_user_package
    generate_user_package(cikti, cells, binalar, yollar, acik_gdf, paths_gdf, giris_gdf, basin_gdf, p_mm, kaynak_notu)

    # Varsayımlar kaydı
    dt = time.perf_counter() - t0
    satirlar = [
        f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Süre: {dt:.2f} s",
        f"H3 çözünürlük = {h3_res}, hücre sayısı = {n}, metrik CRS = EPSG:{target_epsg}.",
        f"SCS-CN (USDA TR-55, Tablo 2-2a, çift sayımsız): P = {p_mm:.1f} mm, Grup = {toprak}, CN min/medyan/maks = {cn.min():.2f} / {np.median(cn):.2f} / {cn.max():.2f}.",
        f"Ia (akış başlangıç eşiği) min/medyan/maks = {ia_mm.min():.2f} / {np.median(ia_mm):.2f} / {ia_mm.max():.2f} mm.",
        f"Memba havzası: toplam = {havza_toplam_ha:.2f} ha (alan içi = {havza_ic_ha:.2f} ha, alan dışı = {havza_dis_ha:.2f} ha), dış giriş noktası = {len(giris_gdf)}.",
        "24 saatlik toplam yağışa dayanır; saatlik şiddet verisi yoktur.",
        "DEM havzası yüzey akışını temsil eder; kapalı dere ve yağmur suyu şebekesi modele dahil değildir.",
    ]
    with open(varsayim_yol, "w", encoding="utf-8") as f:
        f.write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Tetikli Mekân – Genelleştirilmiş Yüzey Akışı ve Tehlike Analizi")
    p.add_argument("--config", default="config.yaml", help="Yapılandırma YAML yolu")
    p.add_argument("--il", default=None, help="İl adı (otomatik indirme için, örn. İzmir)")
    p.add_argument("--ilce", default=None, help="İlçe adı (otomatik indirme için, örn. Gaziemir)")
    p.add_argument("--mahalle", default=None, help="Mahalle adı (otomatik indirme için)")
    p.add_argument("--alan-siniri", default=None, help="Çalışma alanı sınırı (.gpkg/.geojson)")
    p.add_argument("--alan-katman", default=None, help="Alan sınırı katman adı")
    p.add_argument("--mahalle-sutunu", default=None, help="Mahalle/bölge sütun adı")
    p.add_argument("--dem", default=None, help="DEM GeoTIFF yolu")
    p.add_argument("--osm-gpkg", default=None, help="OSM GeoPackage yolu")
    p.add_argument("--binalar-katman", default="binalar", help="OSM binalar katman adı")
    p.add_argument("--yollar-katman", default="yollar", help="OSM yollar katman adı")
    p.add_argument("--acik-alan-katmanlari", default="parklar,okullar,otoparklar,bos_alanlar", help="Açık alan katman adları (virgülle)")
    p.add_argument("--h3-cozunurluk", type=int, default=None, help="H3 çözünürlüğü (varsayılan 10)")
    p.add_argument("--crs-epsg", default=None, help="Metrik CRS EPSG (varsayılan auto)")
    p.add_argument("--yagis-mm", type=float, default=None, help="Ana senaryo yağışı P (mm)")
    p.add_argument("--toprak-grubu", default=None, help="Hidrolojik toprak grubu (A/B/C/D)")
    p.add_argument("--yol-genislik-m", type=float, default=None, help="Varsayılan yol genişliği (m)")
    p.add_argument("--cevrimdisi", action="store_true", help="İnternet olmadan demo_verisi/ içinden çalıştır")
    p.add_argument("--cikti-dizini", default="cikti", help="Çıktı klasörü")
    return p


if __name__ == "__main__":
    run_analiz(build_parser().parse_args())
