# -*- coding: utf-8 -*-
"""Kullanıcı Paketi: Vatandaş, Erişilebilir, Okul, Esnaf Çıktıları ve Çevrimdışı Web Harita."""

from __future__ import annotations

import json
import os
import textwrap
from typing import Dict, List

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from branca.element import Element
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams["font.family"] = "DejaVu Sans"


def tr_fmt(val: float, dec: int = 0) -> str:
    """Türkçe sayı biçimi: binlik ayırıcı nokta, ondalık ayırıcı virgül."""
    s = f"{val:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _norm_street(name: str) -> str:
    """Türkçe karakter ve yazım farklarını birleştirmek için sokak adı normalizasyonu."""
    s = " ".join(name.strip().lower().split())
    for src, dst in (("ö", "o"), ("ü", "u"), ("ı", "i"), ("İ", "i"), ("ş", "s"), ("ç", "c"), ("ğ", "g")):
        s = s.replace(src, dst)
    return s


def _compute_street_risk(cells: gpd.GeoDataFrame, yollar: gpd.GeoDataFrame) -> pd.DataFrame:
    """OSM sokak/cadde adlarına göre risk sınıfı listesi üretir (seçim yapmaz)."""
    if len(yollar) == 0 or "ad" not in yollar.columns:
        return pd.DataFrame(columns=["cadde_adi", "risk_sinifi", "maks_akis_m3", "hucre_sayisi", "merkez_lat", "merkez_lon", "veri_kaynagi"])

    y_named = yollar[yollar["ad"].notna() & (yollar["ad"].astype(str).str.strip() != "")].copy()
    if len(y_named) == 0:
        return pd.DataFrame(columns=["cadde_adi", "risk_sinifi", "maks_akis_m3", "hucre_sayisi", "merkez_lat", "merkez_lon", "veri_kaynagi"])

    # Metrik CRS'te merkez alıp WGS84'e çevir (uyarısız)
    centroids_wgs = gpd.GeoSeries(y_named.geometry.centroid, crs=y_named.crs).to_crs("EPSG:4326")
    y_named["merkez_lon"] = centroids_wgs.x.values
    y_named["merkez_lat"] = centroids_wgs.y.values

    sindex = cells.sindex
    rank_map = {"Yüksek": 3, "Orta": 2, "Düşük": 1}
    inv_map = {3: "Yüksek", 2: "Orta", 1: "Düşük"}

    agg: Dict[str, dict] = {}
    for _, yr in y_named.iterrows():
        cad = str(yr["ad"]).strip()
        key = _norm_street(cad)
        cand = list(sindex.intersection(yr.geometry.bounds))
        hit = [i for i in cand if cells.geometry.iloc[i].intersects(yr.geometry)]
        if not hit:
            continue
        sub = cells.iloc[hit]
        max_r = max(rank_map.get(str(s), 1) for s in sub["risk_sinifi_kart"])
        max_akis = float(sub["toplam_hacim_m3"].max())
        if key not in agg:
            agg[key] = {
                "cadde_adi": cad,
                "r_rank": max_r,
                "maks_akis_m3": max_akis,
                "hucreler": set(sub["h3_id"].tolist()),
                "lats": [float(yr["merkez_lat"])],
                "lons": [float(yr["merkez_lon"])],
            }
        else:
            # Türkçe karakterli (ö/ü/ş/ç/ğ/ı) yazımı tercih et
            if sum(c in "öüşçğıÖÜŞÇĞI" for c in cad) > sum(c in "öüşçğıÖÜŞÇĞI" for c in agg[key]["cadde_adi"]):
                agg[key]["cadde_adi"] = cad
            agg[key]["r_rank"] = max(agg[key]["r_rank"], max_r)
            agg[key]["maks_akis_m3"] = max(agg[key]["maks_akis_m3"], max_akis)
            agg[key]["hucreler"].update(sub["h3_id"].tolist())
            agg[key]["lats"].append(float(yr["merkez_lat"]))
            agg[key]["lons"].append(float(yr["merkez_lon"]))

    rows = []
    for cad, d in agg.items():
        rows.append({
            "cadde_adi": cad,
            "risk_sinifi": inv_map[d["r_rank"]],
            "r_rank": d["r_rank"],
            "maks_akis_m3": round(d["maks_akis_m3"], 1),
            "hucre_sayisi": len(d["hucreler"]),
            "merkez_lat": round(float(np.mean(d["lats"])), 6),
            "merkez_lon": round(float(np.mean(d["lons"])), 6),
            "veri_kaynagi": "OpenStreetMap (ODbL), Copernicus GLO-30 DEM",
        })
    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values(["r_rank", "maks_akis_m3", "cadde_adi"], ascending=[False, False, True]).drop(columns=["r_rank"]).reset_index(drop=True)
    return df


def _draw_osm_base_and_flow(
    ax: plt.Axes,
    grp: gpd.GeoDataFrame,
    binalar: gpd.GeoDataFrame,
    yollar: gpd.GeoDataFrame,
    paths_gdf: gpd.GeoDataFrame,
    giris_gdf: gpd.GeoDataFrame,
    sinif_renk: Dict[str, str],
    hatch_map: Dict[str, str] | None = None,
    label_cells: bool = False,
) -> bool:
    grp_union = grp.geometry.union_all()
    minx, miny, maxx, maxy = grp.total_bounds
    pad = max(maxx - minx, maxy - miny) * 0.08

    b_sub = binalar[binalar.geometry.intersects(grp_union.buffer(pad))]
    if len(b_sub) > 0:
        b_sub.plot(ax=ax, facecolor="#e2e8f0", edgecolor="#cbd5e1", linewidth=0.3, zorder=1)
    y_sub = yollar[yollar.geometry.intersects(grp_union.buffer(pad))]
    if len(y_sub) > 0:
        y_sub.plot(ax=ax, color="#94a3b8", linewidth=0.75, alpha=0.85, zorder=2)

    kod_map = {"Yüksek": "Y", "Orta": "O", "Düşük": "D"}
    for sinif, renk in sinif_renk.items():
        sub_s = grp[grp["risk_sinifi_kart"] == sinif]
        if len(sub_s) > 0:
            kw = {"hatch": hatch_map[sinif]} if hatch_map else {}
            sub_s.plot(ax=ax, facecolor=renk, edgecolor="#1e293b", linewidth=0.8, alpha=0.62, zorder=3, **kw)
            if label_cells:
                for _, r in sub_s.iterrows():
                    pt = r.geometry.centroid
                    ax.text(pt.x, pt.y, kod_map[sinif], ha="center", va="center", fontsize=16, fontweight="bold", color="#000000",
                            bbox=dict(boxstyle="circle,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75), zorder=8)

    if len(paths_gdf) > 0:
        p_sub = paths_gdf[paths_gdf.geometry.intersects(grp_union.buffer(30.0))]
        for _, prow in p_sub.iterrows():
            coords = list(prow.geometry.coords)
            if len(coords) >= 2:
                ax.annotate("", xy=coords[-1], xytext=coords[0],
                            arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.3, alpha=0.85), zorder=6)

    has_giris = False
    if len(giris_gdf) > 0:
        g_sub = giris_gdf[giris_gdf.geometry.intersects(grp_union.buffer(40.0))]
        if len(g_sub) > 0:
            g_sub.plot(ax=ax, color="#0284c7", markersize=60, edgecolor="white", linewidth=1.0, zorder=10)
            has_giris = True

    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_axis_off()
    return has_giris


def generate_user_package(
    cikti: str,
    cells: gpd.GeoDataFrame,
    binalar: gpd.GeoDataFrame,
    yollar: gpd.GeoDataFrame,
    acik_gdf: gpd.GeoDataFrame,
    paths_gdf: gpd.GeoDataFrame,
    giris_gdf: gpd.GeoDataFrame,
    basin_gdf: gpd.GeoDataFrame,
    p_mm: float,
    kaynak_notu: str,
) -> None:
    """Vatandaş, erişilebilir, okul, esnaf çıktıları ve çevrimdışı web haritasını üretir."""
    mah_ad = str(cells["mahalle"].iloc[0]) if len(cells) > 0 else "Mahalle"
    cells = cells.copy()
    cells["risk_sinifi_kart"] = np.where(cells["risk_puan"] >= 0.67, "Yüksek", np.where(cells["risk_puan"] >= 0.33, "Orta", "Düşük"))
    sinif_renk = {"Düşük": "#bae6fd", "Orta": "#fbbf24", "Yüksek": "#dc2626"}
    not_metin = "Not: Yalnızca tehlike analizi, müdahale/çözüm içermez."

    # ------------------------------------------------------------------
    # (a) vatandas_karti.pdf (sade dil, "evim risk altında mı?", QR)
    # ------------------------------------------------------------------
    qr_arr = None
    try:
        import qrcode
        qr = qrcode.QRCode(box_size=4, border=2)
        qr.add_data("web_harita.html")
        qr.make(fit=True)
        qr_arr = np.array(qr.make_image(fill_color="black", back_color="white").convert("RGB"))
    except Exception:
        qr_arr = None

    vat_pdf = os.path.join(cikti, "vatandas_karti.pdf")
    with PdfPages(vat_pdf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=160)
        ax_m = fig.add_axes([0.05, 0.38, 0.90, 0.54])
        has_g = _draw_osm_base_and_flow(ax_m, cells, binalar, yollar, paths_gdf, giris_gdf, sinif_renk)
        handles = [
            Patch(facecolor=sinif_renk["Yüksek"], edgecolor="#1e293b", alpha=0.7, label="Yüksek Risk"),
            Patch(facecolor=sinif_renk["Orta"], edgecolor="#1e293b", alpha=0.7, label="Orta Risk"),
            Patch(facecolor=sinif_renk["Düşük"], edgecolor="#1e293b", alpha=0.7, label="Düşük Risk"),
            Line2D([0], [0], color="#1d4ed8", lw=1.5, label="Su Akış Yönü"),
        ]
        if has_g:
            handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#0284c7", markersize=8, label="Dışarıdan Su Girişi"))
        ax_m.legend(handles=handles, loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
        ax_m.set_title(f"{mah_ad} Mahallesi – Evim Risk Altında mı?", fontsize=14, fontweight="bold", pad=8)

        ax_t = fig.add_axes([0.05, 0.07, 0.66, 0.28])
        ax_t.axis("off")
        vat_txt = "\n".join([
            textwrap.fill("Evim risk altında mı? Haritada evinizin bulunduğu sokağın rengine bakın:", width=62),
            textwrap.fill("• KIRMIZI (Yüksek): Şiddetli yağışta suyun en çok toplandığı sokaklar.", width=62),
            textwrap.fill("• SARI (Orta): Yağış sırasında yüzeyde su akışı görülebilen sokaklar.", width=62),
            textwrap.fill("• MAVİ (Düşük): Görece daha az su biriken alanlar.", width=62),
            "",
            textwrap.fill(f"Hesap örneği ({tr_fmt(p_mm, 0)} mm yağış): Mahallede {tr_fmt(cells['yerel_hacim_m3'].sum(), 0)} m³ yüzey suyu oluşur.", width=62),
            textwrap.fill(not_metin, width=62),
        ])
        ax_t.text(0.0, 0.96, vat_txt, va="top", ha="left", fontsize=9.5, linespacing=1.45,
                  bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e1"))

        ax_q = fig.add_axes([0.74, 0.11, 0.21, 0.21])
        ax_q.axis("off")
        if qr_arr is not None:
            ax_q.imshow(qr_arr)
        ax_q.set_title("Web Haritayı Aç\n(web_harita.html)", fontsize=8.5, fontweight="bold")

        fig.text(0.05, 0.02, kaynak_notu, fontsize=7.5, color="#475569")
        fig.savefig(os.path.join(cikti, "vatandas_karti_onizleme.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

    # ------------------------------------------------------------------
    # (b) erisilebilir_kart.pdf (en az 16 pt, yüksek kontrast, renk körü dostu + desen + etiket)
    # ------------------------------------------------------------------
    cb_renk = {"Yüksek": "#D55E00", "Orta": "#F0E442", "Düşük": "#0072B2"}
    cb_hatch = {"Yüksek": "xxx", "Orta": "///", "Düşük": "..."}
    eri_pdf = os.path.join(cikti, "erisilebilir_kart.pdf")
    with PdfPages(eri_pdf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=160, facecolor="white")
        ax_m = fig.add_axes([0.04, 0.45, 0.92, 0.49])
        _draw_osm_base_and_flow(ax_m, cells, binalar, yollar, paths_gdf, giris_gdf, cb_renk, hatch_map=cb_hatch, label_cells=True)
        handles_cb = [
            Patch(facecolor=cb_renk["Yüksek"], edgecolor="#000000", hatch="xxx", label="Y = YÜKSEK"),
            Patch(facecolor=cb_renk["Orta"], edgecolor="#000000", hatch="///", label="O = ORTA"),
            Patch(facecolor=cb_renk["Düşük"], edgecolor="#000000", hatch="...", label="D = DÜŞÜK"),
        ]
        ax_m.legend(handles=handles_cb, loc="upper left", fontsize=17, frameon=True, facecolor="white", edgecolor="#000000")
        ax_m.set_title(f"{mah_ad} – ERİŞİLEBİLİR RİSK KARTI", fontsize=20, fontweight="bold", color="#000000", pad=10)

        ax_t = fig.add_axes([0.04, 0.03, 0.92, 0.40])
        ax_t.axis("off")
        eri_lines = [
            "Y (xxx): YÜKSEK RİSK — SU TOPLANIR",
            "O (///): ORTA RİSK — AKIŞ GÖRÜLÜR",
            "D (...): DÜŞÜK RİSK — AZ SU BİRİKİR",
            f"ALAN: {tr_fmt(cells['alan_ha'].sum(), 1)} HA | BİNA: {tr_fmt(cells['bina_sayisi'].sum(), 0)}",
            "YALNIZCA TEHLİKE ANALİZİ,",
            "MÜDAHALE / ÇÖZÜM İÇERMEZ.",
        ]
        ax_t.text(0.02, 0.97, "\n".join(eri_lines), va="top", ha="left", fontsize=18, fontweight="bold", color="#000000",
                  linespacing=1.55, bbox=dict(boxstyle="round,pad=0.6", facecolor="#ffffff", edgecolor="#000000", linewidth=2.2))
        fig.savefig(os.path.join(cikti, "erisilebilir_kart_onizleme.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

    # ------------------------------------------------------------------
    # (c) okul_karti.pdf (okulların havza konumu, akış yolları, risk sınıfı)
    # ------------------------------------------------------------------
    okullar = acik_gdf[acik_gdf["kaynak_katman"] == "okullar"].copy() if ("kaynak_katman" in acik_gdf.columns and len(acik_gdf) > 0) else gpd.GeoDataFrame(columns=["ad", "geometry"], crs=cells.crs)
    if len(okullar) > 0:
        okullar = okullar[okullar.geometry.intersects(cells.geometry.union_all().buffer(100.0))].copy().reset_index(drop=True)
    basin_geom = basin_gdf.geometry.iloc[0] if len(basin_gdf) > 0 else cells.geometry.union_all()
    okul_rows = []
    for idx, orow in okullar.iterrows():
        ad = str(orow.get("ad", "") or "").strip() or f"Okul #{idx + 1}"
        pt = orow.geometry.centroid
        hit = cells[cells.geometry.intersects(orow.geometry)]
        if len(hit) == 0:
            hit = cells.iloc[[int(cells.geometry.distance(pt).idxmin())]]
        r_sinif = str(hit.sort_values("risk_puan", ascending=False)["risk_sinifi_kart"].iloc[0])
        havza_durum = "Havza İçinde" if orow.geometry.intersects(basin_geom) else "Havza Dışında"
        okul_rows.append({"no": idx + 1, "okul_adi": ad, "havza": havza_durum, "risk_sinifi": r_sinif, "x": pt.x, "y": pt.y})

    okul_pdf = os.path.join(cikti, "okul_karti.pdf")
    with PdfPages(okul_pdf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=160)
        ax_m = fig.add_axes([0.05, 0.38, 0.90, 0.54])
        _draw_osm_base_and_flow(ax_m, cells, binalar, yollar, paths_gdf, giris_gdf, sinif_renk)
        for r in okul_rows:
            ax_m.scatter(r["x"], r["y"], c="#7c3aed", s=110, marker="s", edgecolor="white", linewidth=1.2, zorder=15)
            ax_m.text(r["x"], r["y"], str(r["no"]), ha="center", va="center", color="white", fontsize=8, fontweight="bold", zorder=16)
        handles_ok = [
            Patch(facecolor=sinif_renk["Yüksek"], edgecolor="#1e293b", alpha=0.7, label="Yüksek Risk"),
            Patch(facecolor=sinif_renk["Orta"], edgecolor="#1e293b", alpha=0.7, label="Orta Risk"),
            Patch(facecolor=sinif_renk["Düşük"], edgecolor="#1e293b", alpha=0.7, label="Düşük Risk"),
            Line2D([0], [0], marker="s", color="w", markerfacecolor="#7c3aed", markersize=9, label="Okul Konumu"),
            Line2D([0], [0], color="#1d4ed8", lw=1.5, label="Yüzey Akış Yönü"),
        ]
        ax_m.legend(handles=handles_ok, loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
        ax_m.set_title(f"{mah_ad} Mahallesi – Okul Sel Tehlike Kartı", fontsize=13.5, fontweight="bold", pad=8)

        ax_t = fig.add_axes([0.05, 0.06, 0.90, 0.29])
        ax_t.axis("off")
        if okul_rows:
            tbl_data = [[r["no"], textwrap.fill(r["okul_adi"], 38), r["havza"], r["risk_sinifi"]] for r in okul_rows[:10]]
            tbl = ax_t.table(
                cellText=tbl_data,
                colLabels=["No", "Okul Adı", "Havza Konumu", "Risk Sınıfı"],
                colWidths=[0.07, 0.49, 0.24, 0.20],
                loc="upper center",
                cellLoc="left",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.3)
            tbl.scale(1, 1.65)
        else:
            ax_t.text(0.0, 0.85, "Bu mahalle sınırında OSM okul poligonu bulunamadı.", fontsize=10)
        okul_not = textwrap.fill(
            "Risk sınıfı açıklaması: Okulun risk sınıfı, içinde veya en yakınında bulunduğu H3 hücresinin kendi yerel "
            "yağış akışı ve yapılaşma yoğunluğuna göre atanır; bu nedenle memba havzası dışında kalsa da yerel risk Yüksek olabilir. "
            + not_metin,
            width=92,
        )
        ax_t.text(0.0, 0.02, okul_not, fontsize=8.3, fontweight="bold", color="#334155")
        fig.text(0.05, 0.02, kaynak_notu, fontsize=7.5, color="#475569")
        fig.savefig(os.path.join(cikti, "okul_karti_onizleme.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

    # ------------------------------------------------------------------
    # (d) esnaf_cadde_listesi.csv & esnaf_cadde_listesi.pdf
    # ------------------------------------------------------------------
    cad_df = _compute_street_risk(cells, yollar)
    cad_df[["cadde_adi", "risk_sinifi", "maks_akis_m3", "hucre_sayisi", "veri_kaynagi"]].to_csv(
        os.path.join(cikti, "esnaf_cadde_listesi.csv"), index=False, encoding="utf-8"
    )
    esnaf_pdf = os.path.join(cikti, "esnaf_cadde_listesi.pdf")
    with PdfPages(esnaf_pdf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=160)
        ax_t = fig.add_axes([0.06, 0.08, 0.88, 0.84])
        ax_t.axis("off")
        ax_t.set_title(f"{mah_ad} Mahallesi – Esnaf İçin Cadde/Sokak Risk Listesi", fontsize=13.5, fontweight="bold", pad=12)
        if len(cad_df) > 0:
            sub_c = cad_df.head(28)
            tbl_c = [[r["cadde_adi"], r["risk_sinifi"], tr_fmt(r["maks_akis_m3"], 1), int(r["hucre_sayisi"])] for _, r in sub_c.iterrows()]
            tbl = ax_t.table(
                cellText=tbl_c,
                colLabels=["Cadde / Sokak Adı", "Risk Sınıfı", "Maks. Akış (m³)", "Hücre"],
                colWidths=[0.46, 0.18, 0.22, 0.14],
                loc="upper center",
                cellLoc="left",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(8.5)
            tbl.scale(1, 1.35)
        else:
            ax_t.text(0.0, 0.8, "OSM'de isimlendirilmiş cadde/sokak bulunamadı.", fontsize=10)
        fig.text(0.06, 0.045, not_metin, fontsize=8.5, fontweight="bold", color="#334155")
        fig.text(0.06, 0.02, kaynak_notu, fontsize=7.5, color="#475569")
        fig.savefig(os.path.join(cikti, "esnaf_cadde_listesi_onizleme.png"), dpi=150)
        pdf.savefig(fig)
        plt.close(fig)

    # ------------------------------------------------------------------
    # (f) web_harita.html (çevrimdışı gömülü OSM vektör altlığı + isteğe bağlı CARTO Positron + yerel sokak arama)
    # ------------------------------------------------------------------
    cells_wgs = cells.to_crs("EPSG:4326")
    c_wgs = cells_wgs.geometry.union_all().centroid
    m = folium.Map(location=[c_wgs.y, c_wgs.x], zoom_start=15, tiles=None, control_scale=True)

    # İsteğe bağlı ikinci altlık (varsayılan DEĞİL -> show=False)
    folium.TileLayer(
        tiles="https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png",
        attr="© OpenStreetMap contributors © CARTO",
        name="CARTO Positron (İsteğe Bağlı Çevrimiçi)",
        show=False,
    ).add_to(m)

    # Gömülü çevrimdışı OSM binalar ve yollar altlığı
    grp_u = cells.geometry.union_all().buffer(120.0)
    b_wgs = binalar[binalar.geometry.intersects(grp_u)].to_crs("EPSG:4326")
    if len(b_wgs) > 0:
        folium.GeoJson(
            b_wgs[["geometry"]],
            name="OSM Binalar (Çevrimdışı Altlık)",
            style_function=lambda x: {"fillColor": "#d1d5db", "color": "#9ca3af", "weight": 0.4, "fillOpacity": 0.85},
        ).add_to(m)

    y_wgs = yollar[yollar.geometry.intersects(grp_u)].to_crs("EPSG:4326")
    if len(y_wgs) > 0:
        cols_y = [c for c in ["ad", "highway", "geometry"] if c in y_wgs.columns]
        folium.GeoJson(
            y_wgs[cols_y],
            name="OSM Yollar (Çevrimdışı Altlık)",
            style_function=lambda x: {"color": "#ffffff", "weight": 2.4, "opacity": 0.95},
            tooltip=folium.GeoJsonTooltip(fields=["ad"], aliases=["Sokak:"]) if "ad" in cols_y else None,
        ).add_to(m)

    # H3 Risk Hücreleri
    folium.GeoJson(
        cells_wgs[["h3_id", "mahalle", "toplam_hacim_m3", "bina_sayisi", "risk_sinifi_kart", "risk_sira", "geometry"]],
        name="H3 Risk Hücreleri",
        style_function=lambda feat: {
            "fillColor": "#dc2626" if feat["properties"]["risk_sinifi_kart"] == "Yüksek" else ("#f59e0b" if feat["properties"]["risk_sinifi_kart"] == "Orta" else "#38bdf8"),
            "color": "#334155",
            "weight": 1.0,
            "fillOpacity": 0.45,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["h3_id", "risk_sinifi_kart", "toplam_hacim_m3", "bina_sayisi"],
            aliases=["Hücre:", "Risk Sınıfı:", "Toplam Akış (m³):", "Bina:"],
        ),
    ).add_to(m)

    folium.GeoJson(basin_gdf.to_crs("EPSG:4326"), name="Memba Havzası",
                   style_function=lambda x: {"fillColor": "none", "color": "#0284c7", "weight": 2.2, "dashArray": "5,5"}).add_to(m)
    if len(giris_gdf) > 0:
        folium.GeoJson(giris_gdf.to_crs("EPSG:4326"), name="Havza Giriş Noktaları",
                       marker=folium.CircleMarker(radius=5, color="#1d4ed8", fill=True, fill_opacity=0.9)).add_to(m)

    folium.LayerControl().add_to(m)

    # Açık gri harita zemini + yerel çevrimdışı sokak/adres arama kutusu
    sokaklar_json = json.dumps(cad_df[["cadde_adi", "risk_sinifi", "merkez_lat", "merkez_lon"]].to_dict(orient="records"), ensure_ascii=False)
    map_var = m.get_name()
    custom_ui = f"""
    <style>
      .leaflet-container {{ background: #e5e7eb !important; }}
      #sokak-arama-kutu {{
        position: fixed; top: 12px; left: 54px; z-index: 9999;
        background: rgba(255,255,255,0.96); padding: 8px 10px;
        border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.22);
        font-family: sans-serif; font-size: 13px;
      }}
      #sokak-arama-kutu input {{ width: 210px; padding: 4px 6px; border: 1px solid #94a3b8; border-radius: 4px; }}
      #sokak-arama-kutu button {{ padding: 4px 8px; margin-left: 4px; cursor: pointer; }}
      #not-kutu {{
        position: fixed; bottom: 10px; left: 10px; z-index: 9999;
        background: rgba(255,255,255,0.92); padding: 4px 8px;
        border-radius: 4px; font-family: sans-serif; font-size: 11px; color: #334155;
      }}
    </style>
    <div id="sokak-arama-kutu">
      <b>Sokak / Cadde Ara:</b><br>
      <input id="sokak-input" list="sokak-listesi" placeholder="Örn: Akçay Caddesi">
      <datalist id="sokak-listesi"></datalist>
      <button onclick="gitSokaga()">Bul</button>
    </div>
    <div id="not-kutu">Yalnızca tehlike analizi, müdahale/çözüm içermez | Veri: © OpenStreetMap contributors (ODbL), Copernicus DEM</div>
    <script>
      var SOKAKLAR = {sokaklar_json};
      var dl = document.getElementById('sokak-listesi');
      SOKAKLAR.forEach(function(s) {{
        var opt = document.createElement('option');
        opt.value = s.cadde_adi;
        dl.appendChild(opt);
      }});
      function gitSokaga() {{
        var q = document.getElementById('sokak-input').value.trim().toLowerCase();
        var hit = SOKAKLAR.find(function(s) {{ return s.cadde_adi.toLowerCase().indexOf(q) !== -1; }});
        if (hit && window['{map_var}']) {{
          window['{map_var}'].setView([hit.merkez_lat, hit.merkez_lon], 17);
          L.popup().setLatLng([hit.merkez_lat, hit.merkez_lon])
            .setContent('<b>' + hit.cadde_adi + '</b><br>Risk Sınıfı: <b>' + hit.risk_sinifi + '</b>')
            .openOn(window['{map_var}']);
        }}
      }}
    </script>
    """
    m.get_root().html.add_child(Element(custom_ui))
    m.save(os.path.join(cikti, "web_harita.html"))
