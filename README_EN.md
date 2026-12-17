# Tetikli Mekân – Open-Source Surface Runoff & Flood Hazard Toolkit

An **offline-capable**, **location-agnostic** urban flash-flood hazard and exposure toolkit. It computes surface runoff, DEM-based upstream watersheds, and rainfall–runoff curves without recommending interventions or design thresholds.

## Quick Start (Run on Any Neighborhood in 5 Minutes)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run with a single command:**
   - **Online auto-download (OSM + Copernicus GLO-30 DEM; measured runtime: ~85–140 s):**
     ```bash
     python tetikli_analiz.py --il İzmir --ilce Gaziemir --mahalle Atıfbey --h3-cozunurluk 10 --yagis-mm 80 --cikti-dizini cikti
     ```
   - **Offline demo (`demo_verisi/`, zero internet; measured runtime: ~2–15 s):**
     ```bash
     python tetikli_analiz.py --cevrimdisi --ilce Gaziemir --mahalle Atıfbey --cikti-dizini cikti
     ```
   - **With local files (`--alan-siniri`, `--dem`, `--osm-gpkg`; measured runtime: ~1.5–15 s).**

## Outputs
- `yidep_risk_tablosu.csv`: Cell-level hazard, exposure, vulnerability (if available), risk class, indicator, and data source.
- `izsu_havza_giris.gpkg`: Upstream watershed (`memba_havzasi`), external inflow entry points (`havza_giris_noktalari`), and D8 flow paths.
- `akom_esik_egrisi.png` / `.csv`: Rainfall–runoff curve (`P = 5–100 mm`, 5 mm steps).
- `ilce_acik_alanlar.gpkg`: Listed OSM parks, schools, parking lots, and vacant/green spaces with watershed attributes.
- `muhtar_sel_karti.pdf`: A4 summary card per neighborhood.
- `web_harita.html`: Interactive Folium map with OpenStreetMap attribution (opens cleanly offline without tiles).

## QGIS Processing Toolbox
Load `tetikli_mekan_qgis.py` in QGIS via **Processing Toolbox → Scripts → Add Script to Toolbox**. No extra Python packages are required inside QGIS.

## Licenses
- Software: **MIT License** (`LICENSE`)
- Data: OpenStreetMap (`ODbL 1.0`), Copernicus GLO-30 DEM (free/open Copernicus license). Esri basemaps are excluded.
