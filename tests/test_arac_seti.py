# -*- coding: utf-8 -*-
"""Tetikli Mekân Açık Kaynak Araç Seti - Otomatik Testler (pytest)."""

import ast
import os
import sys
from unittest.mock import patch

import geopandas as gpd
import pandas as pd
import pytest
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import tetikli_analiz as ta


def test_cevrimdisi_gaziemir_demo(tmp_path):
    """--cevrimdisi bayrağıyla Gaziemir demo verisi uçtan uca çalışmalı ve 6 çıktıyı üretmeli."""
    out_dir = str(tmp_path / "cikti_gaziemir")
    args = ta.build_parser().parse_args([
        "--cevrimdisi",
        "--ilce", "Gaziemir",
        "--mahalle", "Atıfbey",
        "--cikti-dizini", out_dir,
    ])
    ta.run_analiz(args)

    beklenen = [
        "yidep_risk_tablosu.csv",
        "izsu_havza_giris.gpkg",
        "akom_esik_egrisi.csv",
        "akom_esik_egrisi.png",
        "ilce_acik_alanlar.gpkg",
        "muhtar_sel_karti.pdf",
        "web_harita.html",
        "varsayimlar.txt",
    ]
    for fn in beklenen:
        assert os.path.exists(os.path.join(out_dir, fn)), f"Eksik çıktı: {fn}"

    yidep = pd.read_csv(os.path.join(out_dir, "yidep_risk_tablosu.csv"))
    assert list(yidep.columns) == [
        "hücre_id", "mahalle", "tehlike", "maruziyet", "kırılganlık",
        "risk_sinifi", "gosterge_adi", "gosterge_degeri", "veri_kaynagi",
    ]
    assert len(yidep) == 45


def test_bos_sinir_hatasi(tmp_path):
    """Boş alan sınırı verildiğinde anlaşılır Türkçe hata mesajı vermeli."""
    bos_gpkg = str(tmp_path / "bos.gpkg")
    gpd.GeoDataFrame(columns=["mahalle", "geometry"], crs="EPSG:4326").to_file(bos_gpkg, driver="GPKG")
    dem = os.path.join(ROOT, "demo_verisi", "gaziemir_atifbey", "dem_copernicus.tif")
    osm = os.path.join(ROOT, "demo_verisi", "gaziemir_atifbey", "osm.gpkg")
    args = ta.build_parser().parse_args([
        "--alan-siniri", bos_gpkg,
        "--dem", dem,
        "--osm-gpkg", osm,
        "--cikti-dizini", str(tmp_path / "out"),
    ])
    with pytest.raises(ValueError, match="Çalışma alanı sınırı boş"):
        ta.run_analiz(args)


def test_eksik_dem_hatasi(tmp_path):
    """Eksik DEM dosyası verildiğinde anlaşılır Türkçe hata mesajı vermeli."""
    sinir = os.path.join(ROOT, "demo_verisi", "gaziemir_atifbey", "alan_siniri.gpkg")
    osm = os.path.join(ROOT, "demo_verisi", "gaziemir_atifbey", "osm.gpkg")
    args = ta.build_parser().parse_args([
        "--alan-siniri", sinir,
        "--dem", str(tmp_path / "olmayan_dem.tif"),
        "--osm-gpkg", osm,
        "--cikti-dizini", str(tmp_path / "out"),
    ])
    with pytest.raises(FileNotFoundError, match="DEM dosyası bulunamadı"):
        ta.run_analiz(args)


def test_overpass_zaman_asimi_yedek_gecis():
    """Overpass zaman aşımında yedek sunuculara geçip başarısız olursa Türkçe hata vermeli."""
    with patch("tetikli_analiz.requests.post", side_effect=requests.Timeout("timeout")):
        with pytest.raises(RuntimeError, match="Overpass sunucularına erişilemedi veya zaman aşımına uğradı"):
            ta._overpass_query('[out:json];node(1);out;', timeout=1)


def test_qgis_sarmalayici_sozdizimi():
    """tetikli_mekan_qgis.py geçerli Python sözdizimine ve sınıf tanımına sahip olmalı."""
    qgis_py = os.path.join(ROOT, "tetikli_mekan_qgis.py")
    with open(qgis_py, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
    assert "TetikliMekanAlgoritma" in classes


def test_buca_kalintisi_ve_sabit_yol_yok():
    """Ana betiklerde Buca'ya özel sabit veya C:\\ sabit yolu bulunmamalı."""
    for fn in ("tetikli_analiz.py", "tetikli_mekan_qgis.py"):
        with open(os.path.join(ROOT, fn), "r", encoding="utf-8") as f:
            src = f.read()
        assert "C:\\" not in src and "C:/" not in src
        assert "Yaylacık" not in src and "Vali Rahmi Bey" not in src
