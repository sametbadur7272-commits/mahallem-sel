# -*- coding: utf-8 -*-
"""QGIS Processing Araç Kutusu Sarmalayıcısı – Tetikli Mekân.

QGIS içinde ek paket kurulumu gerektirmez; parametreleri komut satırı aracına iletir.
"""

from __future__ import annotations

import os
import subprocess
import sys

from qgis.core import (
    QgsProcessingAlgorithm,
    QgsProcessingException,
    QgsProcessingParameterEnum,
    QgsProcessingParameterFile,
    QgsProcessingParameterFolderDestination,
    QgsProcessingParameterNumber,
    QgsProcessingParameterRasterLayer,
    QgsProcessingParameterString,
    QgsProcessingParameterVectorLayer,
)


class TetikliMekanAlgoritma(QgsProcessingAlgorithm):
    ALAN = "ALAN"
    MAHALLE_SUTUN = "MAHALLE_SUTUN"
    DEM = "DEM"
    OSM_GPKG = "OSM_GPKG"
    H3_RES = "H3_RES"
    YAGIS_MM = "YAGIS_MM"
    TOPRAK_GRUBU = "TOPRAK_GRUBU"
    PYTHON_EXE = "PYTHON_EXE"
    CIKTI = "CIKTI"

    def name(self):
        return "tetikli_mekan_analiz"

    def displayName(self):
        return "Tetikli Mekân – Yüzey Akışı ve Tehlike Analizi"

    def group(self):
        return "Tetikli Mekân"

    def groupId(self):
        return "tetikli_mekan"

    def createInstance(self):
        return TetikliMekanAlgoritma()

    def initAlgorithm(self, config=None):
        self.addParameter(QgsProcessingParameterVectorLayer(self.ALAN, "Çalışma Alanı Sınırı"))
        self.addParameter(QgsProcessingParameterString(self.MAHALLE_SUTUN, "Mahalle/Bölge Sütunu (opsiyonel)", optional=True))
        self.addParameter(QgsProcessingParameterRasterLayer(self.DEM, "DEM (Sayısal Yükselti Modeli)"))
        self.addParameter(QgsProcessingParameterFile(self.OSM_GPKG, "OSM GeoPackage (.gpkg)", extension="gpkg"))
        self.addParameter(QgsProcessingParameterNumber(self.H3_RES, "H3 Çözünürlüğü", type=QgsProcessingParameterNumber.Integer, defaultValue=10, minValue=7, maxValue=12))
        self.addParameter(QgsProcessingParameterNumber(self.YAGIS_MM, "Yağış P (mm)", type=QgsProcessingParameterNumber.Double, defaultValue=80.0, minValue=1.0))
        self.addParameter(QgsProcessingParameterEnum(self.TOPRAK_GRUBU, "Hidrolojik Toprak Grubu", options=["A", "B", "C", "D"], defaultValue=2))
        self.addParameter(QgsProcessingParameterString(self.PYTHON_EXE, "Python Yolu (boşsa sys.executable)", optional=True))
        self.addParameter(QgsProcessingParameterFolderDestination(self.CIKTI, "Çıktı Klasörü"))

    def processAlgorithm(self, parameters, context, feedback):
        alan_layer = self.parameterAsVectorLayer(parameters, self.ALAN, context)
        dem_layer = self.parameterAsRasterLayer(parameters, self.DEM, context)
        osm_gpkg = self.parameterAsFile(parameters, self.OSM_GPKG, context)
        mahalle_col = self.parameterAsString(parameters, self.MAHALLE_SUTUN, context)
        h3_res = self.parameterAsInt(parameters, self.H3_RES, context)
        yagis_mm = self.parameterAsDouble(parameters, self.YAGIS_MM, context)
        tg_idx = self.parameterAsEnum(parameters, self.TOPRAK_GRUBU, context)
        toprak_grubu = ["A", "B", "C", "D"][tg_idx]
        py_exe = self.parameterAsString(parameters, self.PYTHON_EXE, context).strip() or sys.executable
        cikti_dir = self.parameterAsString(parameters, self.CIKTI, context)

        betik = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tetikli_analiz.py")
        cmd = [
            py_exe, betik,
            "--alan-siniri", alan_layer.source().split("|")[0],
            "--dem", dem_layer.source(),
            "--osm-gpkg", osm_gpkg,
            "--h3-cozunurluk", str(h3_res),
            "--yagis-mm", str(yagis_mm),
            "--toprak-grubu", toprak_grubu,
            "--cikti-dizini", cikti_dir,
        ]
        if mahalle_col:
            cmd.extend(["--mahalle-sutunu", mahalle_col])

        feedback.pushInfo(f"Çalıştırılıyor: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.stdout:
            feedback.pushInfo(proc.stdout)
        if proc.returncode != 0:
            raise QgsProcessingException(proc.stderr or "tetikli_analiz.py hata ile sonlandı.")
        return {self.CIKTI: cikti_dir}
