# Tetikli Mekân – Açık Kaynak Yüzey Akışı ve Sel Tehlike Analiz Araç Seti

Herhangi bir mahalle veya kentsel alan için **çevrimdışı**, **Buca'dan bağımsız** ve **müdahale/çözüm seçimi içermeyen** yüzey akışı, memba havzası ve yağış–akış eğrisi analiz aracı.

## 5 Dakikada Başka Bir Mahallede Nasıl Çalıştırılır?

1. **Gereksinimleri kurun:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Üç yöntemden biriyle çalıştırın:**
   - **Tek komut (internetten otomatik OSM + Copernicus DEM indirir; gerçek ölçüm: ~85–140 saniye):**
     ```bash
     python tetikli_analiz.py --il İzmir --ilce Gaziemir --mahalle Atıfbey --cikti-dizini cikti
     ```
   - **Çevrimdışı demo (`demo_verisi/` içinden internet olmadan; gerçek ölçüm: ~2–15 saniye):**
     ```bash
     python tetikli_analiz.py --cevrimdisi --ilce Gaziemir --mahalle Atıfbey --cikti-dizini cikti
     ```
   - **Yerel dosyalarla (`--alan-siniri`, `--dem`, `--osm-gpkg`; gerçek ölçüm: ~1,5–15 saniye):**
     ```bash
     python tetikli_analiz.py --alan-siniri alan_siniri.gpkg --mahalle-sutunu mahalle --dem dem.tif --osm-gpkg osm.gpkg --h3-cozunurluk 10 --yagis-mm 80 --toprak-grubu C --cikti-dizini cikti
     ```
   *(CRS varsayılan olarak `auto` seçilir; alan merkezine göre uygun UTM dilimini otomatik belirler.)*

## Üretilen Çıktılar

| Dosya | Açıklama |
| :--- | :--- |
| `yidep_risk_tablosu.csv` | Hücre bazında (`h3_id`) tehlike, maruziyet, geçirimsizlik, akış hacmi ve göreli risk sırası |
| `izsu_havza_giris.gpkg` | Memba havzası (`memba_havzasi`), dış havzadan giriş noktaları (`havza_giris_noktalari`) ve D8 akış yolları |
| `akom_esik_egrisi.png` / `.csv` | `P = 5–100 mm` (`5 mm` adım) yağış–akış eğrisi (eşik/kademe önermez) |
| `ilce_acik_alanlar.gpkg` | OSM'deki park, okul, otopark ve boş alanların havza/akış konumuyla listesi (seçim yapmaz) |
| `muhtar_sel_karti.pdf` | A4 boyutunda mahalle başına 1 sayfa sel tehlike ve maruziyet özeti |
| `web_harita.html` | `folium` ile üretilmiş, Esri altlığı içermeyen çevrimdışı etkileşimli harita |

## QGIS Processing Araç Kutusunda Kullanım
- QGIS'te **Processing Toolbox → Scripts → Add Script to Toolbox** menüsünden `tetikli_mekan_qgis.py` dosyasını ekleyin.
- QGIS Python ortamında ek paket kurulumu gerekmez; sarmalayıcı doğrudan komut satırı aracını (`tetikli_analiz.py`) çağırır.

## Lisanslar
- Yazılım: **MIT Lisansı** (`LICENSE`)
- Veri lisansları: `VERI_LISANSLARI.md` (OSM: ODbL, Copernicus DEM: serbest erişim; Esri altlığı dahil edilmemiştir).
