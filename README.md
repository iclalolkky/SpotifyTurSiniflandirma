# 🎧 Spotify Şarkı Türü Sınıflandırma (MLP / YSA)

Spotify ses özelliklerinden (danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration_ms, time_signature, mode, explicit) 6 müzik türünü (**acoustic, classical, edm, hip-hop, jazz, metal**) sınıflandıran Çok Katmanlı Algılayıcı (MLP) projesi ve etkileşimli Streamlit arayüzü.

## Proje Yapısı

```text
SpotifyTurSiniflandirma/
├── data/
│   └── spotify_6tur_temiz.csv          # Temizlenmiş 4.553 şarkılık veri seti
├── outputs/
│   ├── figures/                        # Konfüzyon matrisleri, karşılaştırma ve topoloji grafikleri
│   ├── models/
│   │   └── spotify_mlp_model.joblib    # Final eğitilmiş Pipeline (Yeo-Johnson + MLP)
│   ├── deney_sonuclari.csv             # 4 senaryo x 48 yapılandırma tam sonuç tablosu
│   └── en_iyi_sonuclar.json            # Her senaryonun en iyi modeli
├── src/
│   ├── 01_veri_hazirla.py              # Veri temizleme ve filtreleme
│   ├── 02_iyilestirme_testi.py         # Ön işleme ve L2 karşılaştırma testi
│   ├── 02_deneyler.py                  # 4 doğrulama senaryosu ve grafik üretimi
│   ├── 03_final_model.py               # Final model eğitimi ve topoloji diyagramı
│   └── app.py                          # Etkileşimli Streamlit arayüzü
└── requirements.txt