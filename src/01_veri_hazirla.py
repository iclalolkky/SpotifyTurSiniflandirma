from pathlib import Path
import pandas as pd

# Proje yollari
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT_DIR / "data" / "spotify-tracks-dataset-detailed.csv"
CLEAN_CSV = ROOT_DIR / "data" / "spotify_6tur_temiz.csv"

# Seçilen 6 tür ve modelde kullanılacak 14 ham özellik
SELECTED_GENRES = ["acoustic", "classical", "edm", "hip-hop", "jazz", "metal"]

CONTINUOUS_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms", "time_signature"
]
BINARY_COLS = ["mode", "explicit"]
CAT_COLS = ["key"]
FEATURE_COLS = CONTINUOUS_COLS + BINARY_COLS + CAT_COLS
META_COLS = ["track_id", "artists", "album_name", "track_name"]
TARGET_COL = "track_genre"


def main():
    print(f"Ham veri okunuyor: {RAW_CSV}")
    df = pd.read_csv(RAW_CSV)

    # Varsa gereksiz indeks sütununu temizle
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    print(f"\n1) Ham veri boyutu: {df.shape[0]} satır, {df.shape[1]} sütun")
    print(f"   Sütunlar: {list(df.columns)}")
    print(f"   Toplam benzersiz tür sayısı: {df[TARGET_COL].nunique()}")

    # Seçilen 6 türü filtrele
    df_sub = df[df[TARGET_COL].isin(SELECTED_GENRES)].copy()
    print(f"\n2) Seçilen 6 tür sonrası satır sayısı: {len(df_sub)}")
    print("   Ham sınıf dağılımı:")
    print(df_sub[TARGET_COL].value_counts().sort_index().to_string())

    # Eksik değer kontrolü
    eksik_sayisi = df_sub[FEATURE_COLS + [TARGET_COL]].isna().sum().sum()
    print(f"\n3) Özellik ve etiket sütunlarındaki eksik değer sayısı: {eksik_sayisi}")
    if eksik_sayisi > 0:
        df_sub = df_sub.dropna(subset=FEATURE_COLS + [TARGET_COL]).copy()
        print(f"   Eksik satırlar silindikten sonra kalan: {len(df_sub)}")

    # explicit sütununu 0/1 tamsayıya çevir
    df_sub["explicit"] = df_sub["explicit"].astype(int)
    df_sub["mode"] = df_sub["mode"].astype(int)
    df_sub["key"] = df_sub["key"].astype(int)

    # Çakışan kayıtları çıkar
    tur_sayisi = df_sub.groupby(FEATURE_COLS)[TARGET_COL].transform("nunique")
    cakisan_mask = tur_sayisi > 1
    cakisan_sayisi = int(cakisan_mask.sum())
    df_sub = df_sub[~cakisan_mask].copy()
    print(f"\n4) Birden fazla türde etiketli (çakışan) çıkarılan satır: {cakisan_sayisi}")

    # Kopya satırları sil (ilkini tut)
    onceki_uzunluk = len(df_sub)
    df_sub = df_sub.drop_duplicates(subset=FEATURE_COLS, keep="first").copy()
    kopya_sayisi = onceki_uzunluk - len(df_sub)
    print(f"5) Silinen kopya satır sayısı: {kopya_sayisi}")

    # track_id bazlı çakışma/kopya kaldı mı kontrol et
    kalan_id_kopya = int(df_sub["track_id"].duplicated().sum())
    print(f"   Kalan benzersiz olmayan track_id sayısı: {kalan_id_kopya}")

    # Son sınıf dağılımı ve alt referans (baseline)
    print(f"\n6) Temizleme sonrası toplam örnek sayısı: {len(df_sub)}")
    dagilim = df_sub[TARGET_COL].value_counts().sort_index()
    oranlar = (dagilim / len(df_sub) * 100).round(1)
    ozet_tablo = pd.DataFrame({"Adet": dagilim, "Oran (%)": oranlar})
    print(ozet_tablo.to_string())
    print(f"\n   Alt referans (en kalabalık sınıf / baseline): %{oranlar.max():.1f}")

    # Sürekli özelliklerin çarpıklık (skewness) değerleri
    print("\n7) Sürekli özelliklerin çarpıklık (skewness) değerleri:")
    print(df_sub[CONTINUOUS_COLS].skew().round(2).to_string())

    # Temiz veri setini kaydet (Streamlit'te şarkı seçebilmek için meta sütunları da tutuyoruz)
    kayit_sutunlari = [c for c in META_COLS if c in df_sub.columns] + FEATURE_COLS + [TARGET_COL]
    df_sub[kayit_sutunlari].to_csv(CLEAN_CSV, index=False)
    print(f"\nTemiz veri başarıyla kaydedildi: {CLEAN_CSV}")


if __name__ == "__main__":
    main()