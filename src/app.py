from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="YSA ile Spotify Şarkı Türü Sınıflandırma",
    page_icon="🎧",
    layout="wide",
)

# Yollar
ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT_DIR / "data" / "spotify_6tur_temiz.csv"
MODEL_PATH = ROOT_DIR / "outputs" / "models" / "spotify_mlp_model.joblib"
TOPO_IMG_PATH = ROOT_DIR / "outputs" / "figures" / "sekil8_ag_topolojisi.png"

CLASSES = ["acoustic", "classical", "edm", "hip-hop", "jazz", "metal"]


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    df = pd.read_csv(CLEAN_CSV)
    df["track_name"] = df["track_name"].fillna("Bilinmeyen Şarkı").astype(str)
    df["artists"] = df["artists"].fillna("Bilinmeyen Sanatçı").astype(str)
    return df


def sync_song_to_state(row):
    """Seçilen şarkının 13 özelliğini arayüz bileşenlerine aktarır."""
    st.session_state["feat_danceability"] = float(row["danceability"])
    st.session_state["feat_energy"] = float(row["energy"])
    st.session_state["feat_speechiness"] = float(row["speechiness"])
    st.session_state["feat_acousticness"] = float(row["acousticness"])
    st.session_state["feat_instrumentalness"] = float(row["instrumentalness"])
    st.session_state["feat_liveness"] = float(row["liveness"])
    st.session_state["feat_valence"] = float(row["valence"])
    st.session_state["feat_tempo"] = float(row["tempo"])
    st.session_state["feat_loudness"] = float(row["loudness"])
    st.session_state["feat_duration_sec"] = round(float(row["duration_ms"]) / 1000.0, 1)
    st.session_state["feat_time_signature"] = int(row["time_signature"])
    st.session_state["feat_mode"] = int(row["mode"])
    st.session_state["feat_explicit"] = int(row["explicit"])


def plot_probabilities(classes, probs, predicted_class):
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=150)
    colors = ["#e67e22" if c == predicted_class else "#1f4e99" for c in classes]
    y_pos = np.arange(len(classes))

    bars = ax.barh(y_pos, probs * 100, color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(classes, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Olasılık (%)", fontsize=10.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    for bar, p in zip(bars, probs * 100):
        ax.text(
            p + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"%{p:.1f}",
            va="center",
            fontsize=9.5,
            fontweight="bold" if p == probs.max() * 100 else "normal",
        )

    fig.tight_layout()
    return fig


def main():
    bundle = load_model_bundle()
    df = load_dataset()
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    model_classes = bundle["classes"]
    cv10 = bundle["cv10_metrics"]

    # Güvenli slider sınırları (veri setindeki en uç şarkılar hata vermesin diye)
    min_loud = min(-60.0, float(np.floor(df["loudness"].min())))
    max_loud = max(5.0, float(np.ceil(df["loudness"].max())))
    max_tempo = max(250.0, float(np.ceil(df["tempo"].max())))
    max_dur_sec = max(600.0, float(np.ceil(df["duration_ms"].max() / 1000.0)))
    ts_options = sorted(df["time_signature"].dropna().astype(int).unique().tolist())

    # Başlık
    st.title("🎧 YSA ile Spotify Şarkı Türü Sınıflandırma")
    st.caption(
        f"MLP Topolojisi: {cv10['topology']} | Ön İşleme: Yeo-Johnson | "
        f"öğrenme oranı={cv10['learning_rate_init']}, alpha={cv10['alpha']} | "
        f"10-fold CV doğruluğu: %{cv10['acc_mean']:.2f} | Makro F1: %{cv10['macro_f1']:.2f}"
    )

    col_left, col_right = st.columns([1.08, 1.0], gap="large")

    with col_left:
        st.subheader("1) Şarkı seç veya özellikleri ayarla")

        selected_genre = st.selectbox("Örnek şarkının türü", CLASSES, index=5)
        genre_df = df[df["track_genre"] == selected_genre].sort_values(
            ["track_name", "artists"]
        )
        song_indices = genre_df.index.tolist()

        # Varsayılan olarak metal seçiliyse "Mary On A Cross" varsa onu öne al
        default_pos = 0
        if selected_genre == "metal":
            mary_match = genre_df[
                genre_df["track_name"].str.contains("Mary On A Cross", case=False, na=False)
            ]
            if not mary_match.empty:
                default_pos = song_indices.index(mary_match.index[0])

        selected_idx = st.selectbox(
            "Şarkı",
            song_indices,
            index=default_pos,
            format_func=lambda idx: f"{df.loc[idx, 'track_name']} — {df.loc[idx, 'artists']}",
        )

        selected_row = df.loc[selected_idx]

        # Şarkı değiştiğinde tüm kaydırıcıları yeni şarkıyla eşitle
        if st.session_state.get("last_song_idx") != selected_idx:
            sync_song_to_state(selected_row)
            st.session_state["last_song_idx"] = selected_idx

        c1, c2 = st.columns(2)
        with c1:
            danceability = st.slider("danceability", 0.0, 1.0, step=0.01, key="feat_danceability")
            speechiness = st.slider("speechiness", 0.0, 1.0, step=0.01, key="feat_speechiness")
            instrumentalness = st.slider("instrumentalness", 0.0, 1.0, step=0.01, key="feat_instrumentalness")
            valence = st.slider("valence", 0.0, 1.0, step=0.01, key="feat_valence")
            loudness = st.slider("loudness (dB)", min_loud, max_loud, step=0.1, key="feat_loudness")
            mode = st.selectbox(
                "mode (tonalite)",
                [0, 1],
                format_func=lambda v: "Majör (1)" if v == 1 else "Minör (0)",
                key="feat_mode",
            )

        with c2:
            energy = st.slider("energy", 0.0, 1.0, step=0.01, key="feat_energy")
            acousticness = st.slider("acousticness", 0.0, 1.0, step=0.01, key="feat_acousticness")
            liveness = st.slider("liveness", 0.0, 1.0, step=0.01, key="feat_liveness")
            tempo = st.slider("tempo (BPM)", 0.0, max_tempo, step=0.5, key="feat_tempo")
            duration_sec = st.slider("süre (saniye)", 10.0, max_dur_sec, step=1.0, key="feat_duration_sec")
            time_signature = st.selectbox("ölçü (time_signature)", ts_options, key="feat_time_signature")

        explicit = st.selectbox(
            "explicit (açık içerik)",
            [0, 1],
            format_func=lambda v: "Evet (1)" if v == 1 else "Hayır (0)",
            key="feat_explicit",
        )

    # Modele girecek tek satırlık DataFrame
    input_dict = {
        "danceability": danceability,
        "energy": energy,
        "loudness": loudness,
        "speechiness": speechiness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "liveness": liveness,
        "valence": valence,
        "tempo": tempo,
        "duration_ms": duration_sec * 1000.0,
        "time_signature": time_signature,
        "mode": mode,
        "explicit": explicit,
    }
    X_input = pd.DataFrame([input_dict])[feature_cols]

    # Tahmin
    probs = pipeline.predict_proba(X_input)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = model_classes[pred_idx]
    pred_conf = float(probs[pred_idx]) * 100

    # Kullanıcının kaydırıcıları değiştirip değiştirmediğini kontrol et
    is_modified = any(
        abs(float(input_dict[col]) - float(selected_row[col])) > (150.0 if col == "duration_ms" else 0.015)
        for col in feature_cols
    )

    with col_right:
        st.subheader("2) Ağın tahmini")
        st.metric(label="Tahmin edilen tür", value=pred_class, delta=f"%{pred_conf:.1f} olasılık")

        if is_modified:
            st.info(
                f"🛠️ Özellikler manuel değiştirildi (başlangıç şarkısının gerçek türü: **{selected_genre}**)."
            )
        elif pred_class == selected_genre:
            st.success(f"✅ Doğru — gerçek tür: **{selected_genre}**")
        else:
            st.error(f"❌ Yanlış — gerçek tür: **{selected_genre}**")

        fig = plot_probabilities(model_classes, probs, pred_class)
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("3) Ağ topolojisi ve doğrulama özeti")
    if TOPO_IMG_PATH.exists():
        st.image(
            str(TOPO_IMG_PATH),
            caption=f"En uygun ağ mimarisi (10-fold CV): {cv10['topology']} | Aktivasyon: ReLU / Softmax | Optimizasyon: Adam",
        )
    else:
        st.warning("Topoloji görseli bulunamadı. Önce `src/03_final_model.py` dosyasını çalıştırın.")


if __name__ == "__main__":
    main()