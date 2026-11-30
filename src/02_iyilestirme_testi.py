from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT_DIR / "data" / "spotify_6tur_temiz.csv"

CONTINUOUS_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms", "time_signature"
]
BINARY_COLS = ["mode", "explicit"]
CAT_COLS = ["key"]
TARGET_COL = "track_genre"


def build_preprocessor(scaler_type="standard", include_key=True):
    num_scaler = StandardScaler() if scaler_type == "standard" else PowerTransformer(method="yeo-johnson")
    transformers = [
        ("num", num_scaler, CONTINUOUS_COLS),
        ("bin", "passthrough", BINARY_COLS),
    ]
    if include_key:
        transformers.append(
            ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), CAT_COLS)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def main():
    print(f"scikit-learn sürümü: {sklearn.__version__}")
    df = pd.read_csv(CLEAN_CSV)
    X = df[CONTINUOUS_COLS + BINARY_COLS + CAT_COLS]
    y = df[TARGET_COL]

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    # Karşılaştırılacak kontrollü adaylar
    deneyler = [
        ("1) Taslak Referans (Std + key | 16, relu, a=0.0001)",
         "standard", True, dict(hidden_layer_sizes=(16,), activation="relu", learning_rate_init=0.01, alpha=0.0001, max_iter=500)),

        ("2) Std + key | 64, relu, a=0.5 (Güçlü L2)",
         "standard", True, dict(hidden_layer_sizes=(64,), activation="relu", learning_rate_init=0.001, alpha=0.5, max_iter=500)),

        ("3) Std + key | (64,32), relu, a=1.0 (Güçlü L2)",
         "standard", True, dict(hidden_layer_sizes=(64, 32), activation="relu", learning_rate_init=0.001, alpha=1.0, max_iter=500)),

        ("4) Yeo-Johnson + key | 32, relu, a=0.1",
         "yeo", True, dict(hidden_layer_sizes=(32,), activation="relu", learning_rate_init=0.001, alpha=0.1, max_iter=500)),

        ("5) Yeo-Johnson + key | 64, relu, a=0.5",
         "yeo", True, dict(hidden_layer_sizes=(64,), activation="relu", learning_rate_init=0.001, alpha=0.5, max_iter=500)),

        ("6) Yeo-Johnson + key | (64,32), relu, a=1.0",
         "yeo", True, dict(hidden_layer_sizes=(64, 32), activation="relu", learning_rate_init=0.001, alpha=1.0, max_iter=500)),

        ("7) Yeo-Johnson + key | 64, tanh, a=0.5",
         "yeo", True, dict(hidden_layer_sizes=(64,), activation="tanh", learning_rate_init=0.001, alpha=0.5, max_iter=500)),

        ("8) Yeo-Johnson + key YOK | 64, relu, a=0.5",
         "yeo", False, dict(hidden_layer_sizes=(64,), activation="relu", learning_rate_init=0.001, alpha=0.5, max_iter=500)),

        ("9) Yeo-Johnson + key YOK | (64,32), relu, a=0.5",
         "yeo", False, dict(hidden_layer_sizes=(64, 32), activation="relu", learning_rate_init=0.001, alpha=0.5, max_iter=500)),

        ("10) Yeo-Johnson + key YOK | 64, tanh, a=0.1",
         "yeo", False, dict(hidden_layer_sizes=(64,), activation="tanh", learning_rate_init=0.001, alpha=0.1, max_iter=500)),

        ("11) Yeo-Johnson + key YOK | (64,32), relu, early_stop",
         "yeo", False, dict(hidden_layer_sizes=(64, 32), activation="relu", learning_rate_init=0.003, alpha=0.1, max_iter=500, early_stopping=True, n_iter_no_change=20)),
    ]

    sonuclar = []
    baslangic = time.time()

    print("\n10-Fold Stratified CV karşılaştırması çalışıyor...\n")
    for ad, scaler_type, include_key, mlp_params in deneyler:
        pipe = Pipeline([
            ("prep", build_preprocessor(scaler_type=scaler_type, include_key=include_key)),
            ("mlp", MLPClassifier(random_state=42, **mlp_params)),
        ])
        scores = cross_validate(
            pipe, X, y, cv=cv,
            scoring={"acc": "accuracy", "f1": "f1_macro"},
            n_jobs=-1
        )
        acc_mean = scores["test_acc"].mean() * 100
        acc_std = scores["test_acc"].std() * 100
        f1_mean = scores["test_f1"].mean() * 100
        sonuclar.append((ad, acc_mean, acc_std, f1_mean))
        print(f"{ad:<56} | Doğruluk: %{acc_mean:5.2f} (±{acc_std:4.2f}) | Makro F1: %{f1_mean:5.2f}")

    en_iyi = max(sonuclar, key=lambda x: x[1])
    print("\n" + "=" * 95)
    print(f"EN İYİ ADAY: {en_iyi[0]}")
    print(f"Doğruluk: %{en_iyi[1]:.2f} (±{en_iyi[2]:.2f}) | Makro F1: %{en_iyi[3]:.2f}")
    print(f"Toplam süre: {time.time() - baslangic:.1f} sn")


if __name__ == "__main__":
    main()