import json
from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Yollar
ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT_DIR / "data" / "spotify_6tur_temiz.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

CONTINUOUS_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms", "time_signature"
]
BINARY_COLS = ["mode", "explicit"]
FEATURE_COLS = CONTINUOUS_COLS + BINARY_COLS
TARGET_COL = "track_genre"
CLASSES = ["acoustic", "classical", "edm", "hip-hop", "jazz", "metal"]


def draw_topology_diagram(hidden_layers, save_path):
    """13 -> 64 -> 32 -> 6 mimarisini okunabilir şekilde çizer."""
    fig, ax = plt.subplots(figsize=(11, 6.4), dpi=300)
    ax.axis("off")

    x_positions = [0.20, 0.46, 0.70, 0.90]
    layer_colors = ["#7f8fa6", "#1f4e99", "#2980b9", "#e67e22"]

    # Girdi (13 nöronun tamamı), Gizli 1 & 2 (5 üst + "..." + 5 alt), Çıktı (6 nöron)
    y_input = np.linspace(0.94, 0.06, len(FEATURE_COLS))
    y_hidden_slots = np.linspace(0.92, 0.08, 11)
    y_hidden_nodes = np.concatenate([y_hidden_slots[:5], y_hidden_slots[6:]])
    y_hidden_dots = y_hidden_slots[5]
    y_output = np.linspace(0.82, 0.18, len(CLASSES))

    layers_y = [y_input, y_hidden_nodes, y_hidden_nodes, y_output]

    # Katmanlar arası bağlantılar
    for idx in range(len(layers_y) - 1):
        x1, x2 = x_positions[idx], x_positions[idx + 1]
        for y1 in layers_y[idx]:
            for y2 in layers_y[idx + 1]:
                ax.plot([x1, x2], [y1, y2], color="#b2bec3", linewidth=0.45, alpha=0.35, zorder=1)

    # Nöronları çiz
    for idx, ys in enumerate(layers_y):
        xs = np.full_like(ys, x_positions[idx])
        ax.scatter(xs, ys, s=155, color=layer_colors[idx], edgecolors="white", linewidth=1.1, zorder=3)

    # Gizli katmanlarda "..." simgesi
    for h_idx in [1, 2]:
        ax.text(
            x_positions[h_idx], y_hidden_dots, "⋮",
            ha="center", va="center", fontsize=20, fontweight="bold", color="#2d3436", zorder=4
        )

    # Sol tarafta 13 girdi özelliğinin adları
    for y_pos, feat_name in zip(y_input, FEATURE_COLS):
        ax.text(
            x_positions[0] - 0.025, y_pos, feat_name,
            ha="right", va="center", fontsize=9.5, color="#2d3436"
        )

    # Sağ tarafta 6 sınıf adı
    for y_pos, cls_name in zip(y_output, CLASSES):
        ax.text(
            x_positions[-1] + 0.025, y_pos, cls_name,
            ha="left", va="center", fontsize=10.5, fontweight="bold", color="#2d3436"
        )

    # Alt katman başlıkları
    layer_labels = [
        f"Girdi Katmanı\n{len(FEATURE_COLS)} nöron",
        f"Gizli Katman 1 (ReLU)\n{hidden_layers[0]} nöron",
        f"Gizli Katman 2 (ReLU)\n{hidden_layers[1]} nöron",
        f"Çıktı Katmanı (softmax)\n{len(CLASSES)} nöron",
    ]
    for x_pos, text in zip(x_positions, layer_labels):
        ax.text(
            x_pos, -0.05, text,
            ha="center", va="top", fontsize=10.5, fontweight="bold", color="#2d3436"
        )

    ax.set_xlim(-0.02, 1.06)
    ax.set_ylim(-0.16, 1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    # 10-fold CV en iyi hiperparametrelerini oku
    with open(OUTPUTS_DIR / "en_iyi_sonuclar.json", "r", encoding="utf-8") as f:
        best_results = json.load(f)

    cv10 = best_results["cv10"]
    hidden_layers = tuple(cv10["hidden_layer_sizes"])
    lr = cv10["learning_rate_init"]
    alpha = cv10["alpha"]

    print(f"Final model yapılandırması (10-fold CV en iyisi): {cv10['topology']} | lr={lr} | alpha={alpha}")

    # Veriyi oku ve final pipeline'ı tüm temiz veriyle eğit
    df = pd.read_csv(CLEAN_CSV)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", PowerTransformer(method="yeo-johnson", standardize=True), CONTINUOUS_COLS),
            ("bin", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation="relu",
        solver="adam",
        learning_rate_init=lr,
        alpha=alpha,
        max_iter=500,
        random_state=42,
    )
    pipeline = Pipeline([("prep", preprocessor), ("mlp", mlp)])
    pipeline.fit(X, y)

    # Model paketi olarak kaydet (Streamlit arayüzü bunu doğrudan okuyacak)
    model_bundle = {
        "pipeline": pipeline,
        "feature_cols": FEATURE_COLS,
        "continuous_cols": CONTINUOUS_COLS,
        "binary_cols": BINARY_COLS,
        "classes": list(pipeline.classes_),
        "cv10_metrics": cv10,
    }
    model_path = MODELS_DIR / "spotify_mlp_model.joblib"
    joblib.dump(model_bundle, model_path)
    print(f"Model başarıyla kaydedildi: {model_path}")
    print(f"Eğitim epok sayısı: {mlp.n_iter_} | Son kayıp (loss): {mlp.loss_:.4f}")

    # Ağ topolojisi görselini üret
    topo_fig_path = FIGURES_DIR / "sekil8_ag_topolojisi.png"
    draw_topology_diagram(hidden_layers, topo_fig_path)
    print(f"Ağ topolojisi görseli kaydedildi: {topo_fig_path}")


if __name__ == "__main__":
    main()