from itertools import product
import json
from pathlib import Path
import time
import warnings

import matplotlib
matplotlib.use("Agg")  # Pencereleri açmadan doğrudan PNG kaydetmek için
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Yollar
ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT_DIR / "data" / "spotify_6tur_temiz.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# İyileştirilmiş özellik seti (key çıkarıldı -> 11 sürekli + 2 ikili = 13 girdi nöronu)
CONTINUOUS_COLS = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms", "time_signature"
]
BINARY_COLS = ["mode", "explicit"]
FEATURE_COLS = CONTINUOUS_COLS + BINARY_COLS
TARGET_COL = "track_genre"
CLASSES = ["acoustic", "classical", "edm", "hip-hop", "jazz", "metal"]
N_INPUTS = len(FEATURE_COLS)  # 13
N_OUTPUTS = len(CLASSES)      # 6

# Hiperparametre arama uzayı (6 x 2 x 4 = 48 yapılandırma)
TOPOLOGIES = [(16,), (32,), (64,), (32, 16), (64, 32), (128, 64)]
LEARNING_RATES = [0.001, 0.01]
ALPHAS = [0.0001, 0.1, 0.5, 1.0]
MAX_ITER = 500
RANDOM_STATE = 42


def format_topology(hidden):
    return "-".join([str(N_INPUTS)] + [str(h) for h in hidden] + [str(N_OUTPUTS)])


def build_pipeline(hidden, lr, alpha):
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", PowerTransformer(method="yeo-johnson", standardize=True), CONTINUOUS_COLS),
            ("bin", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
    )
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden,
        activation="relu",
        solver="adam",
        learning_rate_init=lr,
        alpha=alpha,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
    )
    return Pipeline([("prep", preprocessor), ("mlp", mlp)])


def evaluate_one_config(scenario_name, splits, X, y, hidden, lr, alpha):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    fold_accs = []
    y_true_all = []
    y_pred_all = []

    for train_idx, test_idx in splits:
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        pipe = build_pipeline(hidden, lr, alpha)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        fold_accs.append(accuracy_score(y_test, preds))
        y_true_all.extend(y_test.tolist())
        y_pred_all.extend(preds.tolist())

    mean_acc = float(np.mean(fold_accs)) * 100
    std_acc = float(np.std(fold_accs)) * 100
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_all, y_pred_all, labels=CLASSES, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true_all, y_pred_all, labels=CLASSES)

    return {
        "scenario": scenario_name,
        "hidden": hidden,
        "topology": format_topology(hidden),
        "lr": lr,
        "alpha": alpha,
        "acc_mean": mean_acc,
        "acc_std": std_acc,
        "macro_precision": float(prec) * 100,
        "macro_recall": float(rec) * 100,
        "macro_f1": float(f1) * 100,
        "fold_accs": [round(a * 100, 2) for a in fold_accs],
        "cm": cm,
        "y_true_all": y_true_all,
        "y_pred_all": y_pred_all,
    }


def save_confusion_matrix(cm, title, filename):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm, row_sums, where=row_sums != 0) * 100

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=300)
    ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Tahmin edilen sınıf", fontsize=11, labelpad=8)
    ax.set_ylabel("Gerçek sınıf", fontsize=11, labelpad=8)
    ax.set_xticks(np.arange(len(CLASSES)))
    ax.set_yticks(np.arange(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(CLASSES, fontsize=10)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            val = cm[i, j]
            pct = cm_pct[i, j]
            color = "white" if pct >= 55 else "black"
            ax.text(
                j, i, f"{val}\n%{pct:.0f}",
                ha="center", va="center", color=color, fontsize=9.5
            )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_scenario_comparison(best_by_scenario, filename):
    labels = ["Eğitim = Test", "5-fold CV", "10-fold CV", "%80-%20 (5 tekrar)"]
    keys = ["train_test", "cv5", "cv10", "split80_20"]
    means = [best_by_scenario[k]["acc_mean"] for k in keys]
    stds = [best_by_scenario[k]["acc_std"] for k in keys]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=300)
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color="#1f4e99", width=0.55, ecolor="#555555")

    ax.set_ylim(0, 109)
    ax.set_ylabel("Doğruluk (%)", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + std + 1.5,
            f"%{mean:.1f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_topology_overfitting_plot(df_all, filename):
    topo_order = [format_topology(t) for t in TOPOLOGIES]

    train_best = (
        df_all[df_all["scenario"] == "train_test"]
        .groupby("topology")["acc_mean"].max()
        .reindex(topo_order)
    )
    cv10_weak_l2 = (
        df_all[(df_all["scenario"] == "cv10") & (df_all["alpha"] == 0.0001)]
        .groupby("topology")["acc_mean"].max()
        .reindex(topo_order)
    )
    cv10_best_l2 = (
        df_all[df_all["scenario"] == "cv10"]
        .groupby("topology")["acc_mean"].max()
        .reindex(topo_order)
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.5), dpi=300)
    ax.plot(topo_order, train_best, marker="o", linewidth=2.2, color="#e67e22", label="Eğitim = Test (en iyi)")
    ax.plot(topo_order, cv10_best_l2, marker="s", linewidth=2.2, color="#1f4e99", label="10-fold CV (en iyi L2 ile)")
    ax.plot(topo_order, cv10_weak_l2, marker="^", linewidth=2.0, linestyle="--", color="#c0392b", label="10-fold CV (zayıf L2, alpha=0.0001)")

    ax.set_ylim(60, 103)
    ax.set_ylabel("Doğruluk (%)", fontsize=11)
    ax.set_xlabel("Ağ Topolojisi", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="center right")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    df = pd.read_csv(CLEAN_CSV)
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    all_idx = np.arange(len(df))

    # 4 senaryo için sabit (adil karşılaştırmalı) bölünmeler
    scenarios = {
        "train_test": (
            "Eğitim = Test",
            [(all_idx, all_idx)],
            "sekil1_cm_egitim_test.png",
        ),
        "cv5": (
            "5-fold CV",
            list(StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(X, y)),
            "sekil2_cm_5fold.png",
        ),
        "cv10": (
            "10-fold CV",
            list(StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE).split(X, y)),
            "sekil3_cm_10fold.png",
        ),
        "split80_20": (
            "%80-%20 (5 tekrar)",
            [
                train_test_split(all_idx, test_size=0.20, stratify=y, random_state=seed)
                for seed in range(5)
            ],
            "sekil4_cm_80_20.png",
        ),
    }

    configs = list(product(TOPOLOGIES, LEARNING_RATES, ALPHAS))
    print(f"Toplam yapılandırma/senaryo: {len(configs)} | 4 senaryo başlatılıyor...\n")

    all_rows = []
    best_by_scenario = {}
    best_json = {}

    for key, (label, splits, cm_file) in scenarios.items():
        s_start = time.time()
        print(f">>> Senaryo çalışıyor: {label} ({len(configs)} x {len(splits)} = {len(configs) * len(splits)} ağ)...")

        results = Parallel(n_jobs=-1)(
            delayed(evaluate_one_config)(key, splits, X, y, hidden, lr, alpha)
            for hidden, lr, alpha in configs
        )

        # Tüm sonuçları tabloya ekle
        for r in results:
            all_rows.append({
                "scenario": r["scenario"],
                "topology": r["topology"],
                "hidden": str(r["hidden"]),
                "lr": r["lr"],
                "alpha": r["alpha"],
                "acc_mean": round(r["acc_mean"], 4),
                "acc_std": round(r["acc_std"], 4),
                "macro_precision": round(r["macro_precision"], 4),
                "macro_recall": round(r["macro_recall"], 4),
                "macro_f1": round(r["macro_f1"], 4),
            })

        # En iyi yapılandırmayı seç (öncelik ortalama doğruluk, eşitlikte Makro F1)
        best = max(results, key=lambda r: (r["acc_mean"], r["macro_f1"]))
        best_by_scenario[key] = best

        # Konfüzyon matrisini kaydet
        cm_title = f"{label} — {best['topology']}, doğruluk %{best['acc_mean']:.1f}"
        save_confusion_matrix(best["cm"], cm_title, cm_file)

        best_json[key] = {
            "label": label,
            "hidden_layer_sizes": list(best["hidden"]),
            "topology": best["topology"],
            "learning_rate_init": best["lr"],
            "alpha": best["alpha"],
            "acc_mean": round(best["acc_mean"], 2),
            "acc_std": round(best["acc_std"], 2),
            "macro_precision": round(best["macro_precision"], 2),
            "macro_recall": round(best["macro_recall"], 2),
            "macro_f1": round(best["macro_f1"], 2),
            "fold_accs": best["fold_accs"],
        }

        print(
            f"    Tamamlandı ({time.time() - s_start:.1f} sn) | "
            f"En iyi: {best['topology']} (lr={best['lr']}, alpha={best['alpha']}) -> "
            f"Doğruluk: %{best['acc_mean']:.2f} (±{best['acc_std']:.2f}) | Makro F1: %{best['macro_f1']:.2f}\n"
        )

    # CSV ve JSON kaydet
    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(OUTPUTS_DIR / "deney_sonuclari.csv", index=False)
    with open(OUTPUTS_DIR / "en_iyi_sonuclar.json", "w", encoding="utf-8") as f:
        json.dump(best_json, f, ensure_ascii=False, indent=2)

    # Karşılaştırma ve aşırı öğrenme grafiklerini kaydet
    save_scenario_comparison(best_by_scenario, "sekil5_senaryo_karsilastirma.png")
    save_topology_overfitting_plot(df_all, "sekil6_topoloji_asiri_ogrenme.png")

    # Konsola özet rapor yazdır
    print("=" * 95)
    print("4 SENARYONUN ÖZET TABLOSU")
    print("=" * 95)
    for key in ["train_test", "cv5", "cv10", "split80_20"]:
        b = best_json[key]
        print(
            f"{b['label']:<20} | {b['topology']:<12} | lr={b['learning_rate_init']:<5} | "
            f"alpha={b['alpha']:<6} | Doğruluk: %{b['acc_mean']:5.2f} (±{b['acc_std']:4.2f}) | "
            f"P/R/F1: %{b['macro_precision']:5.2f} / %{b['macro_recall']:5.2f} / %{b['macro_f1']:5.2f}"
        )
        if len(b["fold_accs"]) > 1:
            print(f"   Katlama/ayırma doğrulukları: {b['fold_accs']}")

    print("\n" + "=" * 95)
    print("10-FOLD CV SINIF BAZLI RAPOR (En İyi Model)")
    print("=" * 95)
    cv10_best = best_by_scenario["cv10"]
    print(classification_report(cv10_best["y_true_all"], cv10_best["y_pred_all"], target_names=CLASSES, digits=3))

    print(f"Tüm sonuçlar ve 6 grafik kaydedildi: {OUTPUTS_DIR}")
    print(f"Toplam süre: {time.time() - t0:.1f} sn")


if __name__ == "__main__":
    main()