"""
Generate charts and comparison tables from results/metrics.json.

Charts produced:
  1. comparison.png           — grouped bar chart of primary models
  2. optuna_convergence.png   — Optuna trial history for all models
  3. metric_heatmap.png       — heatmap: models × metrics
  4. ndcg_vs_recall.png       — scatter NDCG@10 vs Recall@10
  5. boosting_comparison.png  — LightGBM: top-50k pool vs ALS-top200 pool
  6. fusion_alpha.png         — NDCG@k vs fusion mixing coefficient α
  7. content_knn_slices.png   — NDCG@k vs embedding prefix dimension

Usage:
    uv run python scripts/08_report.py [--results-dir results]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import pandas as pd

METRIC_COLS = ["ndcg@10", "precision@10", "recall@10"]

MODEL_LABELS = {
    "als":                      "ALS",
    "bpr":                      "BPR",
    "lightfm_cf":               "LightFM CF",
    "lightfm_item_meta":        "LightFM + Item Meta",
    "lightfm_user_meta":        "LightFM + User Meta",
    "lightfm_vk_emb":           "LightFM + VK Emb",
    "lightfm_all":              "LightFM + All",
    "content_knn":              "Content KNN",
    "content_knn_slices":       "Content KNN (best slice)",
    "fusion":                   "Fusion (ALS + Content)",
    "boosting":                 "LightGBM (50k pool)",
    "boosting_content":         "LightGBM + Content (50k pool)",
    "boosting_als200":          "LightGBM (ALS-200 pool)",
    "boosting_content_als200":  "LightGBM + Content (ALS-200 pool)",
}

# Keys shown in the main comparison chart
PRIMARY_MODELS = [
    "als", "bpr",
    "lightfm_cf", "lightfm_item_meta", "lightfm_user_meta", "lightfm_vk_emb", "lightfm_all",
    "content_knn", "fusion",
    "boosting", "boosting_content",
]

COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2",
          "#937860", "#DA8BC3", "#8C8C8C", "#CCB974", "#64B5CD",
          "#2E86AB", "#E84855"]


# ── Data loading ─────────────────────────────────────────────────────────────

def load_results(path: str) -> pd.DataFrame:
    with open(path) as f:
        data = json.load(f)
    rows = []
    for key, metrics in data.items():
        row = {"model_key": key, "model": MODEL_LABELS.get(key, key)}
        for col in METRIC_COLS:
            row[col] = metrics.get(col, float("nan"))
        row["val_ndcg@10"] = metrics.get("val_ndcg@10", float("nan"))
        rows.append(row)
    df = pd.DataFrame(rows).set_index("model")
    return df.sort_values("ndcg@10", ascending=False)


def load_optuna_trials(path: str) -> dict[str, list[dict]]:
    with open(path) as f:
        data = json.load(f)
    result = {}
    for key, metrics in data.items():
        trials = metrics.get("optuna_trials")
        if trials:
            result[key] = trials
    return result


def load_raw(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


# ── Console table ─────────────────────────────────────────────────────────────

def print_table(df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("Recommendation Model Comparison (test set, k=10)")
    print("Evaluation: like | share | bookmark | timespent_ratio > 0.7")
    print("=" * 70)
    display = df[METRIC_COLS + ["val_ndcg@10"]].copy()
    print(display.to_string(float_format=lambda x: f"{x:.4f}"))
    print("=" * 70 + "\n")


# ── Chart 1: Main comparison bar chart ───────────────────────────────────────

def plot_comparison(df: pd.DataFrame, out_path: str) -> None:
    # Keep only primary models that have data
    primary = [MODEL_LABELS.get(k, k) for k in PRIMARY_MODELS]
    sub = df[df.index.isin(primary)].copy()
    if sub.empty:
        sub = df  # fallback: show everything

    models   = sub.index.tolist()
    n_models = len(models)
    x        = np.arange(n_models)
    width    = 0.25
    colors   = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(max(12, n_models * 1.5), 5))
    for i, (metric, color) in enumerate(zip(METRIC_COLS, colors)):
        vals = sub[metric].tolist()
        bars = ax.bar(x + i * width, vals, width, label=metric.upper(), color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0005, f"{h:.3f}",
                        ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x + width)
    ax.set_xticklabels(models, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Скор модели")
    ax.set_title("Сводное сравнение моделей (VK-LSVD, k=10)")
    ax.legend()
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Chart 2: Optuna convergence ───────────────────────────────────────────────

def plot_optuna_convergence(trials_by_model: dict, out_path: str) -> None:
    if not trials_by_model:
        print("No Optuna trial data found — skipping convergence plot.")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    colors_iter = iter(COLORS)

    for model_key, trials in sorted(trials_by_model.items()):
        # skip _als200 variants from convergence (same study as base)
        if model_key.endswith("_als200"):
            continue
        label  = MODEL_LABELS.get(model_key, model_key)
        color  = next(colors_iter)
        values = [t.get("value") or float("nan") for t in trials]
        best_so_far = []
        current_best = float("-inf")
        for v in values:
            if not np.isnan(v):
                current_best = max(current_best, v)
            best_so_far.append(current_best if current_best > float("-inf") else float("nan"))

        x = np.arange(1, len(values) + 1)
        ax.plot(x, best_so_far, "-o", color=color, label=label, markersize=4, linewidth=1.5)
        ax.scatter(x, values, color=color, alpha=0.3, s=15)

    ax.set_xlabel("Эпоха Optuna")
    ax.set_ylabel("Значение ndcg@10 на валидации (м.б. сэмпл)")
    ax.set_title("Сходимость оптимизации гиперпараметров — Все модели")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Chart 3: Metric heatmap ───────────────────────────────────────────────────

def plot_metric_heatmap(df: pd.DataFrame, out_path: str) -> None:
    # Exclude _als200 from heatmap (shown in boosting comparison instead)
    sub = df[~df["model_key"].isin(["boosting_als200", "boosting_content_als200",
                                     "content_knn_slices"])]
    data = sub[METRIC_COLS].values.astype(float)
    col_min   = np.nanmin(data, axis=0)
    col_max   = np.nanmax(data, axis=0)
    col_range = np.where(col_max - col_min > 0, col_max - col_min, 1)
    data_norm = (data - col_min) / col_range

    fig, ax = plt.subplots(figsize=(6, max(4, len(sub) * 0.5)))
    im = ax.imshow(data_norm, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(METRIC_COLS)))
    ax.set_xticklabels([m.upper() for m in METRIC_COLS], fontsize=9)
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels(sub.index.tolist(), fontsize=9)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                text_color = "white" if data_norm[i, j] > 0.6 else "black"
                ax.text(j, i, f"{v:.4f}", ha="center", va="center",
                        fontsize=8, color=text_color)

    ax.set_title("Модель × Тепловая карта метрики")
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Нормализованная метрика (0 = худшая, 1 = лучшая)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Chart 4: NDCG vs Recall scatter ──────────────────────────────────────────

def plot_ndcg_vs_recall(df: pd.DataFrame, out_path: str) -> None:
    # Exclude _als200 variants to avoid clutter
    sub = df[~df["model_key"].str.endswith("_als200", na=False)]
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, (model, row) in enumerate(sub.iterrows()):
        x = row["recall@10"]
        y = row["ndcg@10"]
        if np.isnan(x) or np.isnan(y):
            continue
        color = COLORS[i % len(COLORS)]
        ax.scatter(x, y, s=80, color=color, zorder=3)
        ax.annotate(model, (x, y), textcoords="offset points", xytext=(5, 3),
                    fontsize=7, color=color)

    ax.set_xlabel("Recall@10")
    ax.set_ylabel("NDCG@10")
    ax.set_title("NDCG@10 vs Recall@10 per Model")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Chart 5: Boosting pool comparison ────────────────────────────────────────

def plot_boosting_comparison(df: pd.DataFrame, out_path: str) -> None:
    """Bar chart comparing top-50k vs ALS-200 scoring pool for both boosting variants."""
    keys_base    = ["boosting",         "boosting_als200"]
    keys_content = ["boosting_content", "boosting_content_als200"]
    all_keys_labels = {
        "boosting":                "LightGBM\n(collab)",
        "boosting_als200":         "LightGBM\n(collab, ALS-200)",
        "boosting_content":        "LightGBM\n+ Content",
        "boosting_content_als200": "LightGBM\n+ Content, ALS-200",
    }

    # Build sub-df
    present_labels = [MODEL_LABELS.get(k, k) for k in all_keys_labels if MODEL_LABELS.get(k, k) in df.index]
    if len(present_labels) < 2:
        print("Not enough boosting variants in metrics.json — skipping boosting comparison.")
        return

    sub = df[df.index.isin(present_labels)]
    # Reorder: base-50k, base-200, content-50k, content-200
    order = [MODEL_LABELS.get(k, k) for k in all_keys_labels if MODEL_LABELS.get(k, k) in df.index]
    sub = sub.reindex([o for o in order if o in sub.index])

    x      = np.arange(len(sub))
    width  = 0.25
    colors = ["#4C72B0", "#DD8452", "#55A868"]

    fig, ax = plt.subplots(figsize=(max(8, len(sub) * 2), 5))
    for i, (metric, color) in enumerate(zip(METRIC_COLS, colors)):
        vals = sub[metric].tolist()
        bars = ax.bar(x + i * width, vals, width, label=metric.upper(), color=color, alpha=0.85)
        for bar in bars:
            h = bar.get_height()
            if not np.isnan(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0003, f"{h:.4f}",
                        ha="center", va="bottom", fontsize=7.5)

    # Separator between base and content variants
    mid = len([k for k in keys_base if MODEL_LABELS.get(k, k) in df.index])
    if 0 < mid < len(sub):
        ax.axvline(mid - 0.5 + width, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    ax.set_xticks(x + width)
    ax.set_xticklabels(sub.index.tolist(), rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("Score")
    ax.set_title("LightGBM: Сравнение пулов кандидатов\n"
                 "(топ-50к, как на всех моделях  |  топ-200 по ALS )")
    ax.legend()
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Chart 6: Fusion alpha sweep ───────────────────────────────────────────────

def plot_fusion_alpha(raw: dict, k: int, out_path: str) -> None:
    """Line plot of NDCG@k vs fusion mixing coefficient α."""
    fusion = raw.get("fusion")
    if not fusion or "alpha_sweep" not in fusion:
        print("No fusion alpha_sweep data — skipping fusion_alpha plot.")
        return

    sweep    = fusion["alpha_sweep"]
    alphas   = sweep["alphas"]
    ndcg     = sweep["ndcg"]
    recall   = sweep["recall"]
    prec     = sweep["precision"]
    best_a   = fusion.get("best_alpha")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(alphas, ndcg,   "-o", color="#4C72B0", label=f"NDCG@{k}",      markersize=5, linewidth=2)
    ax.plot(alphas, prec,   "-s", color="#DD8452", label=f"Precision@{k}",  markersize=4, linewidth=1.5, alpha=0.8)
    ax.plot(alphas, recall, "-^", color="#55A868", label=f"Recall@{k}",     markersize=4, linewidth=1.5, alpha=0.8)

    if best_a is not None:
        best_ndcg = ndcg[np.argmin(np.abs(np.array(alphas) - best_a))]
        ax.axvline(best_a, color="red", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"best α={best_a:.2f}")
        ax.scatter([best_a], [best_ndcg], color="red", s=80, zorder=5)

    ax.set_xlabel("α  (weight of Content KNN;  1−α = weight of ALS)")
    ax.set_ylabel("Score")
    ax.set_title("Score Fusion: ALS + Content KNN\n NDCG@10 vs α  (best α applied to val)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Chart 7: Content KNN slice sweep ─────────────────────────────────────────

def plot_content_knn_slices(raw: dict, k: int, out_path: str) -> None:
    """Line plot of NDCG@k vs number of embedding dimensions used."""
    slices = raw.get("content_knn_slices")
    if not slices or "slice_sweep" not in slices:
        print("No content_knn_slices data — skipping slices plot.")
        return

    sweep      = slices["slice_sweep"]
    dims       = sweep["dims"]
    ndcg       = sweep["ndcg"]
    recall     = sweep["recall"]
    prec       = sweep["precision"]
    best_d     = slices.get("best_dims")

    # Also load full Content KNN result if available for reference
    cknn_full = raw.get("content_knn", {}).get(f"ndcg@{k}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(dims, ndcg,   "-o", color="#4C72B0", label=f"NDCG@{k}",      markersize=6, linewidth=2)
    ax.plot(dims, prec,   "-s", color="#DD8452", label=f"Precision@{k}",  markersize=5, linewidth=1.5, alpha=0.8)
    ax.plot(dims, recall, "-^", color="#55A868", label=f"Recall@{k}",     markersize=5, linewidth=1.5, alpha=0.8)

    if best_d is not None:
        best_ndcg = ndcg[dims.index(best_d)] if best_d in dims else None
        if best_ndcg is not None:
            ax.axvline(best_d, color="red", linestyle="--", linewidth=1, alpha=0.7,
                       label=f"best dims={best_d}")
            ax.scatter([best_d], [best_ndcg], color="red", s=80, zorder=5)

    if cknn_full is not None and not np.isnan(cknn_full):
        ax.axhline(cknn_full, color="#8172B2", linestyle=":", linewidth=1.5,
                   label=f"Content KNN (full 64-dim) NDCG={cknn_full:.4f}")

    ax.set_xlabel("Префиксный размер эмбеддинга (первые N измерений)")
    ax.set_ylabel("Score")
    ax.set_title("Content KNN: Качество vs Размерность эмбеддинга\n"
                 f"(weighting={slices.get('cknn_params', {}).get('weighting', '?')}, "
                 f"n_history={slices.get('cknn_params', {}).get('n_history', '?')})")
    ax.set_xticks(dims)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--k",           type=int, default=10)
    args = parser.parse_args()

    rd = Path(args.results_dir)
    metrics_path = rd / "metrics.json"
    if not metrics_path.exists():
        print(f"No metrics file at {metrics_path}. Run training scripts first.")
        raise SystemExit(1)

    df  = load_results(str(metrics_path))
    raw = load_raw(str(metrics_path))

    # Attach model_key column for filtering
    with open(metrics_path) as f:
        raw_data = json.load(f)
    key_map = {MODEL_LABELS.get(k, k): k for k in raw_data}
    df["model_key"] = df.index.map(key_map)

    print_table(df)
    df[METRIC_COLS].to_csv(rd / "comparison.csv")
    print(f"Saved: {rd / 'comparison.csv'}")

    # 1. Main comparison (primary models only)
    plot_comparison(df, str(rd / "comparison.png"))

    # 2. Optuna convergence
    trials_by_model = load_optuna_trials(str(metrics_path))
    plot_optuna_convergence(trials_by_model, str(rd / "optuna_convergence.png"))

    # 3. Metric heatmap
    plot_metric_heatmap(df, str(rd / "metric_heatmap.png"))

    # 4. NDCG vs Recall scatter
    plot_ndcg_vs_recall(df, str(rd / "ndcg_vs_recall.png"))

    # 5. LightGBM pool comparison
    plot_boosting_comparison(df, str(rd / "boosting_comparison.png"))

    # 6. Fusion alpha sweep
    plot_fusion_alpha(raw, args.k, str(rd / "fusion_alpha.png"))

    # 7. Content KNN embedding slices
    plot_content_knn_slices(raw, args.k, str(rd / "content_knn_slices.png"))

    print("\nAll charts saved to", rd)
