"""
Content KNN — embedding slice analysis.

Evaluates Content KNN quality when only the first N dimensions of the
64-dim VK embedding are used, for N in SLICE_DIMS.

Uses best hyperparameters from metrics.json (content_knn key), falling back
to sensible defaults if not found.

Outputs:
  results/metrics.json  ← adds key "content_knn_slices" with nested slice_sweep

Usage:
    uv run python scripts/10_content_knn_slices.py [--k 10]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from src.data import load_splits, make_eval_dict, positive_mask
from src.models import build_user_content_profiles
from src.utils import (
    df_to_dict, evaluate_model_factors, get_logger,
    get_popular_items, save_metrics,
)

MODEL_NAME  = "content_knn_slices"
SLICE_DIMS  = [4, 8, 16, 32, 48, 64]
log = get_logger(MODEL_NAME)


def _load_best_cknn_params(metrics_path: Path) -> dict:
    defaults = {"weighting": "recency", "n_history": 10, "similarity": "cosine"}
    if metrics_path.exists():
        with open(metrics_path) as f:
            data = json.load(f)
        if "content_knn" in data and "best_params" in data["content_knn"]:
            p = data["content_knn"]["best_params"]
            log.info("Loaded best Content KNN params: %s", p)
            return p
    log.info("No saved Content KNN params — using defaults: %s", defaults)
    return defaults


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Content KNN embedding slice analysis")
    parser.add_argument("--cache-dir",     type=str, default="data")
    parser.add_argument("--results-dir",   type=str, default="results")
    parser.add_argument("--feedback-type", type=str, default="any",
                        choices=["any", "social", "like", "bookmark", "share", "timespent_70"])
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--n-candidates",  type=int, default=50000)
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    results_path = Path(args.results_dir) / "metrics.json"

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)
    log.info("Data: %d users, %d items", n_users, n_items)

    train_filtered = train_df[positive_mask(train_df, args.feedback_type)]
    val_dict   = make_eval_dict(val_df)
    test_dict  = make_eval_dict(test_df)
    train_dict = df_to_dict(train_filtered, "user_id", "item_id")

    candidates = get_popular_items(train_dict, min(args.n_candidates, n_items))
    log.info("Candidates: %d  |  Test users: %d", len(candidates), len(test_dict))

    # ── Load full embeddings ──────────────────────────────────────────────────
    feat_path = Path(args.cache_dir) / "features_vk_emb.npz"
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}. Run scripts/04_embeddings.py")
    item_emb_full = sp.load_npz(str(feat_path)).toarray().astype(np.float32)
    emb_dim = item_emb_full.shape[1]
    log.info("VK embeddings: shape=%s", item_emb_full.shape)

    # Filter SLICE_DIMS to those that don't exceed emb_dim
    slice_dims = [d for d in SLICE_DIMS if d <= emb_dim]

    # ── Load best Content KNN params ─────────────────────────────────────────
    params     = _load_best_cknn_params(results_path)
    weighting  = params.get("weighting", "recency")
    n_history  = params.get("n_history", 10)
    similarity = params.get("similarity", "cosine")

    # ── Sweep ─────────────────────────────────────────────────────────────────
    sweep_results = []
    for dims in slice_dims:
        log.info("── Slice dims=%d/%d ──", dims, emb_dim)
        item_emb = item_emb_full[:, :dims].copy()

        user_profiles = build_user_content_profiles(
            train_filtered, item_emb, n_users,
            weighting=weighting, n_history=n_history,
        )
        item_factors = item_emb.copy()

        if similarity == "cosine":
            u_norms = np.linalg.norm(user_profiles, axis=1, keepdims=True).clip(1e-9)
            i_norms = np.linalg.norm(item_factors,  axis=1, keepdims=True).clip(1e-9)
            user_profiles = user_profiles / u_norms
            item_factors  = item_factors  / i_norms

        metrics = evaluate_model_factors(
            user_profiles, item_factors,
            test_dict, train_dict,
            k=args.k, candidate_items=candidates,
        )
        log.info("  dims=%2d  ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
                 dims, args.k, metrics[f"ndcg@{args.k}"],
                 args.k, metrics[f"precision@{args.k}"],
                 args.k, metrics[f"recall@{args.k}"])
        sweep_results.append({"dims": dims, **metrics})

    # ── Best slice ────────────────────────────────────────────────────────────
    best = max(sweep_results, key=lambda x: x[f"ndcg@{args.k}"])
    log.info("Best slice: dims=%d  ndcg@%d=%.4f", best["dims"], args.k, best[f"ndcg@{args.k}"])

    output = {
        f"ndcg@{args.k}":      best[f"ndcg@{args.k}"],
        f"precision@{args.k}": best[f"precision@{args.k}"],
        f"recall@{args.k}":    best[f"recall@{args.k}"],
        "best_dims":           best["dims"],
        "feedback_type":       args.feedback_type,
        "cknn_params":         {"weighting": weighting, "n_history": n_history,
                                "similarity": similarity},
        "slice_sweep": {
            "dims":      [r["dims"]                 for r in sweep_results],
            "ndcg":      [r[f"ndcg@{args.k}"]      for r in sweep_results],
            "precision": [r[f"precision@{args.k}"] for r in sweep_results],
            "recall":    [r[f"recall@{args.k}"]    for r in sweep_results],
        },
    }
    save_metrics({MODEL_NAME: output}, results_path)
    print(f"{MODEL_NAME} done.  best_dims={best['dims']}  "
          f"ndcg@{args.k}={best[f'ndcg@{args.k}']:.4f}")
