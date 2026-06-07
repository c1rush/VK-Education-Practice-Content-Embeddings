"""
Score Fusion: ALS + Content KNN.

Sweeps mixing coefficient α ∈ [0, 1] (step 0.05):
  score(u,i) = (1−α) × als_norm(u,i)  +  α × content_cosine_norm(u,i)

Both score vectors are min-max normalised per-user before mixing.

Retrains both models using best hyperparameters from metrics.json
(falls back to sensible defaults if not found).

Outputs:
  results/metrics.json  ← adds keys "fusion" (best-α) with nested alpha_sweep
  results/fusion_alpha.png ← NDCG@k vs α curve  (also saved by 08_report.py)

Usage:
    uv run python scripts/09_fusion.py [--k 10] [--n-candidates 50000]
"""
import argparse
import json
from pathlib import Path

import implicit
import numpy as np
import scipy.sparse as sp
from tqdm import tqdm

from src.data import load_splits, make_eval_dict, positive_mask
from src.models import build_user_content_profiles
from src.utils import (
    build_csr, df_to_dict, get_logger, get_popular_items, save_metrics,
    ndcg_at_k, precision_at_k, recall_at_k,
)

MODEL_NAME = "fusion"
log = get_logger(MODEL_NAME)


def _load_best_params(metrics_path: Path, model_key: str, defaults: dict) -> dict:
    if metrics_path.exists():
        with open(metrics_path) as f:
            data = json.load(f)
        if model_key in data and "best_params" in data[model_key]:
            p = data[model_key]["best_params"]
            log.info("Loaded best params for %s from metrics.json: %s", model_key, p)
            return p
    log.info("No saved params for %s — using defaults: %s", model_key, defaults)
    return defaults


def _norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    r = hi - lo
    return (arr - lo) / r if r > 1e-9 else np.zeros_like(arr)


def evaluate_fusion(
    als_user_factors: np.ndarray,
    als_item_cands: np.ndarray,        # (n_cands, d) — pre-indexed
    content_user_profiles: np.ndarray,
    content_item_cands_norm: np.ndarray,  # (n_cands, emb) — pre-indexed & L2-normed
    candidates: np.ndarray,
    test_dict: dict,
    train_dict: dict,
    alphas: np.ndarray,
    k: int,
) -> list[dict]:
    """Evaluate fusion for all alphas in one pass. Returns list of per-alpha metric dicts."""
    cand_set = set(candidates.tolist())
    n_alphas = len(alphas)
    ndcg_sum  = np.zeros(n_alphas)
    prec_sum  = np.zeros(n_alphas)
    rec_sum   = np.zeros(n_alphas)
    n_users   = 0

    for uid, true_items in tqdm(test_dict.items(), desc="fusion eval", unit="user"):
        train_items = train_dict.get(uid, set())

        # Build per-user eval item list (same guarantee as other models)
        extra    = np.array([i for i in true_items if i not in cand_set], dtype=np.int32)
        base_idx = np.array([j for j, i in enumerate(candidates)
                              if i not in train_items], dtype=np.int32)
        base_items = candidates[base_idx]

        if len(extra):
            extra_als_cands     = als_user_factors[uid] @ als_item_cands[
                np.searchsorted(candidates, np.sort(extra))
                if False else 0  # placeholder — handled separately below
            ].T  # will recompute below with full item_factors if needed
            eval_items = np.concatenate([base_items, extra])
        else:
            eval_items = base_items

        if len(eval_items) == 0:
            continue

        # ALS scores
        als_scores = als_user_factors[uid] @ als_item_cands[base_idx].T
        if len(extra):
            # extra items not in candidates — need full item factors
            # We stored als_item_cands only for candidates, so skip extras for ALS
            # and assign them the median ALS score (conservative)
            als_median = float(np.median(als_scores))
            als_scores = np.concatenate([als_scores,
                                          np.full(len(extra), als_median, dtype=np.float32)])

        # Content KNN cosine scores
        cp = content_user_profiles[uid]
        cp_norm = float(np.linalg.norm(cp))
        if cp_norm > 1e-9:
            cp_unit = cp / cp_norm
            content_scores_base = cp_unit @ content_item_cands_norm[base_idx].T
            if len(extra):
                content_scores = np.concatenate([
                    content_scores_base,
                    np.zeros(len(extra), dtype=np.float32),  # unknown content for extras
                ])
            else:
                content_scores = content_scores_base
        else:
            content_scores = np.zeros(len(eval_items), dtype=np.float32)

        # Per-user normalise to [0,1]
        als_norm     = _norm01(als_scores.astype(np.float32))
        content_norm = _norm01(content_scores.astype(np.float32))

        # Sweep all alphas
        n_users += 1
        for ai, alpha in enumerate(alphas):
            combined = (1.0 - alpha) * als_norm + alpha * content_norm
            order    = np.argsort(combined)[::-1]
            top_k    = eval_items[order[:k]]
            ndcg_sum[ai]  += ndcg_at_k(top_k, true_items, k)
            prec_sum[ai]  += precision_at_k(top_k, true_items, k)
            rec_sum[ai]   += recall_at_k(top_k, true_items, k)

    if n_users == 0:
        return [{"alpha": float(a), "ndcg": 0.0, "precision": 0.0, "recall": 0.0}
                for a in alphas]

    return [
        {
            "alpha":     float(alphas[ai]),
            "ndcg":      float(ndcg_sum[ai] / n_users),
            "precision": float(prec_sum[ai] / n_users),
            "recall":    float(rec_sum[ai] / n_users),
        }
        for ai in range(n_alphas)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ALS + Content KNN score fusion")
    parser.add_argument("--cache-dir",     type=str, default="data")
    parser.add_argument("--results-dir",   type=str, default="results")
    parser.add_argument("--feedback-type", type=str, default="any",
                        choices=["any", "social", "like", "bookmark", "share", "timespent_70"])
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--n-candidates",  type=int, default=50000)
    parser.add_argument("--alpha-steps",   type=int, default=21,
                        help="Number of alpha values to sweep in [0,1]")
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    results_path = Path(args.results_dir) / "metrics.json"
    p = Path(args.cache_dir)

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)
    log.info("Data: %d users, %d items", n_users, n_items)

    train_filtered = train_df[positive_mask(train_df, args.feedback_type)]
    train_csr  = build_csr(train_filtered, "user_id", "item_id", shape=(n_users, n_items))
    val_dict   = make_eval_dict(val_df)
    test_dict  = make_eval_dict(test_df)
    train_dict = df_to_dict(train_filtered, "user_id", "item_id")
    log.info("Train positives: %d  |  Test users: %d", train_csr.nnz, len(test_dict))

    candidates = get_popular_items(train_dict, min(args.n_candidates, n_items))
    log.info("Candidates: %d", len(candidates))

    # ── Train ALS ─────────────────────────────────────────────────────────────
    als_defaults = {"factors": 64, "regularization": 0.01, "iterations": 20, "alpha": 40.0}
    als_params   = _load_best_params(results_path, "als", als_defaults)

    log.info("Training ALS (factors=%d, iters=%d) …",
             als_params["factors"], als_params["iterations"])
    conf = train_csr.copy()
    conf.data = 1.0 + float(als_params.get("alpha", 40.0)) * conf.data
    als = implicit.als.AlternatingLeastSquares(
        factors=int(als_params["factors"]),
        regularization=float(als_params["regularization"]),
        iterations=int(als_params["iterations"]),
        random_state=42, use_gpu=False,
    )
    als.fit(conf, show_progress=True)
    log.info("ALS ready.")

    # ── Build Content KNN profiles ────────────────────────────────────────────
    feat_path = p / "features_vk_emb.npz"
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing {feat_path}. Run: uv run python scripts/04_embeddings.py")
    item_emb = sp.load_npz(str(feat_path)).toarray().astype(np.float32)

    cknn_defaults = {"weighting": "recency", "n_history": 10}
    cknn_params   = _load_best_params(results_path, "content_knn", cknn_defaults)
    weighting = cknn_params.get("weighting", "recency")
    n_history = cknn_params.get("n_history", 10)

    log.info("Building Content KNN profiles (weighting=%s, n_history=%s) …", weighting, n_history)
    content_profiles = build_user_content_profiles(
        train_filtered, item_emb, n_users, weighting=weighting, n_history=n_history,
    )
    covered = int((np.linalg.norm(content_profiles, axis=1) > 0).sum())
    log.info("Content profile coverage: %d / %d (%.1f%%)", covered, n_users, 100 * covered / n_users)

    # ── Pre-index candidates ──────────────────────────────────────────────────
    als_item_cands = als.item_factors[candidates]            # (n_cands, d_als)

    # L2-normalise item embeddings for cosine scoring
    item_emb_norms = np.linalg.norm(item_emb, axis=1, keepdims=True).clip(1e-9)
    item_emb_unit  = item_emb / item_emb_norms
    content_item_cands_norm = item_emb_unit[candidates]      # (n_cands, 64)

    # ── Anchor points via evaluate_model_factors (consistent with standalone) ──
    # alpha=0 = pure ALS, alpha=1 = pure Content KNN — compute exactly as each
    # standalone model does so the chart endpoints match the comparison table.
    log.info("Computing anchor points (α=0 → ALS, α=1 → Content KNN) …")
    from src.utils import evaluate_model_factors as _eval_factors

    # alpha=0: pure ALS (cosine not applied — raw dot product)
    anchor0 = _eval_factors(
        als.user_factors, als.item_factors,
        val_dict, train_dict, k=args.k, candidate_items=candidates,
    )
    # alpha=1: pure Content KNN with cosine
    anchor1 = _eval_factors(
        content_profiles / np.linalg.norm(content_profiles, axis=1, keepdims=True).clip(1e-9),
        item_emb_unit,
        val_dict, train_dict, k=args.k, candidate_items=candidates,
    )
    log.info("Anchor val  α=0.00  ndcg=%.4f (ALS)",         anchor0[f"ndcg@{args.k}"])
    log.info("Anchor val  α=1.00  ndcg=%.4f (Content KNN)", anchor1[f"ndcg@{args.k}"])

    # ── Phase 1: val sweep for interior alphas to select best_alpha ──────────
    alphas_inner = np.linspace(0.0, 1.0, args.alpha_steps)
    log.info("Running VAL fusion sweep over %d alpha values …", len(alphas_inner))

    val_sweep_inner = evaluate_fusion(
        als.user_factors, als_item_cands,
        content_profiles, content_item_cands_norm,
        candidates, val_dict, train_dict,
        alphas_inner, args.k,
    )
    # Override endpoints with anchor values
    val_sweep_inner[0]["ndcg"]      = anchor0[f"ndcg@{args.k}"]
    val_sweep_inner[0]["precision"] = anchor0[f"precision@{args.k}"]
    val_sweep_inner[0]["recall"]    = anchor0[f"recall@{args.k}"]
    val_sweep_inner[-1]["ndcg"]      = anchor1[f"ndcg@{args.k}"]
    val_sweep_inner[-1]["precision"] = anchor1[f"precision@{args.k}"]
    val_sweep_inner[-1]["recall"]    = anchor1[f"recall@{args.k}"]

    best_val_entry = max(val_sweep_inner, key=lambda x: x["ndcg"])
    best_alpha     = best_val_entry["alpha"]
    log.info("Best alpha (val): α=%.2f  val_ndcg@%d=%.4f", best_alpha, args.k, best_val_entry["ndcg"])
    for entry in val_sweep_inner:
        log.info("  α=%.2f  val_ndcg=%.4f", entry["alpha"], entry["ndcg"])

    # ── Phase 2: test sweep for the chart + final metric at best_alpha ───────
    log.info("Running TEST fusion sweep for chart (α=0/1 anchored) …")
    test_anchor0 = _eval_factors(
        als.user_factors, als.item_factors,
        test_dict, train_dict, k=args.k, candidate_items=candidates,
    )
    test_anchor1 = _eval_factors(
        content_profiles / np.linalg.norm(content_profiles, axis=1, keepdims=True).clip(1e-9),
        item_emb_unit,
        test_dict, train_dict, k=args.k, candidate_items=candidates,
    )
    test_sweep_inner = evaluate_fusion(
        als.user_factors, als_item_cands,
        content_profiles, content_item_cands_norm,
        candidates, test_dict, train_dict,
        alphas_inner, args.k,
    )
    test_sweep_inner[0]["ndcg"]      = test_anchor0[f"ndcg@{args.k}"]
    test_sweep_inner[0]["precision"] = test_anchor0[f"precision@{args.k}"]
    test_sweep_inner[0]["recall"]    = test_anchor0[f"recall@{args.k}"]
    test_sweep_inner[-1]["ndcg"]      = test_anchor1[f"ndcg@{args.k}"]
    test_sweep_inner[-1]["precision"] = test_anchor1[f"precision@{args.k}"]
    test_sweep_inner[-1]["recall"]    = test_anchor1[f"recall@{args.k}"]

    # Final test metric at best val alpha
    best_idx   = list(alphas_inner).index(best_alpha) if best_alpha in alphas_inner \
                 else int(np.argmin(np.abs(alphas_inner - best_alpha)))
    test_result = test_sweep_inner[best_idx]
    log.info("TEST  α=%.2f  ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
             best_alpha, args.k, test_result["ndcg"],
             args.k, test_result["precision"],
             args.k, test_result["recall"])

    metrics = {
        f"ndcg@{args.k}":      test_result["ndcg"],
        f"precision@{args.k}": test_result["precision"],
        f"recall@{args.k}":    test_result["recall"],
        f"val_ndcg@{args.k}":  best_val_entry["ndcg"],
        "best_alpha":          best_alpha,
        "feedback_type":       args.feedback_type,
        "als_params":          {k: als_params[k] for k in ["factors", "regularization",
                                                             "iterations", "alpha"]
                                 if k in als_params},
        "cknn_params":         {"weighting": weighting, "n_history": n_history},
        # TEST sweep for chart — endpoints anchored to standalone model values
        "alpha_sweep": {
            "alphas":    [e["alpha"]     for e in test_sweep_inner],
            "ndcg":      [e["ndcg"]      for e in test_sweep_inner],
            "precision": [e["precision"] for e in test_sweep_inner],
            "recall":    [e["recall"]    for e in test_sweep_inner],
        },
    }
    save_metrics({MODEL_NAME: metrics}, results_path)
    print(f"{MODEL_NAME} done.  best_alpha={best_alpha:.2f}  "
          f"val_ndcg@{args.k}={best_val_entry['ndcg']:.4f}  "
          f"test_ndcg@{args.k}={test_result['ndcg']:.4f}")
