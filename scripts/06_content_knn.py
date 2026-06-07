"""
Content KNN: recommend items based on weighted average of content embeddings (VK) for
items the user interacted with.

Hyperparameters (Optuna search):
  - weighting: "uniform" | "recency" | "timespent"   (how to weight history items)
  - similarity: "cosine" | "dot"                       (scoring function)
  - n_history:  5 | 10 | 20 | None (all)              (how many recent items to use)

Evaluation uses the unified definition: like | share | bookmark | timespent_ratio > 0.7.

Usage:
    uv run python scripts/06_content_knn.py [--n-trials N] [--feedback-type TYPE]
"""
import argparse
from pathlib import Path

import numpy as np
import optuna
import scipy.sparse as sp
from optuna.samplers import TPESampler

from src.data import load_splits, make_eval_dict, positive_mask
from src.models import build_user_content_profiles
from src.utils import (
    df_to_dict, evaluate_model_factors, get_logger, get_popular_items, save_metrics,
)

MODEL_NAME = "content_knn"
log = get_logger(MODEL_NAME)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_vk_dense(cache_dir: str, n_items: int) -> np.ndarray:
    """Load VK embedding matrix as dense (n_items, emb_dim) float32 array."""
    feat_path = Path(cache_dir) / "features_vk_emb.npz"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Missing {feat_path}. Run: uv run python scripts/04_embeddings.py"
        )
    mat = sp.load_npz(str(feat_path))
    # features_vk_emb.npz may be (n_items, 64) sparse — convert to dense
    return mat.toarray().astype(np.float32)


def knn_trial(
    trial: optuna.Trial,
    train_df,
    item_emb: np.ndarray,
    n_users: int,
    val_dict: dict,
    train_dict: dict,
    candidates: np.ndarray | None,
    k: int,
) -> float:
    weighting = trial.suggest_categorical("weighting", ["uniform", "recency", "timespent"])
    similarity = trial.suggest_categorical("similarity", ["cosine", "dot"])
    n_history  = trial.suggest_categorical("n_history", [5, 10, 20, None])

    user_profiles = build_user_content_profiles(
        train_df, item_emb, n_users, weighting=weighting, n_history=n_history,
    )
    item_factors = item_emb.copy()

    if similarity == "cosine":
        # L2-normalise both sides so dot product == cosine
        u_norms = np.linalg.norm(user_profiles, axis=1, keepdims=True).clip(1e-9)
        i_norms = np.linalg.norm(item_factors,  axis=1, keepdims=True).clip(1e-9)
        user_profiles = user_profiles / u_norms
        item_factors  = item_factors  / i_norms

    return evaluate_model_factors(
        user_profiles, item_factors,
        val_dict, train_dict, k=k, candidate_items=candidates,
    )[f"ndcg@{k}"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Content KNN recommender")
    parser.add_argument("--cache-dir",     type=str, default="data")
    parser.add_argument("--results-dir",   type=str, default="results")
    parser.add_argument("--feedback-type", type=str, default="any",
                        choices=["any", "social", "like", "bookmark", "share", "timespent_70"])
    parser.add_argument("--n-trials",      type=int, default=12,
                        help="Number of Optuna trials (max combos = 3 * 2 * 4 = 24)")
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--n-candidates",  type=int, default=50000)
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    results_path = Path(args.results_dir) / "metrics.json"

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)
    log.info("Data: %d users, %d items  |  feedback_type=%s", n_users, n_items, args.feedback_type)

    item_emb = load_vk_dense(args.cache_dir, n_items)
    log.info("VK embeddings: shape=%s  covered items (non-zero): %d / %d",
             item_emb.shape,
             int((np.linalg.norm(item_emb, axis=1) > 0).sum()),
             n_items)

    train_filtered = train_df[positive_mask(train_df, args.feedback_type)]
    val_dict   = make_eval_dict(val_df)
    test_dict  = make_eval_dict(test_df)
    train_dict = df_to_dict(train_filtered, "user_id", "item_id")

    log.info("Train positives: %d  |  Val users: %d  |  Test users: %d",
             len(train_filtered), len(val_dict), len(test_dict))

    candidates = None
    if args.n_candidates and args.n_candidates < n_items:
        candidates = get_popular_items(train_dict, args.n_candidates)
        log.info("Using top-%d popular item candidates", len(candidates))

    # ── Optuna search ──────────────────────────────────────────────────────
    log.info("%s: starting %d-trial Optuna search …", MODEL_NAME, args.n_trials)
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))

    def _cb(study, trial):
        log.info("trial %2d: %s  val_ndcg@%d=%.4f  [best=%.4f]",
                 trial.number, trial.params, args.k,
                 trial.value or float("nan"), study.best_value)

    study.optimize(
        lambda t: knn_trial(
            t, train_filtered, item_emb, n_users, val_dict, train_dict, candidates, args.k
        ),
        n_trials=args.n_trials, callbacks=[_cb],
    )
    best = study.best_params
    log.info("Best %s: %s  val_ndcg@%d=%.4f", MODEL_NAME, best, args.k, study.best_value)

    for i, t in enumerate(study.trials):
        log.info("  trial %2d: %s  val_ndcg@%d=%.4f",
                 i, t.params, args.k, t.value if t.value else float("nan"))

    # ── Final model ────────────────────────────────────────────────────────
    log.info("%s: building final profiles with best params …", MODEL_NAME)
    user_profiles = build_user_content_profiles(
        train_filtered, item_emb, n_users,
        weighting=best["weighting"], n_history=best["n_history"],
    )
    item_factors = item_emb.copy()

    if best["similarity"] == "cosine":
        u_norms       = np.linalg.norm(user_profiles, axis=1, keepdims=True).clip(1e-9)
        i_norms       = np.linalg.norm(item_factors,  axis=1, keepdims=True).clip(1e-9)
        user_profiles = user_profiles / u_norms
        item_factors  = item_factors  / i_norms

    # Coverage stats
    covered = (np.linalg.norm(user_profiles, axis=1) > 0).sum()
    log.info("User profile coverage: %d / %d (%.1f%%)",
             covered, n_users, 100 * covered / n_users)

    test_metrics = evaluate_model_factors(
        user_profiles, item_factors,
        test_dict, train_dict, k=args.k, candidate_items=candidates,
    )
    test_metrics["best_params"]         = best
    test_metrics[f"val_ndcg@{args.k}"] = study.best_value
    test_metrics["feedback_type"]       = args.feedback_type
    test_metrics["optuna_trials"]       = [
        {"trial": t.number, "value": t.value, "params": t.params}
        for t in study.trials
    ]
    log.info("%s test: ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
             MODEL_NAME, args.k, test_metrics[f"ndcg@{args.k}"],
             args.k, test_metrics[f"precision@{args.k}"],
             args.k, test_metrics[f"recall@{args.k}"])

    save_metrics({MODEL_NAME: test_metrics}, results_path)
    print(f"{MODEL_NAME} done. test_ndcg@{args.k}={test_metrics[f'ndcg@{args.k}']:.4f}")
