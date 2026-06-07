"""Train LightFM variants with different content features using Optuna."""
import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import scipy.sparse as sp
from lightfm import LightFM

from src.data import load_splits
from src.utils import build_csr, df_to_dict, evaluate_model_factors, get_popular_items, get_logger

log = get_logger("05_hybrid")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_lightfm_factors(model: LightFM, item_features, user_features):
    """Extract augmented (user_factors, item_factors) that include biases."""
    item_biases, item_embeddings = model.get_item_representations(features=item_features)
    user_biases, user_embeddings = model.get_user_representations(features=user_features)
    n_items = item_embeddings.shape[0]
    n_users = user_embeddings.shape[0]
    # Augment so that matmul score = dot(u, i) + user_bias + item_bias
    item_factors = np.hstack([
        item_embeddings,
        item_biases.reshape(-1, 1),
        np.ones((n_items, 1), dtype=np.float32),
    ])
    user_factors = np.hstack([
        user_embeddings,
        np.ones((n_users, 1), dtype=np.float32),
        user_biases.reshape(-1, 1),
    ])
    return user_factors, item_factors


def build_lightfm_dataset(train_df, n_users, n_items):
    """Build (n_users, n_items) COO interaction matrix with value=1."""
    return build_csr(train_df, "user_id", "item_id", shape=(n_users, n_items)).tocoo()


def train_and_eval_lightfm(trial, train_coo, val_dict, train_dict, candidates,
                            item_features, user_features):
    no_components = trial.suggest_categorical("no_components", [32, 64, 128])
    item_alpha    = trial.suggest_float("item_alpha", 1e-6, 1e-2, log=True)
    user_alpha    = trial.suggest_float("user_alpha", 1e-6, 1e-2, log=True)
    epochs        = trial.suggest_categorical("epochs", [8, 10, 12])

    model = LightFM(
        no_components=no_components, loss="warp",
        item_alpha=item_alpha, user_alpha=user_alpha, random_state=42,
    )
    model.fit(train_coo, item_features=item_features, user_features=user_features,
              epochs=epochs, num_threads=4, verbose=True)
    uf, if_ = get_lightfm_factors(model, item_features, user_features)
    return evaluate_model_factors(uf, if_, val_dict, train_dict, k=10,
                                  candidate_items=candidates)["ndcg@10"]


def run_variant(name, train_coo, val_dict, test_dict, train_dict,
                n_users, n_items, item_features, user_features,
                candidates, n_trials, k) -> dict:
    log.info("=== LightFM variant: %s (%d trials) ===", name, n_trials)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(
        lambda t: train_and_eval_lightfm(
            t, train_coo, val_dict, train_dict, candidates, item_features, user_features),
        n_trials=n_trials,
    )
    best = study.best_params
    log.info("Best %s: %s  val_ndcg@10=%.4f", name, best, study.best_value)

    model = LightFM(
        no_components=best["no_components"], loss="warp",
        item_alpha=best["item_alpha"], user_alpha=best["user_alpha"], random_state=42,
    )
    model.fit(train_coo, item_features=item_features, user_features=user_features,
              epochs=best["epochs"], num_threads=4, verbose=True)
    uf, if_ = get_lightfm_factors(model, item_features, user_features)
    metrics = evaluate_model_factors(uf, if_, test_dict, train_dict, k=k,
                                     candidate_items=candidates)
    metrics["best_params"]  = best
    metrics["val_ndcg@10"] = study.best_value
    print(f"{name} test metrics: {metrics}")
    return metrics


def save_metrics(results: dict, results_path: Path) -> None:
    existing = {}
    if results_path.exists():
        with open(results_path) as f:
            existing = json.load(f)
    existing.update(results)
    with open(results_path, "w") as f:
        json.dump(existing, f, indent=2)
    log.info("Metrics saved to %s", results_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir",    type=str, default="data")
    parser.add_argument("--results-dir",  type=str, default="results")
    parser.add_argument("--n-trials",     type=int, default=10)
    parser.add_argument("--k",            type=int, default=10)
    parser.add_argument("--n-candidates", type=int, default=50000,
                        help="Evaluate against top-N popular items (0 = all)")
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    results_path = Path(args.results_dir) / "metrics.json"
    p = Path(args.cache_dir)

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)

    train_coo  = build_lightfm_dataset(train_df, n_users, n_items)
    val_dict   = df_to_dict(val_df,   "user_id", "item_id")
    test_dict  = df_to_dict(test_df,  "user_id", "item_id")
    train_dict = df_to_dict(train_df, "user_id", "item_id")

    candidates = None
    if args.n_candidates and args.n_candidates < n_items:
        candidates = get_popular_items(train_dict, args.n_candidates)
        log.info("Evaluating against top-%d popular items (of %d total)", len(candidates), n_items)

    # Load precomputed feature matrices
    item_meta = sp.load_npz(str(p / "features_item_meta.npz"))
    user_meta = sp.load_npz(str(p / "features_user_meta.npz"))
    vk_emb    = sp.load_npz(str(p / "features_vk_emb.npz"))
    all_item  = sp.load_npz(str(p / "features_all.npz"))

    common = dict(train_coo=train_coo, val_dict=val_dict, test_dict=test_dict,
                  train_dict=train_dict, n_users=n_users, n_items=n_items,
                  candidates=candidates, n_trials=args.n_trials, k=args.k)

    results = {}
    results["lightfm_cf"]        = run_variant("lightfm_cf",        item_features=None,     user_features=None,     **common)
    results["lightfm_item_meta"] = run_variant("lightfm_item_meta", item_features=item_meta, user_features=None,     **common)
    results["lightfm_user_meta"] = run_variant("lightfm_user_meta", item_features=None,     user_features=user_meta, **common)
    results["lightfm_vk_emb"]   = run_variant("lightfm_vk_emb",    item_features=vk_emb,   user_features=None,     **common)
    results["lightfm_all"]       = run_variant("lightfm_all",       item_features=all_item, user_features=user_meta, **common)

    save_metrics(results, results_path)
    print("All LightFM variants done.")
