"""
Train ALS (Alternating Least Squares) with Optuna hyperparameter search.

Feedback type controls which interactions count as positive during training.
Test/val evaluation always uses the unified definition: like | share | bookmark | timespent_ratio > 0.7.

Usage:
    uv run python scripts/03_als.py [--n-trials N] [--feedback-type TYPE] [--factors 64,128,256]
"""
import argparse
from pathlib import Path

import implicit
import numpy as np
import optuna
from optuna.samplers import TPESampler

from src.data import load_splits, make_eval_dict, positive_mask
from src.utils import (
    build_csr, df_to_dict, evaluate_model_factors, get_logger,
    get_popular_items, save_metrics,
)

log = get_logger("03_als")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _make_conf(csr, alpha: float):
    conf      = csr.copy()
    conf.data = 1.0 + alpha * conf.data
    return conf


def _eval(model, val_dict, train_dict, candidates, k):
    return evaluate_model_factors(
        model.user_factors, model.item_factors,
        val_dict, train_dict, k=k, candidate_items=candidates,
    )[f"ndcg@{k}"]


def als_trial(trial, train_csr, val_dict, train_dict, candidates, k):
    factors        = trial.suggest_categorical("factors",        [32, 64, 128, 256])
    regularization = trial.suggest_float("regularization",  5e-4, 2.0,  log=True)
    iterations     = trial.suggest_categorical("iterations",     [10, 15, 20, 30])
    alpha          = trial.suggest_float("alpha",           5.0, 200.0, log=True)

    model = implicit.als.AlternatingLeastSquares(
        factors=factors, regularization=regularization,
        iterations=iterations, random_state=42, use_gpu=False,
    )
    model.fit(_make_conf(train_csr, alpha), show_progress=False)
    return _eval(model, val_dict, train_dict, candidates, k)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ALS collaborative filtering")
    parser.add_argument("--cache-dir",     type=str, default="data")
    parser.add_argument("--results-dir",   type=str, default="results")
    parser.add_argument("--feedback-type", type=str, default="any",
                        choices=["any", "social", "like", "bookmark", "share", "timespent_70"],
                        help="Positive interaction definition for training matrix")
    parser.add_argument("--n-trials",      type=int, default=15)
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--n-candidates",  type=int, default=50000)
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    results_path = Path(args.results_dir) / "metrics.json"

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)
    log.info("Data: %d users, %d items  |  feedback_type=%s", n_users, n_items, args.feedback_type)

    train_filtered = train_df[positive_mask(train_df, args.feedback_type)]
    train_csr  = build_csr(train_filtered, "user_id", "item_id", shape=(n_users, n_items))
    val_dict   = make_eval_dict(val_df)
    test_dict  = make_eval_dict(test_df)
    train_dict = df_to_dict(train_filtered, "user_id", "item_id")

    log.info("Train positives: %d  |  Val users: %d  |  Test users: %d",
             train_csr.nnz, len(val_dict), len(test_dict))

    candidates = None
    if args.n_candidates and args.n_candidates < n_items:
        candidates = get_popular_items(train_dict, args.n_candidates)
        log.info("Using top-%d popular item candidates (of %d total)", len(candidates), n_items)

    # ── Optuna search ──────────────────────────────────────────────────────
    log.info("ALS: starting %d-trial Optuna search …", args.n_trials)
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))

    def _cb(study, trial):
        log.info("trial %2d: %s  val_ndcg@%d=%.4f  [best=%.4f]",
                 trial.number, trial.params, args.k,
                 trial.value or float("nan"), study.best_value)

    study.optimize(
        lambda t: als_trial(t, train_csr, val_dict, train_dict, candidates, args.k),
        n_trials=args.n_trials, callbacks=[_cb],
    )
    best = study.best_params
    log.info("Best ALS: %s  val_ndcg@%d=%.4f", best, args.k, study.best_value)

    for i, t in enumerate(study.trials):
        log.info("  trial %2d: %s  val_ndcg@%d=%.4f",
                 i, t.params, args.k, t.value if t.value else float("nan"))

    # ── Final model: train with per-iteration val logging via fit_callback ──
    log.info("ALS: retraining final model with verbose per-iteration output …")
    conf  = _make_conf(train_csr, best["alpha"])
    final = implicit.als.AlternatingLeastSquares(
        factors=best["factors"], regularization=best["regularization"],
        iterations=best["iterations"], random_state=42, use_gpu=False,
    )
    n_iters = best["iterations"]

    def _als_callback(iteration, elapsed, loss):
        vm = evaluate_model_factors(
            final.user_factors, final.item_factors,
            val_dict, train_dict, k=args.k,
            candidate_items=candidates, max_users=1000,
        )
        log.info("ALS  iter %2d/%d  loss=%.4f  val_ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
                 iteration, n_iters, loss if loss is not None else float("nan"),
                 args.k, vm[f"ndcg@{args.k}"],
                 args.k, vm[f"precision@{args.k}"], args.k, vm[f"recall@{args.k}"])

    final.fit(conf, show_progress=False, callback=_als_callback)

    # ── Test evaluation ────────────────────────────────────────────────────
    test_metrics = evaluate_model_factors(
        final.user_factors, final.item_factors,
        test_dict, train_dict, k=args.k, candidate_items=candidates,
    )
    test_metrics["best_params"]         = best
    test_metrics[f"val_ndcg@{args.k}"] = study.best_value
    test_metrics["feedback_type"]       = args.feedback_type
    test_metrics["optuna_trials"]       = [
        {"trial": t.number, "value": t.value, "params": t.params}
        for t in study.trials
    ]
    log.info("ALS test: ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
             args.k, test_metrics[f"ndcg@{args.k}"],
             args.k, test_metrics[f"precision@{args.k}"],
             args.k, test_metrics[f"recall@{args.k}"])

    save_metrics({"als": test_metrics}, results_path)
    print(f"ALS done. test_ndcg@{args.k}={test_metrics[f'ndcg@{args.k}']:.4f}")
