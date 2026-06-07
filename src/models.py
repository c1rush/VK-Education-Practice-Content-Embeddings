"""Shared model logic: LightFM helpers, Content KNN profile builder."""
import numpy as np
import optuna
from lightfm import LightFM
from optuna.samplers import TPESampler

from src.utils import evaluate_model_factors, get_logger

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ── LightFM ──────────────────────────────────────────────────────────────────

def get_lightfm_factors(
    model: LightFM,
    item_features,
    user_features,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract augmented (user_factors, item_factors) that include biases."""
    item_biases, item_embeddings = model.get_item_representations(features=item_features)
    user_biases, user_embeddings = model.get_user_representations(features=user_features)
    n_items = len(item_biases)
    n_users = len(user_biases)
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


def _lightfm_trial(
    trial: optuna.Trial,
    train_coo,
    val_dict: dict,
    train_dict: dict,
    candidates: np.ndarray | None,
    item_features,
    user_features,
    k: int,
) -> float:
    no_components = trial.suggest_categorical("no_components", [32, 64, 128])
    item_alpha    = trial.suggest_float("item_alpha", 1e-6, 1e-2, log=True)
    user_alpha    = trial.suggest_float("user_alpha", 1e-6, 1e-2, log=True)
    epochs        = trial.suggest_categorical("epochs", [5, 10, 15, 20])

    model = LightFM(
        no_components=no_components, loss="warp",
        item_alpha=item_alpha, user_alpha=user_alpha, random_state=42,
    )
    model.fit(
        train_coo, item_features=item_features, user_features=user_features,
        epochs=epochs, num_threads=4, verbose=False,
    )
    uf, if_ = get_lightfm_factors(model, item_features, user_features)
    return evaluate_model_factors(
        uf, if_, val_dict, train_dict, k=k, candidate_items=candidates
    )[f"ndcg@{k}"]


def lightfm_run(
    name: str,
    train_coo,
    val_dict: dict,
    test_dict: dict,
    train_dict: dict,
    item_features,
    user_features,
    candidates: np.ndarray | None,
    n_trials: int,
    k: int,
    log=None,
) -> dict:
    """
    Run Optuna hyperparameter search then retrain with verbose per-epoch logging.
    Returns metrics dict including optuna_trials history.
    """
    if log is None:
        log = get_logger(name)

    # ── Phase 1: Optuna ──
    log.info("=== %s: starting %d-trial Optuna search ===", name, n_trials)
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))

    def _cb(study, trial):
        log.info("trial %2d: %s  val_ndcg@%d=%.4f  [best=%.4f]",
                 trial.number, trial.params, k,
                 trial.value or float("nan"), study.best_value)

    study.optimize(
        lambda t: _lightfm_trial(
            t, train_coo, val_dict, train_dict, candidates, item_features, user_features, k
        ),
        n_trials=n_trials, callbacks=[_cb],
    )
    best = study.best_params
    log.info("Best %s params: %s  val_ndcg@%d=%.4f", name, best, k, study.best_value)

    # ── Phase 2: Final training with per-epoch val logging ──
    log.info("%s: retraining final model (%d epochs) with verbose output …", name, best["epochs"])
    model = LightFM(
        no_components=best["no_components"], loss="warp",
        item_alpha=best["item_alpha"], user_alpha=best["user_alpha"], random_state=42,
    )
    for epoch in range(best["epochs"]):
        model.fit_partial(
            train_coo, item_features=item_features, user_features=user_features,
            epochs=1, num_threads=4, verbose=False,
        )
        uf, if_ = get_lightfm_factors(model, item_features, user_features)
        vm = evaluate_model_factors(
            uf, if_, val_dict, train_dict, k=k,
            candidate_items=candidates, max_users=1000,
        )
        log.info("%s  epoch %2d/%d  val_ndcg@%d=%.4f  val_prec@%d=%.4f  val_rec@%d=%.4f",
                 name, epoch + 1, best["epochs"], k, vm[f"ndcg@{k}"],
                 k, vm[f"precision@{k}"], k, vm[f"recall@{k}"])

    # ── Phase 3: Final test evaluation ──
    test_metrics = evaluate_model_factors(
        uf, if_, test_dict, train_dict, k=k, candidate_items=candidates,
    )
    test_metrics["best_params"]      = best
    test_metrics[f"val_ndcg@{k}"]   = study.best_value
    test_metrics["optuna_trials"]    = [
        {"trial": t.number, "value": t.value, "params": t.params}
        for t in study.trials
    ]
    log.info("%s test: ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
             name, k, test_metrics[f"ndcg@{k}"],
             k, test_metrics[f"precision@{k}"],
             k, test_metrics[f"recall@{k}"])
    return test_metrics


# ── Content KNN ──────────────────────────────────────────────────────────────

def build_user_content_profiles(
    train_df,
    item_emb_dense: np.ndarray,
    n_users: int,
    weighting: str = "uniform",
    n_history: int | None = None,
) -> np.ndarray:
    """
    Compute per-user profile as a weighted average of item content embeddings.

    weighting: "uniform" | "recency" | "timespent"
    n_history: if set, only use the N most recent items per user.

    Returns (n_users, emb_dim) float32 array. Users with no embeddings get zero vector.
    """
    emb_dim  = item_emb_dense.shape[1]
    profiles = np.zeros((n_users, emb_dim), dtype=np.float32)

    for uid, group in train_df.groupby("user_id"):
        # Sort newest-first so head(n_history) gives the most recent
        group = group.sort_values("timestamp_rank", ascending=False)
        if n_history:
            group = group.head(n_history)

        items = group["item_id"].values
        embs  = item_emb_dense[items]
        norms = np.linalg.norm(embs, axis=1)
        has_emb = norms > 0
        if not has_emb.any():
            continue

        embs_valid = embs[has_emb]
        n_valid    = len(embs_valid)

        if weighting == "recency":
            # Index 0 is most recent → highest weight
            w = np.arange(n_valid, 0, -1, dtype=np.float32)
        elif weighting == "timespent" and "timespent_ratio" in group.columns:
            w = group["timespent_ratio"].values[has_emb].astype(np.float32) + 0.01
        else:
            w = np.ones(n_valid, dtype=np.float32)

        profiles[int(uid)] = np.average(embs_valid, axis=0, weights=w)

    return profiles
