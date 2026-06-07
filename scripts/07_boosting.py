"""
LightGBM two-stage ranker.

Stage 1 – Candidate generation: ALS (quick, 20 iters) → top-200 items per user.
Stage 2 – LightGBM binary classifier on (user, item) features:
  - Baseline variant:  user_meta + item_meta + collaborative scalars (dot, cosine)
  - Content variant:   + VK item embedding features + content profile dot/cosine
    (controlled by --use-content flag)

Training labels: 1 if item is in train positive set, 0 for sampled negatives.
Evaluation uses the unified definition: like | share | bookmark | timespent_ratio > 0.7.

Usage:
    uv run python scripts/07_boosting.py [--use-content] [--n-trials N] [--feedback-type TYPE]
"""
import argparse
from pathlib import Path

import implicit
import lightgbm as lgb
import numpy as np
import optuna
import scipy.sparse as sp
from optuna.samplers import TPESampler

from src.data import load_splits, load_item_metadata, load_user_metadata, make_eval_dict, positive_mask
from src.models import build_user_content_profiles
from src.utils import (
    build_csr, df_to_dict, evaluate_model_factors, get_logger,
    get_popular_items, ndcg_at_k, precision_at_k, recall_at_k, save_metrics,
)

MODEL_NAME = "boosting"
log = get_logger(MODEL_NAME)
optuna.logging.set_verbosity(optuna.logging.WARNING)

RNG = np.random.default_rng(42)


# ── Feature construction ──────────────────────────────────────────────────────

def _build_meta_lookup(items_df, users_df, item2idx, user2idx):
    """Build fast numpy arrays for item/user metadata features."""
    n_items = len(item2idx)
    n_users = len(user2idx)

    # Item: duration_bin (10 bins), author_freq_log
    item_duration = np.zeros(n_items, dtype=np.float32)
    item_author   = np.zeros(n_items, dtype=np.float32)
    author_freq   = items_df["author_id"].value_counts()
    for _, row in items_df.iterrows():
        iid = item2idx.get(row["item_id"])
        if iid is None:
            continue
        dur = float(row.get("duration") or 0)
        item_duration[iid] = min(dur / 180.0, 1.0)  # normalise to [0,1]
        item_author[iid]   = float(np.log1p(author_freq.get(row["author_id"], 0)))

    # User: age_norm, gender_int, geo_int
    user_age    = np.zeros(n_users, dtype=np.float32)
    user_gender = np.zeros(n_users, dtype=np.float32)
    user_geo    = np.zeros(n_users, dtype=np.float32)
    for _, row in users_df.iterrows():
        uid = user2idx.get(row["user_id"])
        if uid is None:
            continue
        age = row.get("age")
        if age and not np.isnan(float(age)):
            user_age[uid] = float(age) / 100.0
        gender = row.get("gender")
        if gender is not None:
            user_gender[uid] = float(hash(str(gender)) % 3) / 3.0
        geo = row.get("geo")
        if geo is not None:
            user_geo[uid] = float(int(geo)) / 200.0

    return item_duration, item_author, user_age, user_gender, user_geo


def build_features(
    user_ids: np.ndarray,
    item_ids: np.ndarray,
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    item_duration: np.ndarray,
    item_author: np.ndarray,
    user_age: np.ndarray,
    user_gender: np.ndarray,
    user_geo: np.ndarray,
    item_pop: np.ndarray,
    user_content_profiles: np.ndarray | None = None,
    item_vk_emb: np.ndarray | None = None,
) -> np.ndarray:
    """Return (n_pairs, n_features) float32 feature matrix."""
    uf = user_factors[user_ids]   # (N, d)
    it = item_factors[item_ids]   # (N, d)

    als_dot    = np.einsum("ij,ij->i", uf, it).reshape(-1, 1)
    uf_norms   = np.linalg.norm(uf, axis=1, keepdims=True).clip(1e-9)
    it_norms   = np.linalg.norm(it, axis=1, keepdims=True).clip(1e-9)
    als_cosine = (als_dot / (uf_norms * it_norms))
    als_u_norm = uf_norms
    als_i_norm = it_norms

    parts = [
        als_dot, als_cosine, als_u_norm, als_i_norm,
        item_pop[item_ids].reshape(-1, 1),
        item_duration[item_ids].reshape(-1, 1),
        item_author[item_ids].reshape(-1, 1),
        user_age[user_ids].reshape(-1, 1),
        user_gender[user_ids].reshape(-1, 1),
        user_geo[user_ids].reshape(-1, 1),
    ]

    if user_content_profiles is not None and item_vk_emb is not None:
        cp = user_content_profiles[user_ids]   # (N, emb_dim)
        iv = item_vk_emb[item_ids]             # (N, emb_dim)
        c_dot    = np.einsum("ij,ij->i", cp, iv).reshape(-1, 1)
        cp_norms = np.linalg.norm(cp, axis=1, keepdims=True).clip(1e-9)
        iv_norms = np.linalg.norm(iv, axis=1, keepdims=True).clip(1e-9)
        c_cosine = c_dot / (cp_norms * iv_norms)
        parts += [c_dot, c_cosine, cp_norms, iv_norms]

    return np.hstack(parts).astype(np.float32)


def _make_training_data(
    train_dict: dict,
    candidates: np.ndarray,
    user_factors, item_factors,
    item_duration, item_author, user_age, user_gender, user_geo,
    item_pop,
    user_content_profiles, item_vk_emb,
    neg_per_pos: int = 4,
    max_pos: int = 60_000,
):
    """Build (X, y) for LightGBM training."""
    all_pos_users, all_pos_items = [], []
    all_neg_users, all_neg_items = [], []

    cand_set = set(candidates.tolist())

    for uid, pos_items in train_dict.items():
        pos_in_cand = [i for i in pos_items if i in cand_set]
        if not pos_in_cand:
            continue
        all_pos_users.extend([uid] * len(pos_in_cand))
        all_pos_items.extend(pos_in_cand)

        neg_pool = [i for i in candidates if i not in pos_items]
        n_neg    = min(len(neg_pool), neg_per_pos * len(pos_in_cand))
        if n_neg > 0:
            neg_sample = RNG.choice(neg_pool, n_neg, replace=False)
            all_neg_users.extend([uid] * n_neg)
            all_neg_items.extend(neg_sample.tolist())

    pos_u = np.array(all_pos_users, dtype=np.int32)
    pos_i = np.array(all_pos_items, dtype=np.int32)
    neg_u = np.array(all_neg_users, dtype=np.int32)
    neg_i = np.array(all_neg_items, dtype=np.int32)

    # Subsample positives if too many
    if len(pos_u) > max_pos:
        idx   = RNG.choice(len(pos_u), max_pos, replace=False)
        pos_u = pos_u[idx]; pos_i = pos_i[idx]
        # Keep proportional negatives
        n_neg_keep = min(len(neg_u), max_pos * neg_per_pos)
        idx   = RNG.choice(len(neg_u), n_neg_keep, replace=False)
        neg_u = neg_u[idx]; neg_i = neg_i[idx]

    u_all = np.concatenate([pos_u, neg_u])
    i_all = np.concatenate([pos_i, neg_i])
    y_all = np.concatenate([np.ones(len(pos_u)), np.zeros(len(neg_u))]).astype(np.float32)

    feat_kw = dict(
        item_duration=item_duration, item_author=item_author,
        user_age=user_age, user_gender=user_gender, user_geo=user_geo, item_pop=item_pop,
        user_content_profiles=user_content_profiles, item_vk_emb=item_vk_emb,
    )
    X = build_features(u_all, i_all, user_factors, item_factors, **feat_kw)
    log.info("Training data: %d positives, %d negatives, %d features",
             len(pos_u), len(neg_u), X.shape[1])
    return X, y_all


def evaluate_boosting(
    clf,
    test_dict: dict,
    train_dict: dict,
    als_user_factors, als_item_factors,
    candidates: np.ndarray,
    item_duration, item_author, user_age, user_gender, user_geo, item_pop,
    user_content_profiles, item_vk_emb,
    k: int,
    n_als_candidates: int | None = None,
) -> dict:
    """
    Evaluate LightGBM ranker.

    n_als_candidates=None  → score all candidates (+ true items) — same pool as other models.
    n_als_candidates=N     → first restrict to ALS top-N, then re-rank with LightGBM
                             (true two-stage: stage-1 misses count as errors).
    """
    ndcg_list, prec_list, rec_list = [], [], []
    feat_kw = dict(
        item_duration=item_duration, item_author=item_author,
        user_age=user_age, user_gender=user_gender, user_geo=user_geo, item_pop=item_pop,
        user_content_profiles=user_content_profiles, item_vk_emb=item_vk_emb,
    )
    cand_set = set(candidates.tolist())

    for uid, true_items in test_dict.items():
        train_items = train_dict.get(uid, set())

        if n_als_candidates is not None:
            # Two-stage: ALS pre-filter → LightGBM re-rank.
            # True items NOT in ALS top-N count as stage-1 misses (not added back).
            als_scores   = als_user_factors[uid] @ als_item_factors[candidates].T
            top_cand_idx = np.argpartition(als_scores, -n_als_candidates)[-n_als_candidates:]
            pool         = candidates[top_cand_idx]
            eval_items   = np.array([i for i in pool if i not in train_items], dtype=np.int32)
        else:
            # Full candidates pool — same guarantee as other models:
            # true items outside candidates are added explicitly.
            extra      = np.array([i for i in true_items if i not in cand_set], dtype=np.int32)
            base_cands = np.array([i for i in candidates if i not in train_items], dtype=np.int32)
            eval_items = np.concatenate([base_cands, extra]) if len(extra) else base_cands

        if len(eval_items) == 0:
            ndcg_list.append(0.0); prec_list.append(0.0); rec_list.append(0.0)
            continue

        u_arr  = np.full(len(eval_items), uid, dtype=np.int32)
        X_eval = build_features(u_arr, eval_items, als_user_factors, als_item_factors, **feat_kw)
        scores = clf.predict(X_eval, num_iteration=clf.best_iteration)
        order  = np.argsort(scores)[::-1]
        top_k  = eval_items[order[:k]]

        ndcg_list.append(ndcg_at_k(top_k, true_items, k))
        prec_list.append(precision_at_k(top_k, true_items, k))
        rec_list.append(recall_at_k(top_k, true_items, k))

    return {
        f"ndcg@{k}":      float(np.mean(ndcg_list)),
        f"precision@{k}": float(np.mean(prec_list)),
        f"recall@{k}":    float(np.mean(rec_list)),
    }


def boosting_trial(
    trial, X_train, y_train, X_val, y_val,
    test_dict, train_dict,
    als_user_factors, als_item_factors,
    candidates, item_duration, item_author,
    user_age, user_gender, user_geo, item_pop,
    user_content_profiles, item_vk_emb, k,
):
    params = {
        "objective":         "binary",
        "metric":            "binary_logloss",
        "num_leaves":        trial.suggest_int("num_leaves", 16, 127),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
        "verbose":           -1,
        "random_state":      42,
    }
    ds_train = lgb.Dataset(X_train, label=y_train)
    ds_val   = lgb.Dataset(X_val,   label=y_val, reference=ds_train)
    clf = lgb.train(
        params,
        ds_train,
        valid_sets=[ds_val],
        callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)],
    )
    return evaluate_boosting(
        clf, test_dict, train_dict,
        als_user_factors, als_item_factors,
        candidates, item_duration, item_author,
        user_age, user_gender, user_geo, item_pop,
        user_content_profiles, item_vk_emb, k,
        n_als_candidates=200,   # fast two-stage eval during search; top-50k only for final model
    )[f"ndcg@{k}"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightGBM two-stage ranker")
    parser.add_argument("--cache-dir",     type=str, default="data")
    parser.add_argument("--results-dir",   type=str, default="results")
    parser.add_argument("--feedback-type", type=str, default="any",
                        choices=["any", "social", "like", "bookmark", "share", "timespent_70"])
    parser.add_argument("--use-content",   action="store_true",
                        help="Add VK content embedding features")
    parser.add_argument("--n-trials",      type=int, default=12)
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--n-candidates",  type=int, default=50000)
    parser.add_argument("--als-factors",   type=int, default=64,
                        help="ALS latent dim for candidate generation and collab features")
    parser.add_argument("--als-iters",     type=int, default=20)
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    results_path = Path(args.results_dir) / "metrics.json"
    p = Path(args.cache_dir)

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)
    log.info("Data: %d users, %d items  |  feedback_type=%s  use_content=%s",
             n_users, n_items, args.feedback_type, args.use_content)

    train_filtered = train_df[positive_mask(train_df, args.feedback_type)]
    train_csr  = build_csr(train_filtered, "user_id", "item_id", shape=(n_users, n_items))
    val_dict   = make_eval_dict(val_df)
    test_dict  = make_eval_dict(test_df)
    train_dict = df_to_dict(train_filtered, "user_id", "item_id")
    val_train_dict = df_to_dict(train_filtered, "user_id", "item_id")

    candidates = get_popular_items(train_dict, min(args.n_candidates, n_items))
    log.info("Using %d popular item candidates", len(candidates))

    # ── Stage 1: ALS for collaborative features & candidate re-ranking ─────
    log.info("Training ALS (%d factors, %d iters) for collab features …",
             args.als_factors, args.als_iters)
    conf = train_csr.copy()
    conf.data = 1.0 + 40.0 * conf.data
    als = implicit.als.AlternatingLeastSquares(
        factors=args.als_factors, regularization=0.01,
        iterations=args.als_iters, random_state=42, use_gpu=False,
    )
    als.fit(conf, show_progress=True)
    log.info("ALS collab features ready.")

    # Popularity feature (log-scaled)
    from collections import Counter
    pop_counts = Counter(i for items in train_dict.values() for i in items)
    item_pop   = np.array(
        [float(np.log1p(pop_counts.get(i, 0))) for i in range(n_items)], dtype=np.float32
    )

    # Metadata features
    items_df = load_item_metadata(args.cache_dir)
    users_df = load_user_metadata(args.cache_dir)
    item_duration, item_author, user_age, user_gender, user_geo = _build_meta_lookup(
        items_df, users_df, item2idx, user2idx
    )
    log.info("Metadata features built.")

    # Optional content features
    user_content_profiles = None
    item_vk_emb           = None
    if args.use_content:
        feat_path = p / "features_vk_emb.npz"
        if not feat_path.exists():
            log.warning("Missing %s — content features disabled.", feat_path)
            args.use_content = False
        else:
            item_vk_emb = sp.load_npz(str(feat_path)).toarray().astype(np.float32)
            user_content_profiles = build_user_content_profiles(
                train_filtered, item_vk_emb, n_users, weighting="recency", n_history=10,
            )
            log.info("Content profiles built: coverage=%d/%d",
                     int((np.linalg.norm(user_content_profiles, axis=1) > 0).sum()), n_users)

    feat_kw = dict(
        item_duration=item_duration, item_author=item_author,
        user_age=user_age, user_gender=user_gender, user_geo=user_geo, item_pop=item_pop,
        user_content_profiles=user_content_profiles, item_vk_emb=item_vk_emb,
    )

    # ── Stage 2: Build training / val feature matrices ─────────────────────
    X_train, y_train = _make_training_data(
        train_dict, candidates,
        als.user_factors, als.item_factors,
        **feat_kw,
    )
    # Use val interactions as positive signal (eval definition)
    val_train_dict_pos = {u: items for u, items in val_dict.items()}
    X_val, y_val = _make_training_data(
        val_train_dict_pos, candidates,
        als.user_factors, als.item_factors,
        **feat_kw, neg_per_pos=4, max_pos=10_000,
    )
    log.info("Feature matrix: train=%s val=%s", X_train.shape, X_val.shape)

    # ── Optuna search ──────────────────────────────────────────────────────
    model_name_key = f"boosting{'_content' if args.use_content else ''}"
    log.info("%s: starting %d-trial Optuna search …", model_name_key, args.n_trials)
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=42))

    def _cb(study, trial):
        log.info("trial %2d: %s  val_ndcg@%d=%.4f  [best=%.4f]",
                 trial.number, trial.params, args.k,
                 trial.value or float("nan"), study.best_value)

    study.optimize(
        lambda t: boosting_trial(
            t, X_train, y_train, X_val, y_val,
            val_dict, train_dict,
            als.user_factors, als.item_factors,
            candidates, **feat_kw, k=args.k,
        ),
        n_trials=args.n_trials, callbacks=[_cb],
    )
    best = study.best_params
    log.info("Best %s: %s  val_ndcg@%d=%.4f", model_name_key, best, args.k, study.best_value)

    for i, t in enumerate(study.trials):
        log.info("  trial %2d: %s  val_ndcg@%d=%.4f",
                 i, t.params, args.k, t.value if t.value else float("nan"))

    # ── Final model ────────────────────────────────────────────────────────
    log.info("%s: training final model …", model_name_key)
    params_final = {
        "objective":         "binary",
        "metric":            "binary_logloss",
        "num_leaves":        best["num_leaves"],
        "learning_rate":     best["learning_rate"],
        "n_estimators":      best["n_estimators"],
        "min_child_samples": best["min_child_samples"],
        "verbose":           0,
        "random_state":      42,
    }
    ds_train = lgb.Dataset(X_train, label=y_train)
    ds_val   = lgb.Dataset(X_val,   label=y_val, reference=ds_train)
    clf_final = lgb.train(
        params_final, ds_train,
        valid_sets=[ds_val],
        callbacks=[
            lgb.early_stopping(30, verbose=True),
            lgb.log_evaluation(10),
        ],
    )

    # Feature importance
    feat_names = ["als_dot", "als_cosine", "als_u_norm", "als_i_norm",
                  "item_pop", "item_duration", "item_author",
                  "user_age", "user_gender", "user_geo"]
    if args.use_content:
        feat_names += ["c_dot", "c_cosine", "cp_norm", "iv_norm"]
    importance = clf_final.feature_importance(importance_type="gain")
    for name, imp in sorted(zip(feat_names, importance), key=lambda x: -x[1]):
        log.info("  feature %-20s  importance=%.1f", name, imp)

    eval_kw = dict(
        clf=clf_final, test_dict=test_dict, train_dict=train_dict,
        als_user_factors=als.user_factors, als_item_factors=als.item_factors,
        candidates=candidates, k=args.k, **feat_kw,
    )
    shared_meta = {
        "best_params":           best,
        f"val_ndcg@{args.k}":   study.best_value,
        "feedback_type":         args.feedback_type,
        "use_content":           args.use_content,
        "optuna_trials":         [
            {"trial": t.number, "value": t.value, "params": t.params}
            for t in study.trials
        ],
    }

    # ── Eval 1: full top-50k candidates (same pool as all other models) ──────
    log.info("%s: evaluating on full top-%d candidates …", model_name_key, len(candidates))
    m_full = evaluate_boosting(**eval_kw, n_als_candidates=None)
    m_full.update(shared_meta)
    m_full["scoring_pool"] = f"top{len(candidates)}_candidates"
    log.info("%s (top-%d) test: ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
             model_name_key, len(candidates), args.k, m_full[f"ndcg@{args.k}"],
             args.k, m_full[f"precision@{args.k}"], args.k, m_full[f"recall@{args.k}"])

    # ── Eval 2: ALS top-200 re-ranked (true two-stage, stage-1 misses = errors) ──
    log.info("%s: evaluating on ALS top-200 candidates …", model_name_key)
    m_als = evaluate_boosting(**eval_kw, n_als_candidates=200)
    m_als.update(shared_meta)
    m_als["scoring_pool"] = "als_top200"
    log.info("%s (als200) test: ndcg@%d=%.4f  prec@%d=%.4f  rec@%d=%.4f",
             model_name_key, args.k, m_als[f"ndcg@{args.k}"],
             args.k, m_als[f"precision@{args.k}"], args.k, m_als[f"recall@{args.k}"])

    save_metrics({
        model_name_key:               m_full,
        model_name_key + "_als200":   m_als,
    }, results_path)
    print(
        f"{model_name_key} done. "
        f"test_ndcg@{args.k}(50k)={m_full[f'ndcg@{args.k}']:.4f}  "
        f"test_ndcg@{args.k}(als200)={m_als[f'ndcg@{args.k}']:.4f}"
    )
