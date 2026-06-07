import json
import logging
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
    return logger


def build_csr(
    df, user_col: str, item_col: str, value_col: str | None = None, shape=None
) -> sp.csr_matrix:
    users  = df[user_col].to_numpy()
    items  = df[item_col].to_numpy()
    values = df[value_col].to_numpy().astype(np.float32) if value_col else np.ones(len(df), dtype=np.float32)
    if shape is None:
        shape = (int(users.max()) + 1, int(items.max()) + 1)
    return sp.csr_matrix((values, (users, items)), shape=shape, dtype=np.float32)


def save_metrics(results: dict, results_path: Path) -> None:
    existing = {}
    if results_path.exists():
        with open(results_path) as f:
            existing = json.load(f)
    existing.update(results)
    with open(results_path, "w") as f:
        json.dump(existing, f, indent=2)
    get_logger("utils").info("Metrics saved → %s", results_path)


def df_to_dict(df, user_col: str, item_col: str) -> dict[int, set]:
    result: dict[int, set] = {}
    for u, i in zip(df[user_col], df[item_col]):
        result.setdefault(int(u), set()).add(int(i))
    return result


def ndcg_at_k(top_k: np.ndarray, relevant: set, k: int) -> float:
    hits = np.array([1.0 if item in relevant else 0.0 for item in top_k[:k]])
    if not hits.any():
        return 0.0
    gains      = hits / np.log2(np.arange(2, k + 2))
    ideal      = np.sort(hits)[::-1] / np.log2(np.arange(2, k + 2))
    idcg       = ideal.sum()
    return gains.sum() / idcg if idcg > 0 else 0.0


def precision_at_k(top_k: np.ndarray, relevant: set, k: int) -> float:
    return sum(1 for item in top_k[:k] if item in relevant) / k


def recall_at_k(top_k: np.ndarray, relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for item in top_k[:k] if item in relevant) / len(relevant)


def evaluate_model_factors(
    user_factors: np.ndarray,
    item_factors: np.ndarray,
    test_dict: dict,
    train_dict: dict,
    k: int = 10,
    batch_size: int = 512,
    candidate_items: np.ndarray | None = None,
    max_users: int | None = None,
) -> dict:
    """
    Batched evaluation for latent-factor models.

    max_users: if set, sample this many users for a quick approximate eval.
    candidate_items: restrict scoring to this item subset (true items always included).
    """
    test_users = list(test_dict.keys())
    if max_users and len(test_users) > max_users:
        rng = np.random.default_rng(0)
        test_users = rng.choice(test_users, max_users, replace=False).tolist()

    ndcg_scores, prec_scores, rec_scores = [], [], []

    if candidate_items is not None:
        cand_set       = set(candidate_items.tolist())
        cand_idx       = candidate_items
        cand_factors_T = item_factors[cand_idx].T
    else:
        cand_idx       = None
        cand_factors_T = item_factors.T

    for start in range(0, len(test_users), batch_size):
        batch        = test_users[start : start + batch_size]
        scores_batch = user_factors[batch] @ cand_factors_T

        for j, user_idx in enumerate(batch):
            if cand_idx is not None:
                train_local = [
                    pos for pos, gi in enumerate(cand_idx)
                    if gi in train_dict.get(user_idx, set())
                ]
                true_global = test_dict[user_idx]
                extra       = [gi for gi in true_global if gi not in cand_set]
                if extra:
                    extra_scores = user_factors[user_idx] @ item_factors[extra].T
                    full_scores  = np.concatenate([scores_batch[j], extra_scores])
                    full_idx     = np.concatenate([cand_idx, np.array(extra)])
                else:
                    full_scores, full_idx = scores_batch[j], cand_idx
                if train_local:
                    full_scores = full_scores.copy()
                    full_scores[train_local] = -np.inf
                top_local = np.argpartition(full_scores, -k)[-k:]
                top_local = top_local[np.argsort(full_scores[top_local])[::-1]]
                top_k     = full_idx[top_local]
            else:
                s = scores_batch[j].copy()
                train_items = train_dict.get(user_idx)
                if train_items:
                    s[list(train_items)] = -np.inf
                top_local = np.argpartition(s, -k)[-k:]
                top_k     = top_local[np.argsort(s[top_local])[::-1]]

            true_items = test_dict[user_idx]
            ndcg_scores.append(ndcg_at_k(top_k, true_items, k))
            prec_scores.append(precision_at_k(top_k, true_items, k))
            rec_scores.append(recall_at_k(top_k, true_items, k))

    return {
        f"ndcg@{k}":      float(np.mean(ndcg_scores)),
        f"precision@{k}": float(np.mean(prec_scores)),
        f"recall@{k}":    float(np.mean(rec_scores)),
    }


def get_popular_items(train_dict: dict, n: int) -> np.ndarray:
    from collections import Counter
    counts = Counter(item for items in train_dict.values() for item in items)
    return np.array([item for item, _ in counts.most_common(n)], dtype=np.int32)
