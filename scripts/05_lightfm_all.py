"""
LightFM with all features: VK item embeddings + item metadata + user metadata.

Usage:
    uv run python scripts/05_lightfm_all.py [--n-trials N] [--feedback-type TYPE]
"""
import argparse
from pathlib import Path

import scipy.sparse as sp

from src.data import load_splits, make_eval_dict, positive_mask
from src.models import lightfm_run
from src.utils import build_csr, df_to_dict, get_logger, get_popular_items, save_metrics

MODEL_NAME = "lightfm_all"
log = get_logger(MODEL_NAME)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightFM + all content features")
    parser.add_argument("--cache-dir",     type=str, default="data")
    parser.add_argument("--results-dir",   type=str, default="results")
    parser.add_argument("--feedback-type", type=str, default="any",
                        choices=["any", "social", "like", "bookmark", "share", "timespent_70"])
    parser.add_argument("--n-trials",      type=int, default=10)
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--n-candidates",  type=int, default=50000)
    args = parser.parse_args()

    Path(args.results_dir).mkdir(exist_ok=True)
    p = Path(args.cache_dir)

    for fname in ["features_all.npz", "features_user_meta.npz"]:
        if not (p / fname).exists():
            print(f"Missing {p/fname}. Run: uv run python scripts/04_embeddings.py")
            raise SystemExit(1)

    train_df, val_df, test_df, user2idx, item2idx, n_users, n_items = load_splits(args.cache_dir)
    log.info("Data: %d users, %d items  |  feedback_type=%s", n_users, n_items, args.feedback_type)

    train_filtered = train_df[positive_mask(train_df, args.feedback_type)]
    train_coo  = build_csr(train_filtered, "user_id", "item_id", shape=(n_users, n_items)).tocoo()
    val_dict   = make_eval_dict(val_df)
    test_dict  = make_eval_dict(test_df)
    train_dict = df_to_dict(train_filtered, "user_id", "item_id")

    item_features = sp.load_npz(str(p / "features_all.npz"))
    user_features = sp.load_npz(str(p / "features_user_meta.npz"))
    log.info("Item features (all): %s  |  User features: %s",
             item_features.shape, user_features.shape)

    candidates = None
    if args.n_candidates and args.n_candidates < n_items:
        candidates = get_popular_items(train_dict, args.n_candidates)

    result = lightfm_run(
        MODEL_NAME, train_coo, val_dict, test_dict, train_dict,
        item_features=item_features, user_features=user_features,
        candidates=candidates, n_trials=args.n_trials, k=args.k, log=log,
    )
    result["feedback_type"] = args.feedback_type
    save_metrics({MODEL_NAME: result}, Path(args.results_dir) / "metrics.json")
    print(f"{MODEL_NAME} done. test_ndcg@{args.k}={result[f'ndcg@{args.k}']:.4f}")
