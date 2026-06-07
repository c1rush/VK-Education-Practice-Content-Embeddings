"""Build train/val/test splits from cached interactions."""
import argparse
from pathlib import Path

import numpy as np

from src.data import build_interactions, remap_ids, save_splits, temporal_split
from src.utils import build_csr, get_logger

log = get_logger("02_split")


def print_stats(train_df, val_df, test_df, n_users, n_items):
    train_csr = build_csr(train_df, "user_id", "item_id", shape=(n_users, n_items))
    density   = train_csr.nnz / (n_users * n_items)
    print(f"Users: {n_users}  |  Items: {n_items}")
    print(f"Train: {len(train_df):,}  |  Val: {len(val_df):,}  |  Test: {len(test_df):,}")
    print(f"Train density: {density:.6f}  (sparsity: {1-density:.6f})")
    if "like" in train_df.columns:
        print(f"Train signal rates — like: {train_df['like'].mean():.3f}  "
              f"share: {train_df['share'].mean():.3f}  bookmark: {train_df['bookmark'].mean():.3f}  "
              f"timespent_70: {(train_df['timespent_ratio'] > 0.7).mean():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir",           type=str, default="data")
    parser.add_argument("--timespent-threshold",  type=int, default=3)
    parser.add_argument("--min-interactions",    type=int, default=3)
    parser.add_argument("--max-users",           type=int, default=20000,
                        help="Cap number of users after split (0 = all)")
    parser.add_argument("--force", action="store_true",
                        help="Delete and regenerate existing splits")
    args = parser.parse_args()

    p = Path(args.cache_dir)
    split_files = [p / "train.parquet", p / "val.parquet", p / "test.parquet", p / "mappings.pkl"]

    if args.force:
        for f in split_files:
            f.unlink(missing_ok=True)
        log.info("Deleted existing splits.")

    if all(f.exists() for f in split_files):
        import pandas as pd
        train_df = pd.read_parquet(p / "train.parquet")
        if "like" in train_df.columns:
            log.info("Splits already exist with new format. Use --force to regenerate.")
            raise SystemExit(0)
        else:
            log.info("Splits exist but use old format — regenerating with --force equivalent.")
            for f in split_files:
                f.unlink(missing_ok=True)

    df = build_interactions(
        raw_dir=f"{args.cache_dir}/raw",
        timespent_threshold=args.timespent_threshold,
    )
    df, user2idx, item2idx = remap_ids(df)
    train_df, val_df, test_df = temporal_split(df, min_interactions=args.min_interactions)

    if args.max_users and args.max_users < train_df["user_id"].nunique():
        rng   = np.random.default_rng(42)
        valid = np.array(sorted(
            set(train_df["user_id"].unique())
            & set(val_df["user_id"].unique())
            & set(test_df["user_id"].unique())
        ))
        chosen = set(rng.choice(valid, size=args.max_users, replace=False).tolist())
        train_df = train_df[train_df["user_id"].isin(chosen)].reset_index(drop=True)
        val_df   = val_df[val_df["user_id"].isin(chosen)].reset_index(drop=True)
        test_df  = test_df[test_df["user_id"].isin(chosen)].reset_index(drop=True)
        log.info("Subsampled to %d users", len(chosen))

    n_users = len(user2idx)
    n_items = len(item2idx)
    print_stats(train_df, val_df, test_df, n_users, n_items)
    save_splits(train_df, val_df, test_df, user2idx, item2idx, cache_dir=args.cache_dir)
    print("Splits saved.")
