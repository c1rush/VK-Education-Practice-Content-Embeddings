import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from src.utils import get_logger

log = get_logger("data")

REPO_ID = "deepvk/VK-LSVD"

# Training feedback types: define which interactions count as positive during training
FEEDBACK_TYPES = {
    "any":          lambda df: pd.Series(True, index=df.index),
    "social":       lambda df: df["like"].astype(bool) | df["share"].astype(bool) | df["bookmark"].astype(bool),
    "like":         lambda df: df["like"].astype(bool),
    "bookmark":     lambda df: df["bookmark"].astype(bool),
    "share":        lambda df: df["share"].astype(bool),
    "timespent_70": lambda df: df["timespent_ratio"] > 0.7,
}

# Unified evaluation positive definition: used for val/test dicts in all models
def eval_positive(df: pd.DataFrame) -> pd.Series:
    if "like" not in df.columns:
        return pd.Series(True, index=df.index)  # legacy format fallback
    return (
        df["like"].astype(bool) | df["share"].astype(bool) | df["bookmark"].astype(bool)
        | (df["timespent_ratio"] > 0.7)
    )


def positive_mask(df: pd.DataFrame, feedback_type: str = "any") -> pd.Series:
    if "like" not in df.columns or feedback_type == "any":
        return pd.Series(True, index=df.index)
    fn = FEEDBACK_TYPES.get(feedback_type)
    if fn is None:
        raise ValueError(f"Unknown feedback_type: {feedback_type!r}. Choose from {list(FEEDBACK_TYPES)}")
    return fn(df)


def make_eval_dict(df: pd.DataFrame) -> dict[int, set]:
    """Build {user_idx: set(item_indices)} using the unified eval positive definition."""
    mask = eval_positive(df)
    result: dict[int, set] = {}
    for u, i in zip(df.loc[mask, "user_id"], df.loc[mask, "item_id"]):
        result.setdefault(int(u), set()).add(int(i))
    return result


def download_subset(max_interactions: int = 2_000_000, cache_dir: str = "data") -> None:
    raw_dir = Path(cache_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    filtered_path = raw_dir / "week_00_filtered.parquet"
    if not filtered_path.exists():
        log.info("Streaming %d rows from HuggingFace …", max_interactions)
        from datasets import load_dataset
        ds = load_dataset(REPO_ID, data_files={"train": "interactions/train/week_00.parquet"},
                          split="train", streaming=True)
        rows = [row for row in tqdm(ds.take(max_interactions), total=max_interactions, desc="streaming")]
        pd.DataFrame(rows).to_parquet(filtered_path, index=False)
        log.info("Saved %d rows → %s", len(rows), filtered_path)
    else:
        log.info("Interactions cached: %s", filtered_path)

    for fname in ["metadata/items_metadata.parquet", "metadata/users_metadata.parquet"]:
        dest = raw_dir / Path(fname).name
        if dest.exists():
            continue
        path = hf_hub_download(repo_id=REPO_ID, filename=fname, repo_type="dataset")
        shutil.copy(path, dest)
        log.info("Saved %s", dest)

    emb_dest = raw_dir / "item_embeddings.npz"
    if not emb_dest.exists():
        try:
            path = hf_hub_download(repo_id=REPO_ID, filename="metadata/item_embeddings.npz",
                                   repo_type="dataset")
            shutil.copy(path, emb_dest)
            log.info("Saved %s", emb_dest)
        except Exception as e:
            log.warning("item_embeddings.npz unavailable: %s — VK embedding variants will be skipped.", e)


def build_interactions(raw_dir: str = "data/raw", timespent_threshold: int = 3) -> pd.DataFrame:
    """
    Load interactions with all signal columns.
    Joins item duration to compute timespent_ratio.
    Applies broad positive filter (any signal > threshold), deduplicates.
    Returns: user_id, item_id, like, share, bookmark, timespent_ratio, timestamp_rank.
    """
    df = pd.read_parquet(Path(raw_dir) / "week_00_filtered.parquet")

    # Join item duration for timespent_ratio computation
    items_df = pd.read_parquet(
        Path(raw_dir) / "items_metadata.parquet", columns=["item_id", "duration"]
    )
    # items_metadata.item_id is uint32; cast to int64 for clean merge
    items_df["item_id"] = items_df["item_id"].astype(np.int64)
    df = df.merge(items_df, on="item_id", how="left")
    df["duration"] = df["duration"].fillna(30).clip(lower=1).astype(np.float32)
    df["timespent_ratio"] = (df["timespent"].astype(np.float32) / df["duration"]).clip(0.0, 1.0)

    # Broad positive filter
    mask = (
        (df["timespent"] > timespent_threshold)
        | df["like"].astype(bool)
        | df["share"].astype(bool)
        | df["bookmark"].astype(bool)
    )
    df = df[mask].copy()
    df = df.drop_duplicates(subset=["user_id", "item_id"], keep="first").reset_index(drop=True)
    df["timestamp_rank"] = df.groupby("user_id").cumcount()

    df["like"]     = df["like"].astype(np.int8)
    df["share"]    = df["share"].astype(np.int8)
    df["bookmark"] = df["bookmark"].astype(np.int8)

    log.info("Interactions after filtering: %d rows, %d users, %d items",
             len(df), df["user_id"].nunique(), df["item_id"].nunique())
    return df[["user_id", "item_id", "like", "share", "bookmark", "timespent_ratio", "timestamp_rank"]]


def remap_ids(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    users = sorted(df["user_id"].unique())
    items = sorted(df["item_id"].unique())
    user2idx = {u: i for i, u in enumerate(users)}
    item2idx = {v: i for i, v in enumerate(items)}
    df = df.copy()
    df["user_id"] = df["user_id"].map(user2idx)
    df["item_id"] = df["item_id"].map(item2idx)
    log.info("Remapped: %d users, %d items", len(user2idx), len(item2idx))
    return df, user2idx, item2idx


def temporal_split(
    df: pd.DataFrame, min_interactions: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.sort_values(["user_id", "timestamp_rank"]).reset_index(drop=True)
    counts = df.groupby("user_id").size()
    valid = counts[counts >= min_interactions].index
    df = df[df["user_id"].isin(valid)].reset_index(drop=True)

    df["_rev"] = df.groupby("user_id").cumcount(ascending=False)
    test_df  = df[df["_rev"] == 0].drop(columns="_rev")
    val_df   = df[df["_rev"] == 1].drop(columns="_rev")
    train_df = df[df["_rev"] >= 2].drop(columns="_rev")

    log.info("Split — train: %d, val: %d, test: %d (users: %d)",
             len(train_df), len(val_df), len(test_df), df["user_id"].nunique())
    return train_df, val_df, test_df


def save_splits(
    train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame,
    user2idx: dict, item2idx: dict, cache_dir: str = "data"
) -> None:
    p = Path(cache_dir)
    train_df.to_parquet(p / "train.parquet", index=False)
    val_df.to_parquet(p / "val.parquet",     index=False)
    test_df.to_parquet(p / "test.parquet",   index=False)
    all_df = pd.concat([train_df, val_df, test_df])
    with open(p / "mappings.pkl", "wb") as f:
        pickle.dump({
            "user2idx": user2idx,
            "item2idx": item2idx,
            "n_users": len(user2idx),   # full mapping size, not subsampled max
            "n_items": len(item2idx),
        }, f)
    log.info("Splits and mappings saved to %s", cache_dir)


def load_splits(cache_dir: str = "data") -> tuple:
    p = Path(cache_dir)
    train_df = pd.read_parquet(p / "train.parquet")
    val_df   = pd.read_parquet(p / "val.parquet")
    test_df  = pd.read_parquet(p / "test.parquet")
    with open(p / "mappings.pkl", "rb") as f:
        m = pickle.load(f)
    if "like" not in train_df.columns:
        log.warning("Old-format splits (no signal columns). Run: uv run python scripts/02_split.py --force")
    n_users = m.get("n_users", len(m["user2idx"]))
    n_items = m.get("n_items", len(m["item2idx"]))
    return train_df, val_df, test_df, m["user2idx"], m["item2idx"], n_users, n_items


def load_item_metadata(cache_dir: str = "data") -> pd.DataFrame:
    return pd.read_parquet(Path(cache_dir) / "raw" / "items_metadata.parquet")


def load_user_metadata(cache_dir: str = "data") -> pd.DataFrame:
    return pd.read_parquet(Path(cache_dir) / "raw" / "users_metadata.parquet")
