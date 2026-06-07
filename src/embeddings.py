from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder

from src.utils import get_logger

log = get_logger("embeddings")


def make_item_category_features(items_df: pd.DataFrame, item2idx: dict, top_authors: int = 1000) -> sp.csr_matrix:
    """
    One-hot encode item metadata:
    - author_id: top-K authors become individual categories, rest → 'other'
    - duration: binned into 10 buckets
    Returns (n_items, n_features) csr_matrix.
    """
    n_items = len(item2idx)
    rows, cols, vals = [], [], []
    col_offset = 0

    # Build author lookup: keep top_authors by frequency
    author_counts = items_df["author_id"].value_counts()
    top_author_list = author_counts.index[:top_authors].tolist()
    author_to_col = {a: i for i, a in enumerate(top_author_list)}
    n_author_cols = top_authors + 1  # +1 for 'other'

    # Duration bins
    duration_bins = np.percentile(
        items_df["duration"].dropna().clip(0, 600),
        np.linspace(0, 100, 11)
    )
    duration_bins = np.unique(duration_bins)

    n_duration_cols = len(duration_bins)  # number of bin edges → n_bins-1 categories

    for _, row in items_df.iterrows():
        item_id = row["item_id"]
        if item_id not in item2idx:
            continue
        idx = item2idx[item_id]

        # Author feature
        author = row.get("author_id")
        if pd.notna(author):
            author_col = author_to_col.get(author, top_authors)  # top_authors = 'other' bucket
        else:
            author_col = top_authors
        rows.append(idx)
        cols.append(col_offset + author_col)
        vals.append(1.0)

        # Duration feature
        duration = row.get("duration", 0)
        if pd.isna(duration):
            duration = 0
        dur_bin = int(np.searchsorted(duration_bins, float(duration), side="right")) - 1
        dur_bin = max(0, min(dur_bin, n_duration_cols - 2))
        rows.append(idx)
        cols.append(col_offset + n_author_cols + dur_bin)
        vals.append(1.0)

    n_features = n_author_cols + max(1, n_duration_cols - 1)
    mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_items, n_features), dtype=np.float32)
    log.info("Item category features: shape=%s, nnz=%d", mat.shape, mat.nnz)
    return mat


def make_user_features(users_df: pd.DataFrame, user2idx: dict) -> sp.csr_matrix:
    """
    One-hot encode user metadata: age (10 bins), gender (3 categories), geo (up to 80 IDs).
    Returns (n_users, n_features) csr_matrix.
    """
    n_users = len(user2idx)
    rows, cols, vals = [], [], []
    col_offset = 0

    # Age bins
    n_age_bins = 10
    age_bins = np.linspace(0, 100, n_age_bins + 1)

    # Gender encoder
    gender_vals = users_df["gender"].dropna().unique()
    gender_to_col = {g: i for i, g in enumerate(sorted(str(g) for g in gender_vals))}
    n_gender_cols = max(len(gender_to_col), 3)

    # Geo encoder
    geo_vals = users_df["geo"].dropna().unique()
    geo_to_col = {g: i for i, g in enumerate(sorted(int(g) for g in geo_vals))}
    n_geo_cols = len(geo_to_col)

    for _, row in users_df.iterrows():
        user_id = row["user_id"]
        if user_id not in user2idx:
            continue
        idx = user2idx[user_id]

        # Age
        age = row.get("age")
        if pd.notna(age):
            age_bin = int(np.searchsorted(age_bins, float(age), side="right")) - 1
            age_bin = max(0, min(age_bin, n_age_bins - 1))
            rows.append(idx)
            cols.append(col_offset + age_bin)
            vals.append(1.0)
        col_offset_age = col_offset + n_age_bins

        # Gender
        gender = row.get("gender")
        if pd.notna(gender):
            g_col = gender_to_col.get(str(gender), 0)
            rows.append(idx)
            cols.append(col_offset_age + g_col)
            vals.append(1.0)
        col_offset_gender = col_offset_age + n_gender_cols

        # Geo
        geo = row.get("geo")
        if pd.notna(geo):
            geo_col = geo_to_col.get(int(geo), 0)
            rows.append(idx)
            cols.append(col_offset_gender + geo_col)
            vals.append(1.0)

    n_features = n_age_bins + n_gender_cols + n_geo_cols
    mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_users, n_features), dtype=np.float32)
    log.info("User features: shape=%s, nnz=%d", mat.shape, mat.nnz)
    return mat


def make_vk_features(emb_path: str, item2idx: dict) -> sp.csr_matrix:
    """
    Load VK pre-computed 64-dim item embeddings, align to item2idx.
    Returns (n_items, 64) csr_matrix (dense values stored as sparse).
    """
    data = np.load(emb_path, allow_pickle=True)

    # VK-LSVD format: item_id (uint32 array) + embedding (N×64 float16)
    if "item_id" in data and "embedding" in data:
        item_ids  = data["item_id"]
        embeddings = data["embedding"].astype(np.float32)
    elif "item_ids" in data and "embeddings" in data:
        item_ids  = data["item_ids"]
        embeddings = data["embeddings"].astype(np.float32)
    else:
        keys = [k for k in data.keys()]
        item_ids  = np.array([int(k) for k in keys])
        embeddings = np.stack([data[k] for k in keys]).astype(np.float32)

    n_items = len(item2idx)
    emb_dim = embeddings.shape[1]
    dense = np.zeros((n_items, emb_dim), dtype=np.float32)

    # Vectorized: map raw item IDs → our indices in one pass
    raw_ids_np = item_ids.astype(np.int64)
    # Build lookup array: raw_id → our_idx (-1 if not in subset)
    max_raw = int(raw_ids_np.max()) + 1
    lookup = np.full(max_raw, -1, dtype=np.int64)
    for raw_id, our_idx in item2idx.items():
        if raw_id < max_raw:
            lookup[raw_id] = our_idx
    our_indices = lookup[raw_ids_np]
    mask = our_indices >= 0
    dense[our_indices[mask]] = embeddings[mask]

    mat = sp.csr_matrix(dense)
    log.info("VK embedding features: shape=%s, nnz=%d", mat.shape, mat.nnz)
    return mat


def combine_features(*matrices: sp.spmatrix) -> sp.csr_matrix:
    """Horizontally stack sparse feature matrices."""
    return sp.hstack(matrices, format="csr")
