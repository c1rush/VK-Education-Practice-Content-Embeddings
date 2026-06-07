"""Extract and cache content feature matrices for all embedding types."""
import argparse
import pickle
from pathlib import Path

import scipy.sparse as sp

from src.data import load_item_metadata, load_user_metadata
from src.embeddings import (
    combine_features,
    make_item_category_features,
    make_user_features,
    make_vk_features,
)
from src.utils import get_logger

log = get_logger("04_embeddings")


def save_sparse(mat: sp.spmatrix, path: str) -> None:
    sp.save_npz(path, mat.tocsr())
    log.info("Saved %s  shape=%s  nnz=%d", path, mat.shape, mat.nnz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=str, default="data")
    args = parser.parse_args()

    p = Path(args.cache_dir)
    with open(p / "mappings.pkl", "rb") as f:
        mappings = pickle.load(f)
    item2idx = mappings["item2idx"]
    user2idx = mappings["user2idx"]

    items_df = load_item_metadata(args.cache_dir)
    users_df = load_user_metadata(args.cache_dir)

    # Item categorical features (author + duration)
    feat_item = p / "features_item_meta.npz"
    if not feat_item.exists():
        log.info("Building item category features …")
        mat = make_item_category_features(items_df, item2idx)
        save_sparse(mat, str(feat_item))
    else:
        log.info("Item category features already exist.")

    # User features (age, gender, geo)
    feat_user = p / "features_user_meta.npz"
    if not feat_user.exists():
        log.info("Building user features …")
        mat = make_user_features(users_df, user2idx)
        save_sparse(mat, str(feat_user))
    else:
        log.info("User features already exist.")

    # VK pre-computed embeddings
    feat_vk = p / "features_vk_emb.npz"
    emb_path = p / "raw" / "item_embeddings.npz"
    if not feat_vk.exists():
        log.info("Building VK embedding features …")
        mat = make_vk_features(str(emb_path), item2idx)
        save_sparse(mat, str(feat_vk))
    else:
        log.info("VK embedding features already exist.")

    # All features combined
    feat_all = p / "features_all.npz"
    if not feat_all.exists():
        log.info("Building combined features …")
        item_meta = sp.load_npz(str(feat_item))
        vk_emb = sp.load_npz(str(feat_vk))
        mat = combine_features(item_meta, vk_emb)
        save_sparse(mat, str(feat_all))
    else:
        log.info("Combined features already exist.")

    print("All feature matrices ready.")
