"""Stream interaction rows from VK-LSVD and download small metadata files."""
import argparse
from src.data import download_subset

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-interactions", type=int, default=2_000_000,
                        help="Max interaction rows to stream from week_00 (default: 2M)")
    parser.add_argument("--cache-dir", type=str, default="data")
    args = parser.parse_args()

    download_subset(max_interactions=args.max_interactions, cache_dir=args.cache_dir)
    print("Download complete.")
