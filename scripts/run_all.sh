#!/usr/bin/env bash
# Run the full training pipeline sequentially.
# Each model script can be re-run independently with custom args.
#
# Approximate runtime with default settings: ~60-120 min.
# Increase --n-trials for more thorough hyperparameter search.
#
# Usage:
#   ./scripts/run_all.sh
#   ./scripts/run_all.sh --n-trials 20 --feedback-type social
#
# Environment: uv (https://github.com/astral-sh/uv)

set -euo pipefail

N_TRIALS=${N_TRIALS:-8}          # default Optuna trials per model (fusion/slices use fixed sweep)
FEEDBACK=${FEEDBACK:-any}         # training feedback type
K=${K:-10}                        # evaluation cutoff
CACHE=${CACHE:-data}
RESULTS=${RESULTS:-results}

# Allow overriding via positional-style env vars: N_TRIALS=20 ./scripts/run_all.sh
for arg in "$@"; do
  case $arg in
    --n-trials=*) N_TRIALS="${arg#*=}" ;;
    --n-trials)   shift; N_TRIALS="$1" ;;
    --feedback-type=*) FEEDBACK="${arg#*=}" ;;
    --feedback-type)   shift; FEEDBACK="$1" ;;
  esac
done

PY="uv run python"
COMMON="--cache-dir $CACHE --results-dir $RESULTS --n-trials $N_TRIALS --k $K --feedback-type $FEEDBACK"

echo "========================================================"
echo "  VK-LSVD Recommendation Pipeline"
echo "  n_trials=$N_TRIALS  feedback=$FEEDBACK  k=$K"
echo "========================================================"
date

# ── Step 0: Regenerate splits with new signal columns ─────────────────────
echo ""
echo "[0/9] Regenerating data splits (adding signal columns) …"
$PY scripts/02_split.py --cache-dir $CACHE --force

# ── Step 1: Extract feature matrices ──────────────────────────────────────
echo ""
echo "[1/9] Building content feature matrices …"
$PY scripts/04_embeddings.py --cache-dir $CACHE

# ── Step 2: ALS ───────────────────────────────────────────────────────────
echo ""
echo "[2/9] Training ALS …"
$PY scripts/03_als.py $COMMON

# ── Step 3: BPR ───────────────────────────────────────────────────────────
echo ""
echo "[3/9] Training BPR …"
$PY scripts/03_bpr.py $COMMON

# ── Step 4: LightFM variants ──────────────────────────────────────────────
echo ""
echo "[4/9] LightFM — pure CF …"
$PY scripts/05_lightfm_cf.py $COMMON

echo ""
echo "[5/9] LightFM — item metadata …"
$PY scripts/05_lightfm_item_meta.py $COMMON

echo ""
echo "[6/9] LightFM — user metadata …"
$PY scripts/05_lightfm_user_meta.py $COMMON

echo ""
echo "[7/9] LightFM — VK embeddings …"
$PY scripts/05_lightfm_vk_emb.py $COMMON

echo ""
echo "[8/9] LightFM — all features …"
$PY scripts/05_lightfm_all.py $COMMON

# ── Step 5: Content KNN ───────────────────────────────────────────────────
echo ""
echo "[8b/9] Content KNN …"
$PY scripts/06_content_knn.py $COMMON --n-trials 12

# ── Step 6: LightGBM boosting ─────────────────────────────────────────────
echo ""
echo "[8c/9] LightGBM (collaborative features) …"
$PY scripts/07_boosting.py $COMMON

echo ""
echo "[8d/9] LightGBM + content features …"
$PY scripts/07_boosting.py $COMMON --use-content

# ── Step 7: Fusion ────────────────────────────────────────────────────────
echo ""
echo "[8e/9] Score fusion: ALS + Content KNN (alpha sweep) …"
$PY scripts/09_fusion.py --cache-dir $CACHE --results-dir $RESULTS --k $K \
    --feedback-type $FEEDBACK --alpha-steps 21

# ── Step 8: Content KNN embedding slices ─────────────────────────────────
echo ""
echo "[8f/9] Content KNN embedding slice analysis …"
$PY scripts/10_content_knn_slices.py --cache-dir $CACHE --results-dir $RESULTS \
    --k $K --feedback-type $FEEDBACK

# ── Step 9: Report ────────────────────────────────────────────────────────
echo ""
echo "[9/9] Generating report and charts …"
$PY scripts/08_report.py --results-dir $RESULTS --k $K

echo ""
echo "========================================================"
echo "  Pipeline complete."
date
echo "  Charts saved to: $RESULTS/"
echo "========================================================"
