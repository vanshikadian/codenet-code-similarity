#!/bin/bash
# Tune the full method on the 200 VALIDATION problems only: the baseline masked/AST hybrid alpha, the
# weights of the sparse views and of the LSSI encoder from job 15 (coordinate ascent), the query-
# expansion settings; then the leave-one-out contribution of each selected component (validation).
# Writes $WORK/runs/lexstruct/{selected.json, validation_summary.json, ablation_validation.csv}.
# Measured on 2 cores: ~35 min for tuning without the single-view table, +~13 min for that table,
# ~5 min for the ablation (sparse products are single-threaded, so more cores help little).
#SBATCH --job-name=lexstruct-tune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:15:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env

RUN="$WORK/runs/lexstruct"
COMMON=(--tfidf "$WORK/tfidf" --memberships "$MEMBERSHIPS" --splits "$SPLITS")
python -m lexstruct.run tune "${COMMON[@]}" --out "$RUN" \
    --views masked_nm api_nm wl_nm lit raw --dense lssi="$WORK/runs/lssi" --anchor lssi
python -m lexstruct.run ablate "${COMMON[@]}" --selected "$RUN/selected.json" --out "$RUN"
cat "$RUN/selected.json" "$RUN/ablation_validation.csv"
echo "done $(date)"
