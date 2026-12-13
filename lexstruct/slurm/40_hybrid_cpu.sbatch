#!/bin/bash
# Add transformer encoders from the GPU jobs to the frozen method. For each one, on VALIDATION only:
# its weight (grid up to 32x the method's total weight, without QE), then whether the method's query
# expansion is kept for that combination (only if it raises validation MAP). Then everything is
# evaluated once on TEST (each combination with and without QE; the validation choice is recorded in
# summary_test.json as "selected_combinations"), with problem-level paired bootstrap CIs.
# Writes $WORK/runs/lexstruct/$FINAL/ (default final/). Settings via sbatch --export=ALL,...:
#   DENSE  "name=path name=path ..." of GPU runs to add (default: the three runs of jobs 30-32)
#   FINAL  output folder name under $WORK/runs/lexstruct (default final)
# Measured on HPCC: ~1 h for three encoders (validation ~30 min, test ~32 min).
#SBATCH --job-name=lexstruct-hybrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env

RUN="$WORK/runs/lexstruct"
OUT="$RUN/${FINAL:-final}"
COMMON=(--tfidf "$WORK/tfidf" --memberships "$MEMBERSHIPS" --splits "$SPLITS")
DENSE="${DENSE:-codebert_frozen=$WORK/runs/codebert_frozen codebert_supcon=$WORK/runs/codebert_supcon unixcoder_struct=$WORK/runs/unixcoder_struct}"
mkdir -p "$OUT"
# shellcheck disable=SC2086  # DENSE is a space-separated list
python -m lexstruct.run hybrid "${COMMON[@]}" --selected "$RUN/selected.json" --out "$OUT" --dense $DENSE
# shellcheck disable=SC2086
python -m lexstruct.run evaluate "${COMMON[@]}" --selected "$OUT/selected_hybrid.json" --split test \
    --out "$OUT" --dense $DENSE
cat "$OUT/table_test.csv"
echo "done $(date)"
