#!/bin/bash
# One-shot TEST evaluation of the frozen settings from job 20 (200 unseen problems, 2,000 queries,
# all 226,989 corpus programs), with problem-level paired bootstrap CIs, then the control run whose
# corpus holds only programs of non-development problems (learned components never saw them).
# Optional: DENSE="codebert_frozen=$PROJECT_ROOT/artifacts/<exp>/embeddings" adds existing
# frozen CodeBERT embeddings (mean.npy + program_ids.json) to the test table without a GPU job.
# Measured on 2 cores: ~20 min for the main table, ~15 min for the control, ~15 min for the views.
#SBATCH --job-name=lexstruct-test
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
python -m lexstruct.run evaluate "${COMMON[@]}" --selected "$RUN/selected.json" --split test --out "$RUN" \
    ${DENSE:+--dense $DENSE}
python -m lexstruct.run evaluate "${COMMON[@]}" --selected "$RUN/selected.json" --split test --out "$RUN" \
    --unseen-corpus
# fixed hand-crafted views alone on test (normalization ladder; nothing is tuned here)
python -m lexstruct.run views "${COMMON[@]}" --split test --out "$RUN" \
    --views masked masked_np masked_pr masked_nm api_nm wl_nm lit
cat "$RUN/table_test.csv" "$RUN/table_test_unseen_corpus.csv" "$RUN/table_test_views.csv"
echo "done $(date)"
