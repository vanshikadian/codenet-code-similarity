#!/bin/bash
# Index bundle for the demo website (CPU only, ~20 minutes): TF-IDF vocabularies fitted on the corpus,
# the fused corpus matrix, the masked TF-IDF baseline, LSSI re-trained with the report's settings so that
# its embedding table is kept, and the source code of every program. Then it checks the bundle against
# the evaluation (same TF-IDF rows, same per-query results) and packs it as $WORK/app_bundle.tar (~1.4 GB).
# Needs the outputs of jobs 10 (features, tfidf), 20 (selected.json) and 40 (final results, optional).
#SBATCH --job-name=app-bundle
#SBATCH --time=00:50:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env
echo "host=$(hostname) python=$(python -c 'import platform; print(platform.python_version())') start=$(date)"

FINAL_DIR="$WORK/runs/lexstruct/${FINAL:-final_v2}"
[ -f "$FINAL_DIR/summary_test.json" ] || FINAL_DIR="$WORK/runs/lexstruct/final"
EXTRA=()
[ -f "$FINAL_DIR/summary_test.json" ] && EXTRA+=(--summary "$FINAL_DIR/summary_test.json")
[ -f "$FINAL_DIR/per_query_test.csv" ] && EXTRA+=(--per-query "$FINAL_DIR/per_query_test.csv")
[ -f "$WORK/runs/lssi/embeddings_best.npy" ] && EXTRA+=(--check-lssi "$WORK/runs/lssi")

python -m lexstruct.search build --features "$WORK/features" --memberships "$MEMBERSHIPS" --splits "$SPLITS" \
    --source-root "$SOURCE_ROOT" --selected "$WORK/runs/lexstruct/selected.json" \
    --out "$WORK/app_bundle" --threads "$SLURM_CPUS_PER_TASK" ${EXTRA[@]+"${EXTRA[@]}"}

CHECK=(--programs 300)
[ -f "$FINAL_DIR/per_query_test.csv" ] && CHECK+=(--per-query "$FINAL_DIR/per_query_test.csv" --queries 200)
python -m lexstruct.search check --bundle "$WORK/app_bundle" --tfidf "$WORK/tfidf" "${CHECK[@]}"

tar -C "$WORK" -cf "$WORK/app_bundle.tar" app_bundle
echo "done $(date): $WORK/app_bundle.tar ($(du -h "$WORK/app_bundle.tar" | cut -f1))"
