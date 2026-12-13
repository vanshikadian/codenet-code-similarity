#!/bin/bash
# Feature extraction (all views, all normalization stages) + TF-IDF matrices + model input texts +
# hard-negative neighbours. Measured on 2 cores: extraction ~40 min (base/np/pr ~13 min, nm ~27 min),
# TF-IDF ~15 min, input texts ~15 min. With 16 cores expect ~20-25 min in total.
#SBATCH --job-name=lexstruct-features
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env

python -m lexstruct.extract --source-root "$SOURCE_ROOT" --memberships "$MEMBERSHIPS" \
    --out "$WORK/features" --workers "$SLURM_CPUS_PER_TASK" --families base np pr nm
python -m lexstruct.vectorize --features "$WORK/features" --memberships "$MEMBERSHIPS" --out "$WORK/tfidf" \
    --views raw masked ast api api_np api_pr api_nm masked_np masked_pr masked_nm wl wl_pr wl_nm lit ident
python -m lexstruct.neural.inputs --source-root "$SOURCE_ROOT" --memberships "$MEMBERSHIPS" \
    --out "$WORK/inputs" --workers "$SLURM_CPUS_PER_TASK"
python -m lexstruct.neural.neighbours --tfidf "$WORK/tfidf" --view masked_nm --splits "$SPLITS" \
    --out "$WORK/dev_problem_neighbours.json"
echo "done $(date)"
