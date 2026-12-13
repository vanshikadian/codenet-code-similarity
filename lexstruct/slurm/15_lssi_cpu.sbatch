#!/bin/bash
# LSSI: supervised linear encoder over the normalized lexical-structural TF-IDF features, trained with
# the supervised contrastive loss on the 400 DEVELOPMENT problems only; epoch chosen on VALIDATION MAP.
# Measured on 2 CPU cores: ~28 s per epoch, 12 epochs + 3 evaluations in ~10 min. No GPU needed.
#SBATCH --job-name=lexstruct-lssi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env

python -m lexstruct.neural.linear --tfidf "$WORK/tfidf" --memberships "$MEMBERSHIPS" --splits "$SPLITS" \
    --views '{"masked_nm": 1.0, "wl_nm": 0.5, "lit": 0.5}' \
    --buckets 524288 --dim 128 --epochs 12 --eval-every 4 --threads "$SLURM_CPUS_PER_TASK" \
    --out "$WORK/runs/lssi"
# negative control (problem labels shuffled across development programs): the loss stays at chance and
# the encoder stays a random projection of TF-IDF (validation MAP ~0.19 here, vs ~0.69 with real labels)
python -m lexstruct.neural.linear --tfidf "$WORK/tfidf" --memberships "$MEMBERSHIPS" --splits "$SPLITS" \
    --views '{"masked_nm": 1.0, "wl_nm": 0.5, "lit": 0.5}' \
    --buckets 524288 --dim 128 --epochs 4 --eval-every 4 --threads "$SLURM_CPUS_PER_TASK" \
    --permute-labels --out "$WORK/runs/lssi_shuffled_labels"
echo "done $(date)"
