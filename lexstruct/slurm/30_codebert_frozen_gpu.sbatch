#!/bin/bash
# Frozen (not fine-tuned) CodeBERT under the identical protocol: mean pooling over non-special
# tokens, 512 tokens, the original input text (comments/docstrings blanked). Reports validation and
# test metrics and saves embeddings for fusion. SKIP this job if you reuse existing
# embeddings (embeddings/mean.npy + program_ids.json) via DENSE=... in jobs 20/40.
# Cost: one forward pass over 234,989 programs (~10-15 min on one V100 in fp16).
#SBATCH --job-name=codebert-frozen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
# Extra options for the Python command, e.g. after a CUDA out-of-memory error:
#   sbatch --export=ALL,EXTRA_ARGS="--eval-batch 128" 30_codebert_frozen_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv

python -m lexstruct.neural.train --inputs "$WORK/inputs" --kind canonical \
    --memberships "$MEMBERSHIPS" --splits "$SPLITS" --model microsoft/codebert-base --local-files-only \
    --epochs 0 --fp16 --eval-batch 256 --out "$WORK/runs/codebert_frozen" ${EXTRA_ARGS:-}
echo "done $(date)"
