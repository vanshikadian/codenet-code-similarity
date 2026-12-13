#!/bin/bash
# Supervised-contrastive fine-tuning of CodeBERT on the 400 DEVELOPMENT problems (the fair
# "trained CodeBERT" baseline): original input text, random P x K batches, 2 epochs, epoch chosen by
# validation MAP, test reported once. Budget: ~1,840 steps of 128 sequences (<=320 tokens, fp16)
# + 2 corpus embedding passes; expected ~50-70 min on one V100.
#SBATCH --job-name=codebert-supcon
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --output=%x-%j.out
# Extra options for the Python command, e.g. after a CUDA out-of-memory error:
#   sbatch --export=ALL,EXTRA_ARGS=--grad-checkpointing 31_codebert_supcon_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv

python -m lexstruct.neural.train --inputs "$WORK/inputs" --kind canonical \
    --memberships "$MEMBERSHIPS" --splits "$SPLITS" --model microsoft/codebert-base --local-files-only \
    --epochs 2 --batch-problems 32 --per-problem 4 --max-len-train 320 --lr 2e-5 --temperature 0.05 \
    --fp16 --skip-initial-eval --out "$WORK/runs/codebert_supcon" ${EXTRA_ARGS:-}
echo "done $(date)"
