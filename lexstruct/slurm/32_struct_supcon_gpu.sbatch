#!/bin/bash
# Structure-aware contrastive fine-tuning (our neural variant), same budget as job 31:
#   * inputs normalized like the *_nm views (fast-I/O idioms canonicalized, one-use helpers inlined,
#     constants folded, unused competitive-programming templates pruned, ast.unparse); during training
#     each program is shown either as original or normalized text (view augmentation);
#     KINDS=canonical,pruned EVAL_KIND=pruned gives the lighter normalization instead;
#   * half of the batches are "hard": groups of development problems that are nearest neighbours in
#     the lexical-structural (masked_nm) index, so the encoder must separate look-alike tasks.
# MODEL defaults to UniXcoder; run once more with MODEL=microsoft/codebert-base for the ablation
# against job 31 (same encoder, only our inputs/batches differ):
#   sbatch slurm/32_struct_supcon_gpu.sbatch
#   sbatch --export=ALL,MODEL=microsoft/codebert-base,TAG=codebert_struct slurm/32_struct_supcon_gpu.sbatch
#SBATCH --job-name=struct-supcon
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --mem=48G
#SBATCH --time=01:45:00
#SBATCH --output=%x-%j.out
# Extra options for the Python command, e.g. after a CUDA out-of-memory error:
#   sbatch --export=ALL,EXTRA_ARGS=--grad-checkpointing 32_struct_supcon_gpu.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv
MODEL="${MODEL:-microsoft/unixcoder-base}"
TAG="${TAG:-unixcoder_struct}"
KINDS="${KINDS:-canonical,normalized}"
EVAL_KIND="${EVAL_KIND:-normalized}"

python -m lexstruct.neural.train --inputs "$WORK/inputs" --kind "$KINDS" --eval-kind "$EVAL_KIND" \
    --memberships "$MEMBERSHIPS" --splits "$SPLITS" --model "$MODEL" --local-files-only \
    --hard-neighbours "$WORK/dev_problem_neighbours.json" --hard-fraction 0.5 \
    --epochs 2 --batch-problems 32 --per-problem 4 --max-len-train 320 --lr 2e-5 --temperature 0.05 \
    --fp16 --skip-initial-eval --out "$WORK/runs/$TAG" ${EXTRA_ARGS:-}
echo "done $(date)"
