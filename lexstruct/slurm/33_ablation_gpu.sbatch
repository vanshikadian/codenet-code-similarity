#!/bin/bash
# One cell of the GPU ablation: which part of the structure-aware recipe helps, and how much is the
# base model? Same budget and settings as jobs 31/32 (2 epochs, 32 problems x 4 programs per batch,
# <=320 tokens, lr 2e-5, SupCon tau 0.05, fp16); epoch chosen on validation MAP; test reported once.
# Results go to $WORK/runs/$TAG (result.json, per_query_validation.csv, per_query_test.csv, embeddings).
# Settings, passed with sbatch --export=ALL,NAME=value,... (submit_ablation.sh submits the whole grid):
#   TAG        output folder name under $WORK/runs (required)
#   MODEL      microsoft/unixcoder-base (default) or microsoft/codebert-base
#   KINDS      training text: canonical (the original text) or canonical,normalized (each program shown
#              as original or normalized text, chosen at random per step)
#   EVAL_KIND  text embedded for retrieval: canonical or normalized (default: last of KINDS)
#   HARD       1 = half of the batches are groups of look-alike development problems (nearest neighbours
#              in the masked_nm index), 0 = random batches (default)
#   SEED       random seed (default 881)
#   EPOCHS     2 (default); 0 = no training, the pretrained model as it is
# Measured on a V100-SXM2-32GB: ~30 min per fine-tuning run, ~6 min with EPOCHS=0.
#SBATCH --job-name=ablation-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus=v100:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
source ./env.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv

TAG="${TAG:?set TAG, the output folder name under \$WORK/runs}"
MODEL="${MODEL:-microsoft/unixcoder-base}"
KINDS="${KINDS:-canonical}"
EVAL_KIND="${EVAL_KIND:-${KINDS##*,}}"
HARD="${HARD:-0}"
SEED="${SEED:-881}"
EPOCHS="${EPOCHS:-2}"
HARD_ARGS=()
if [ "$HARD" = "1" ]; then
  HARD_ARGS=(--hard-neighbours "$WORK/dev_problem_neighbours.json" --hard-fraction 0.5)
fi
echo "ablation $TAG: model=$MODEL train=$KINDS eval=$EVAL_KIND hard=$HARD seed=$SEED epochs=$EPOCHS"

python -m lexstruct.neural.train --inputs "$WORK/inputs" --kind "$KINDS" --eval-kind "$EVAL_KIND" \
    --memberships "$MEMBERSHIPS" --splits "$SPLITS" --model "$MODEL" --local-files-only \
    ${HARD_ARGS[@]+"${HARD_ARGS[@]}"} --seed "$SEED" \
    --epochs "$EPOCHS" --batch-problems 32 --per-problem 4 --max-len-train 320 --lr 2e-5 --temperature 0.05 \
    --fp16 --skip-initial-eval --out "$WORK/runs/$TAG" ${EXTRA_ARGS:-}
echo "done $(date)"
