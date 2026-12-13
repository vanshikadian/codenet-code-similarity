#!/bin/bash
# Second round: GPU ablation (7 short jobs) + the combination step re-run with query expansion decided
# on validation for each combination. Needs the first round's outputs in $WORK (runs/lexstruct,
# runs/codebert_supcon, runs/unixcoder_struct, inputs/, dev_problem_neighbours.json).
#   cd ~/cse881/lexstruct/slurm && bash submit_ablation.sh
# All 8 jobs are independent, so each starts as soon as a machine is free.
# Cancel everything it submitted:  scancel $(cat submitted_ablation_jobs.txt)
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
for need in "$WORK/runs/lexstruct/selected.json" "$WORK/runs/codebert_supcon/embeddings_best.npy" \
            "$WORK/runs/unixcoder_struct/embeddings_best.npy" "$WORK/dev_problem_neighbours.json" "$WORK/inputs"; do
  if [ ! -e "$need" ]; then
    echo "Missing $need: the first round (submit_all.sh) must have finished, and scratch files are deleted"
    echo "after 45 days without changes. Re-run submit_all.sh first if they are gone."
    exit 1
  fi
done

UNIX=microsoft/unixcoder-base
CODEBERT=microsoft/codebert-base
ids=()
# submit <TAG> <description> <MODEL> <KINDS> <HARD> <SEED> <EPOCHS>
# Settings travel as environment variables (sbatch passes the submitting environment to the job);
# --export=NAME=value would split KINDS=canonical,normalized at the comma.
submit() {
  local id limit=()
  if [ "$7" = "0" ]; then limit=(--time=00:20:00); fi  # no training: ~6 min, a short limit starts sooner
  id=$(TAG=$1 MODEL=$3 KINDS=$4 EVAL_KIND=${4##*,} HARD=$5 SEED=$6 EPOCHS=$7 \
       sbatch --parsable --job-name="abl-$1" ${limit[@]+"${limit[@]}"} 33_ablation_gpu.sbatch | cut -d';' -f1)
  ids+=("$id")
  printf '  %-10s %-24s %s\n' "$id" "$1" "$2"
}
echo "Submitted (ids saved in slurm/submitted_ablation_jobs.txt):"
#      TAG                    description                        MODEL      training text          HARD SEED EPOCHS
submit unixcoder_frozen      "UniXcoder, no training"            $UNIX      canonical              0    881  0
submit unixcoder_plain       "UniXcoder, plain recipe"           $UNIX      canonical              0    881  2
submit unixcoder_norm        "UniXcoder, + normalized code"      $UNIX      canonical,normalized   0    881  2
submit unixcoder_hard        "UniXcoder, + hard batches"         $UNIX      canonical              1    881  2
submit codebert_struct       "CodeBERT, + both (our recipe)"     $CODEBERT  canonical,normalized   1    881  2
submit unixcoder_plain_s882  "UniXcoder, plain, 2nd seed"        $UNIX      canonical              0    882  2
submit unixcoder_struct_s882 "UniXcoder, our recipe, 2nd seed"   $UNIX      canonical,normalized   1    882  2
id=$(FINAL=final_v2 \
     DENSE="codebert_supcon=$WORK/runs/codebert_supcon unixcoder_struct=$WORK/runs/unixcoder_struct" \
     sbatch --parsable 40_hybrid_cpu.sbatch | cut -d';' -f1)
ids+=("$id")
printf '  %-10s %-24s %s\n' "$id" "final_v2 (CPU)" "combinations, QE decided on validation"
echo "${ids[*]}" > submitted_ablation_jobs.txt
echo "Check progress with:  squeue -u \$USER"
