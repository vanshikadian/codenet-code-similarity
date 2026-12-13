#!/bin/bash
# Submit the whole pipeline in one go. Slurm starts each job by itself as soon as the jobs it needs
# have finished successfully, so you can log out after this.
#   cd ~/cse881/lexstruct/slurm && bash submit_all.sh
# Cancel everything it submitted:  scancel $(cat submitted_jobs.txt)
set -euo pipefail
cd "$(dirname "$0")"

submit() {  # submit <file> [dependency job ids...]; prints the new job id
  local file=$1
  shift
  local dep=()
  if [ $# -gt 0 ]; then dep=(--dependency="afterok:$(IFS=:; echo "$*")"); fi
  sbatch --parsable "${dep[@]}" "$file" | cut -d';' -f1
}

j10=$(submit 10_features_cpu.sbatch)
j15=$(submit 15_lssi_cpu.sbatch "$j10")
j20=$(submit 20_lexstruct_tune_cpu.sbatch "$j15")
j21=$(submit 21_lexstruct_test_cpu.sbatch "$j20")
j30=$(submit 30_codebert_frozen_gpu.sbatch "$j10")
j31=$(submit 31_codebert_supcon_gpu.sbatch "$j10")
j32=$(submit 32_struct_supcon_gpu.sbatch "$j10")
j40=$(submit 40_hybrid_cpu.sbatch "$j20" "$j30" "$j31" "$j32")

echo "$j10 $j15 $j20 $j21 $j30 $j31 $j32 $j40" > submitted_jobs.txt
cat <<EOF
Submitted 8 jobs (ids saved in slurm/submitted_jobs.txt):
  $j10  features (CPU)                 starts now
  $j15  LSSI encoder (CPU)             after $j10
  $j20  tune on validation (CPU)       after $j15
  $j21  test evaluation (CPU)          after $j20
  $j30  frozen CodeBERT (GPU)          after $j10
  $j31  fine-tuned CodeBERT (GPU)      after $j10
  $j32  structure-aware model (GPU)    after $j10
  $j40  final combined table (CPU)     after $j20 $j30 $j31 $j32
Check progress with:  squeue -u \$USER
EOF
