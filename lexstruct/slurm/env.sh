# Shared settings for every job. Edit the paths below once, then `sbatch` the jobs from slurm/.
# All jobs `source slurm/env.sh`, so keep it next to the job files.

# Simplest layout: one folder (default ~/cse881) that holds
#   Project_CodeNet_Python800/   (the unpacked dataset: p00000/ ... p00799/)
#   memberships.json             (the project's file: 8,000 queries, 226,989 corpus programs)
#   problem_splits.json          (the project's seed-881 split: 400/200/200 problems)
#   lexstruct/                   (this code)
# If your files live elsewhere, change the matching line.
export PROJECT_ROOT="${PROJECT_ROOT:-$HOME/cse881}"
export SOURCE_ROOT="$PROJECT_ROOT/Project_CodeNet_Python800"
export MEMBERSHIPS="$PROJECT_ROOT/memberships.json"
export SPLITS="$PROJECT_ROOT/problem_splits.json"

# This repository (the folder that contains lexstruct/ and slurm/).
export LEXSTRUCT_HOME="${LEXSTRUCT_HOME:-$PROJECT_ROOT/lexstruct}"
# Large intermediate files (~15 GB: features ~5 GB, TF-IDF ~4 GB, ~0.7 GB per transformer model).
# Default: your scratch space (not backed up; files untouched for 45 days are deleted - copy results out).
export WORK="${WORK:-${SCRATCH:-/mnt/scratch/$USER}/lexstruct_work}"
# Hugging Face cache filled on a dev node by 00_setup_login_node.sh (jobs read it offline).
export HF_HOME="${HF_HOME:-$PROJECT_ROOT/hf_cache}"

# Conda environment created by 00_setup_login_node.sh.
export LEXSTRUCT_ENV="${LEXSTRUCT_ENV:-lexstruct}"

export PYTHONPATH="$LEXSTRUCT_HOME${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export TOKENIZERS_PARALLELISM=false

activate_env() {
  module purge >/dev/null 2>&1 || true
  # ICER recommends Miniforge3 (Conda/3 is the older Anaconda module)
  module load Miniforge3 >/dev/null 2>&1 || module load Conda/3 >/dev/null 2>&1 || true
  local strict=0
  case $- in *u*) strict=1; set +u ;; esac  # conda's own scripts read unset variables
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "$LEXSTRUCT_ENV"
  if [ "$strict" -eq 1 ]; then set -u; fi
  # compute nodes read the models cached by 00_setup_login_node.sh; never try the network there
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  mkdir -p "$WORK" "$WORK/logs"
  cd "$LEXSTRUCT_HOME"
  echo "host=$(hostname) python=$(python -c 'import platform; print(platform.python_version())') start=$(date)"
}
