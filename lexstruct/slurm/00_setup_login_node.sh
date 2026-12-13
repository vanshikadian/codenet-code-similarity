#!/bin/bash
# Run ONCE on a development node such as dev-amd20 (needs internet, ~15-30 min): creates the conda
# environment "lexstruct" and downloads CodeBERT and UniXcoder into $HF_HOME.
#   bash slurm/00_setup_login_node.sh
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh

module purge >/dev/null 2>&1 || true
module load Miniforge3 >/dev/null 2>&1 || module load Conda/3 >/dev/null 2>&1 || true
set +u  # conda's own scripts read unset variables
source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -E "^$LEXSTRUCT_ENV\s" >/dev/null; then
  conda create -y -n "$LEXSTRUCT_ENV" python=3.12
fi
conda activate "$LEXSTRUCT_ENV"
set -u
echo "Python: $(python --version) at $(command -v python)"
# Same pins as the project's requirements.txt and requirements-embeddings.txt.
pip install --upgrade pip
pip install numpy==2.3.5 scipy==1.16.3 scikit-learn==1.7.2 threadpoolctl==3.7.0
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.49.0 tokenizers==0.21.0 huggingface-hub==0.29.3 safetensors==0.5.3

mkdir -p "$HF_HOME"
python - <<'PY'
from transformers import AutoModel, AutoTokenizer
for name, revision in (("microsoft/codebert-base", "3b0952feddeffad0063f274080e3c23d75e7eb39"),
                       ("microsoft/unixcoder-base", None)):
    kwargs = {"revision": revision} if revision else {}
    AutoTokenizer.from_pretrained(name, **kwargs)
    AutoModel.from_pretrained(name, **kwargs)
    print("cached", name)
PY
python -c "import torch; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
echo "Setup done. Next: bash submit_all.sh (from the slurm/ folder)"
