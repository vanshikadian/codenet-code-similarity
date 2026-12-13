# Structure-aware semantic source-code similarity search

CSE 881 final project, Fall 2026 · Milad Rabizadeh, Vanshika Kadian, Xunlei Qian

Given one Python program, the system ranks a large collection so that programs solving the same task come
first, however differently they are written. We use the Python800 benchmark of IBM's Project CodeNet (800
problems with 300 accepted Python solutions each); two programs count as relevant when they solve the same
problem.

**Demo:** https://cse881-code-search.streamlit.app/ (code in [`website/`](website/), deployed from
https://github.com/miladrabi/cse881-code-search)

## Results

Test split: 2,000 queries from 200 problems never used for training or tuning, each ranked against all
226,989 corpus programs.

| Method | MAP | P@1 | P@10 | MRR |
|---|---:|---:|---:|---:|
| Baseline: masked tokens + AST, TF-IDF hybrid | 0.2296 | 0.8250 | 0.7191 | 0.8613 |
| CodeBERT, frozen | 0.0513 | 0.5545 | 0.3715 | 0.6210 |
| CodeBERT, fine-tuned (strong baseline) | 0.7957 | 0.9655 | 0.9517 | 0.9726 |
| Ours: LSSI + sparse views + query expansion | 0.7735 | 0.9590 | 0.9526 | 0.9648 |
| Ours: UniXcoder fine-tuned with our recipe | 0.8787 | 0.9890 | 0.9821 | 0.9923 |
| Ours: the two above combined | 0.9079 | 0.9850 | 0.9835 | 0.9865 |

[`lexstruct/RESULTS.md`](lexstruct/RESULTS.md) has every number: the reproduction of the proposal's
Table 2, validation ablations, controls, and paired 95% bootstrap intervals.

## Method in brief

1. **Normalize** each program's syntax tree: fast-input idioms become `input()`, one-line helper functions
   are inlined, constants are folded, and unused template code is pruned.
2. **Represent** it by several views, each weighted with TF-IDF fitted on the corpus only: masked tokens
   (1–3-grams), API-aware tokens, AST subtrees, literals and raw tokens.
3. **LSSI**, a learned index: a linear map from the hashed TF-IDF features to 128 numbers, trained with a
   supervised contrastive loss on the 400 development problems.
4. **Fuse** LSSI with a few sparse views and re-rank with query expansion; every weight is chosen on the
   validation problems.
5. **Transformers** (optional): CodeBERT or UniXcoder fine-tuned on normalized code with hard batches of
   look-alike problems, added to the fused score with a validation-chosen weight.

## Repository layout

```
README.md                         this file
DATASET.md                        the dataset: source, license, how to unpack it
Project_CodeNet_Python800.tar.gz  Python800: 240,000 programs (unpack before running anything)
memberships.json                  8,000 queries and 226,989 corpus programs left after cleaning
problem_splits.json               400 development / 200 validation / 200 test problems (seed 881)
reproduce_results.ipynb           the results in our report, with output
requirements.txt                  packages for the data cleaning step and the notebook
requirements-codebert.txt         extra packages for the frozen CodeBERT baseline
run_pipeline.py, configs/, src/   data cleaning, splits, TF-IDF baselines and frozen CodeBERT
tests/                            tests for the CodeBERT code

lexstruct/                        our method, its HPCC job scripts and results
  lexstruct/                      normalization, views, TF-IDF, LSSI, fusion, evaluation, transformer training,
                                  and the search engine of the website
  slurm/                          the HPCC jobs that produce every result
  scripts/make_results.py         writes RESULTS.md from the run outputs
  results/                        tables behind RESULTS.md
  README.md, RESULTS.md

website/                          the demo website (Streamlit): search the corpus, or compare two programs
```

## Reproducing

Unpack the dataset at the top of the repository first:

```bash
tar -xzf Project_CodeNet_Python800.tar.gz      # creates Project_CodeNet_Python800/
```

`memberships.json` and `problem_splits.json` fix the evaluation set: the 4,379 programs that Python 3
cannot read and 632 duplicates are removed, each problem gives 10 queries, and the problems are split by
seed 881.

**Data cleaning and baselines.** This removes the programs we could not parse and the duplicates, makes
the splits and runs the TF-IDF baselines. It needs Python 3.12.14. Run it from the top of the repository:

```bash
mkdir -p src/data
ln -s "$PWD/Project_CodeNet_Python800" src/data/Project_CodeNet_Python800
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py run --config configs/full_benchmark.json
```

The output is in `artifacts/full_benchmark/`.

**Results notebook.** `reproduce_results.ipynb` shows the results in our report. It reads the files saved
from our runs, so you do not need to run the whole pipeline first. Open it with Jupyter from the top folder.

**Our method.** See [`lexstruct/README.md`](lexstruct/README.md). On MSU HPCC, from the top of the
repository:

```bash
export PROJECT_ROOT=$PWD
cd lexstruct/slurm
bash 00_setup_login_node.sh     # once, on a development node with internet
bash submit_all.sh              # round 1: features, LSSI, tuning, test, transformers, combination
bash submit_ablation.sh         # round 2, after round 1: the transformer ablation
bash 99_collect_results.sh      # bundles the tables and job logs
```

**Website.** See [`website/README.md`](website/README.md). Its index is built after round 1 with
`cd lexstruct/slurm && sbatch 50_app_bundle_cpu.sbatch`; without a local index, the copy in `website/` downloads the published one.

## Data license

Python800 is part of Project CodeNet and is shared under the Community Data License Agreement – Permissive,
Version 2.0 (see [`DATASET.md`](DATASET.md)).
