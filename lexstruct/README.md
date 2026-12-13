# lexstruct — normalized lexical–structural retrieval with a learned linear index (Python800)

Milad's part of the CSE881 project: the lexical–structural similarity algorithm, tuned on the
development/validation problems, with per-feature-family ablations, a learned similarity component
that trains on CPU in minutes, and Slurm jobs for the transformer comparison on HPCC V100s.

It reads the project's shared files at the top of this repository as they are: `memberships.json` (8,000
queries, 226,989 corpus programs), `problem_splits.json` (seed 881: 400 development / 200 validation / 200 test
problems) and the `Project_CodeNet_Python800/` tree, which `tar -xzf Project_CodeNet_Python800.tar.gz` unpacks
there (see `../DATASET.md`). The evaluation code mirrors the project's `evaluate.py` (seed-881
corpus permutation, stable sort, full-ranking AP) and reproduces the proposal's Table 2 rows for raw,
masked and AST TF-IDF to four decimals on all eight metrics.

See `RESULTS.md` for every number (validation ablations, leakage checks, test tables, CIs).

## Headline (test split: 200 unseen problems, 2,000 queries, all 226,989 corpus programs)

Measured on MSU HPCC in two rounds (December 2026); `RESULTS.md` has every number with its source.

| Method | MAP | P@1 | P@10 | MRR |
|---|---:|---:|---:|---:|
| Baseline hybrid: masked + AST (α on validation) | 0.2296 | 0.8250 | 0.7191 | 0.8613 |
| CodeBERT, frozen (proposal baseline) | 0.0513 | 0.5545 | 0.3715 | 0.6210 |
| CodeBERT, fine-tuned (V100) | 0.7957 | 0.9655 | 0.9517 | 0.9726 |
| LSSI + sparse views + query expansion (ours, CPU-only final) | 0.7735 | 0.9590 | 0.9526 | 0.9648 |
| LSSI encoder alone (ours, CPU-trained) | 0.7214 | 0.9765 | 0.9582 | 0.9811 |
| UniXcoder, structure-aware fine-tuning (ours, V100) | 0.8787 | 0.9890 | 0.9821 | 0.9923 |
| CPU method + CodeBERT, fine-tuned (V100) | 0.8621 | 0.9730 | 0.9683 | 0.9765 |
| CPU method + UniXcoder, structure-aware fine-tuning (ours, V100) | 0.9079 | 0.9850 | 0.9835 | 0.9865 |

* **CPU only:** the CPU method (no GPU; LSSI trains in ~3 minutes on 4 cores) is roughly level with
  fine-tuned CodeBERT: 0.022 lower MAP, with P@1 and MRR differences within noise.
* **Our recipe helps transformers:** normalized code + hard batches mined with our lexical–structural
  index add +0.033 MAP to CodeBERT and +0.021 / +0.019 to UniXcoder (two seeds; changing only the seed
  moves MAP by < 0.002). Of the +0.083 MAP between structure-aware UniXcoder and fine-tuned CodeBERT,
  +0.062 comes from the base model and about +0.02 from our recipe. Code normalization is the larger
  part of the recipe (+0.015 alone), hard batches the smaller (+0.006).
* **Complementary:** adding the CPU method raises fine-tuned CodeBERT's MAP by +0.066 and structure-aware
  UniXcoder's by +0.029. Best system: MAP 0.9079 (weight and query expansion chosen on validation);
  without query expansion the same combination has the best P@1 (0.9915) and MRR (0.9935).

## Method

1. **Program normalization** (AST → AST, then `ast.unparse`):
   * fast-I/O canonicalization: `input = sys.stdin.readline`, `readline = sys.stdin.buffer.readline`,
     `def input(): return sys.stdin.readline().rstrip()`, `stdin.readline()` … → plain `input()`;
   * template inlining: one-expression helpers (`def MI(): return map(int, input().split())`,
     `I = lambda: int(input())`) are inlined at their call sites;
   * constant folding: `10**9+7`, `int(1e9+7)` and `1000000007` become one literal;
   * unused-template pruning (iterated): unused imports, never-called functions/classes, unused
     side-effect-free assignments, bare string statements (commented-out code);
   * one canonical formatting (quotes, parentheses, line breaks, number spelling).
   Competitive-programming templates make one author's solutions to *different* problems look alike;
   normalization removes them and keeps the task-specific code.
2. **Views** (TF-IDF with the project's settings, vocabulary/IDF fitted on the retrieval corpus only):
   `masked_nm` (identifier masking of the baseline, 1–3-grams, normalized code), `api_nm` (API-aware masking:
   mask only programmer-chosen names; keep builtins, imported modules/members with aliases resolved,
   library attributes/methods and keyword-argument names), `wl_nm` (Weisfeiler–Lehman AST subtrees of
   depth ≤ 2 whose labels carry API spellings and constant types), `lit` (normalized strings and
   constant-folded numbers), `raw`, plus the `masked`/`ast` baselines of the proposal.
3. **LSSI — learned lexical–structural semantic index** (`lexstruct/neural/linear.py`): a linear
   encoder z = normalize(x E) over the hashed TF-IDF features x of `masked_nm + wl_nm + lit`, trained
   with a supervised contrastive loss (P×K problem batches, τ = 0.05) on the 400 development problems
   only; epoch chosen on validation MAP. 12 epochs take ~6 minutes on 2 CPU cores (~11 minutes with the
   three validation passes). Features never seen in training keep their random initialization, so the
   index degrades to a random projection of TF-IDF for them instead of failing.
4. **Fusion**: score = w_lssi·cos(z_q, z_d) + Σ_v w_v·cos_v(q, d); weights by coordinate ascent on
   validation MAP (candidate pool = each view's top-1000 per query). Validation kept LSSI (1.0) plus raw
   tokens (0.2), literals (0.02) and API-aware tokens (0.01): identifier spellings, which LSSI never
   sees, are the most complementary signal.
5. **Two-stage query expansion** (optional, kept only if it raises validation MAP): the fused
   top-`depth` programs are re-scored with s'(q,j) = s(q,j) + β Σ_{i≤m} s(q,d_i)^α s(d_i,j) using the
   top-m programs d_i (label-free pseudo-relevance feedback over the corpus).
6. **Optional transformers (GPU track)**: supervised-contrastive fine-tuning of CodeBERT (fair trained
   baseline) and a structure-aware variant (UniXcoder, normalized inputs, hard-negative batches of
   look-alike development problems); each can be added to the fusion with a validation-chosen weight.

Suffixes: `_np` = `ast.unparse` only, `_pr` = pruning + unparse, `_nm` = full normalization.

## Protocol

* Training (LSSI, transformers) uses programs of the 400 **development** problems only.
* Every choice (views, weights, QE settings, epochs, dense weights) uses the 2,000 **validation**
  queries, each ranked against the full 226,989-program corpus.
* The 2,000 **test** queries (200 unseen problems) are evaluated once with frozen settings against
  the same full corpus; a control run restricts the corpus to programs of non-development problems
  (`--unseen-corpus`) so learned models cannot benefit from having seen the distractors' problems.
* Problem-level paired cluster bootstrap (1,000 resamples, seed 881) for differences.
* Leakage controls: training rows are asserted to contain no validation/test problem; a
  shuffled-label LSSI run (same code, labels permuted) is reported.

## Layout

```
lexstruct/features.py    tokenization, baseline views, API-aware masking, WL, literals, normalization
lexstruct/extract.py     parallel extraction of every view into hashed arrays (--families base np pr nm)
lexstruct/vectorize.py   TF-IDF matrices per view (corpus-fitted, proposal settings)
lexstruct/metrics.py     evaluation identical to the project's evaluate.py + paired bootstrap
lexstruct/retrieval.py   scoring, candidate pools, fusion, two-stage query expansion
lexstruct/tuning.py      validation-only coordinate ascent and QE grid
lexstruct/run.py         CLI: tune (validation) / ablate (leave-one-out, validation) /
                         views (fixed single views) / hybrid (transformer weight + QE, validation) /
                         evaluate (test, once)
scripts/make_results.py  writes RESULTS.md from the run outputs
lexstruct/search.py      search engine of the demo website (../website/): index bundle (build), check
results/                 validation/: inputs of RESULTS.md sections 1-2; tables/: frozen settings, test tables
                         and per-query metrics of the test evaluation
lexstruct/neural/linear.py      LSSI encoder (CPU)
lexstruct/neural/train.py       transformer SupCon fine-tuning + embedding + evaluation (GPU)
lexstruct/neural/inputs.py      canonical / pruned / normalized model inputs
lexstruct/neural/neighbours.py  nearest development problems for hard-negative batches
slurm/                   HPCC jobs (below); submit_all.sh = round 1, submit_ablation.sh = round 2,
                         99_collect_results.sh = results bundle, 50_app_bundle_cpu.sbatch = website index
```

## Running on HPCC (MSU ICER)

1. Clone this repository, unpack the dataset at its top level (`tar -xzf Project_CodeNet_Python800.tar.gz`)
   and point the jobs at it: `export PROJECT_ROOT=<path of the repository>` (default `~/cse881`; the paths
   are at the top of `slurm/env.sh`). Large intermediate files go to your scratch space
   (`$SCRATCH/lexstruct_work`, ~15 GB).
2. Once, on a development node (`ssh dev-amd20`, needs internet, ~15–30 min):
   `cd $PROJECT_ROOT/lexstruct/slurm && bash 00_setup_login_node.sh` (conda env `lexstruct` with the
   project's pinned versions; downloads CodeBERT and UniXcoder).
3. `bash submit_all.sh`: submits the 8 jobs below with their dependencies (ids saved in
   `slurm/submitted_jobs.txt`; cancel all with `scancel $(cat submitted_jobs.txt)`).
4. Watch with `squeue -u $USER`; each job writes `<job-name>-<jobid>.out` in `slurm/`.
5. When `squeue` shows none of them: `bash 99_collect_results.sh` writes
   `~/lexstruct_results.tar.gz` (tables, per-query metrics, logs; a few MB).
6. Round 2, after round 1 has finished: `bash submit_ablation.sh` submits 8 independent jobs (7 GPU runs
   of `33_ablation_gpu.sbatch`, ~30 min each, plus job 40 again into `runs/lexstruct/final_v2`); then
   `bash 99_collect_results.sh` again. The GPU runs form a small factorial design:

   | run | base model | training text → retrieval text | hard batches | seed |
   |---|---|---|---|---:|
   | `codebert_supcon` (round 1) | CodeBERT | canonical → canonical | no | 881 |
   | `codebert_struct` | CodeBERT | canonical + normalized → normalized | yes | 881 |
   | `unixcoder_frozen` | UniXcoder, no training | canonical | – | – |
   | `unixcoder_plain` | UniXcoder | canonical → canonical | no | 881 |
   | `unixcoder_norm` | UniXcoder | canonical + normalized → normalized | no | 881 |
   | `unixcoder_hard` | UniXcoder | canonical → canonical | yes | 881 |
   | `unixcoder_struct` (round 1) | UniXcoder | canonical + normalized → normalized | yes | 881 |
   | `unixcoder_plain_s882`, `unixcoder_struct_s882` | UniXcoder | as above | as above | 882 |

| job | resources | --time | measured on HPCC | what it does |
|---|---|---|---:|---|
| `10_features_cpu.sbatch` | 16 CPU, 48 GB | 1:00 | 20 min | all views and normalization stages, TF-IDF, model inputs, hard-negative neighbours |
| `15_lssi_cpu.sbatch` | 4 CPU, 24 GB | 0:45 | 6 min | LSSI encoder + shuffled-label control |
| `20_lexstruct_tune_cpu.sbatch` | 4 CPU, 32 GB | 1:15 | 46 min | tune on validation, leave-one-out ablation on validation |
| `21_lexstruct_test_cpu.sbatch` | 4 CPU, 32 GB | 1:15 | 41 min | evaluate once on test (+ unseen-corpus control, single views) |
| `30_codebert_frozen_gpu.sbatch` | 1×V100 | 0:45 | 6 min | frozen CodeBERT, identical protocol |
| `31_codebert_supcon_gpu.sbatch` | 1×V100 | 1:45 | 30 min | fine-tuned CodeBERT: the fair trained baseline |
| `32_struct_supcon_gpu.sbatch` | 1×V100 | 1:45 | 27 min | structure-aware fine-tuning (UniXcoder; CodeBERT via `MODEL=`) |
| `40_hybrid_cpu.sbatch` | 8 CPU, 64 GB | 1:30 | 61–62 min | add transformers (weight and QE chosen on validation); final test table |
| `33_ablation_gpu.sbatch` | 1×V100 | 1:00 | 26–29 min | round 2: one cell of the GPU ablation (settings via environment variables) |

Order (what `submit_all.sh` does): 10 → 15 → 20 → 21; 30, 31 and 32 after 10; 40 after 20, 30, 31
and 32.

To add frozen CodeBERT embeddings computed elsewhere (`mean.npy` + `program_ids.json`):
`sbatch --export=ALL,DENSE="codebert_team=$PROJECT_ROOT/artifacts/<exp>/embeddings" 21_lexstruct_test_cpu.sbatch`.

## Demo website

The demo website (Streamlit) is in `../website/`. It runs at https://cse881-code-search.streamlit.app/, deployed
from https://github.com/miladrabi/cse881-code-search. It loads an index bundle that
`sbatch slurm/50_app_bundle_cpu.sbatch` builds after round 1 (`$WORK/app_bundle.tar`, ~1.4 GB); the copy in
`../website/` downloads the published bundle from that repository's latest release.

## Running locally

```bash
export PYTHONPATH=$PWD
python -m lexstruct.extract   --source-root ../Project_CodeNet_Python800 --memberships ../memberships.json --out work/features --workers 8
python -m lexstruct.vectorize --features work/features --memberships ../memberships.json --out work/tfidf \
       --views raw masked ast masked_nm api_nm wl_nm lit
python -m lexstruct.neural.linear --tfidf work/tfidf --memberships ../memberships.json --splits ../problem_splits.json --out runs/lssi \
       --views '{"masked_nm": 1.0, "wl_nm": 0.5, "lit": 0.5}' --epochs 12 --eval-every 4
python -m lexstruct.run tune --tfidf work/tfidf --memberships ../memberships.json --splits ../problem_splits.json --out runs/lexstruct \
       --views masked_nm api_nm wl_nm lit raw --dense lssi=runs/lssi --anchor lssi
python -m lexstruct.run ablate --tfidf work/tfidf --memberships ../memberships.json --splits ../problem_splits.json \
       --selected runs/lexstruct/selected.json --out runs/lexstruct
python -m lexstruct.run evaluate --tfidf work/tfidf --memberships ../memberships.json --splits ../problem_splits.json \
       --selected runs/lexstruct/selected.json --split test --out runs/lexstruct
python scripts/make_results.py --run runs/lexstruct --lssi runs/lssi --out RESULTS.md
```

Python ≥ 3.12 (developed on 3.13.18 with numpy 2.5 / scipy 1.18; written to work with the project's pins).
All 234,989 programs pass every view (0 extraction failures, 0 normalization failures).
