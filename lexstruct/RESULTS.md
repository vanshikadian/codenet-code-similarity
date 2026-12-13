# Results

All numbers below are read from run outputs by `scripts/make_results.py`. Unless marked otherwise, the queries of one split are ranked against the full retrieval corpus of 226,989 programs (all 800 problems). Metrics follow the project's `evaluate.py` (seed-881 corpus permutation, stable sort, full-ranking AP and reciprocal rank). Splits: 400 development problems (training), 200 validation problems (every choice), 200 test problems (evaluated once, frozen settings).

## Summary (test split: 2,000 queries of 200 unseen problems, all 226,989 corpus programs)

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

Paired differences against fine-tuned CodeBERT (95 % problem-level bootstrap intervals, 1,000 resamples, seed 881):

| Method | ΔMAP | ΔP@1 | ΔMRR |
|---|---|---|---|
| LSSI + sparse views + query expansion (ours, CPU-only final) | -0.0222 [-0.0408, -0.0007] | -0.0065 [-0.0165, +0.0030] | -0.0078 [-0.0164, +0.0007] |
| LSSI encoder alone (ours, CPU-trained) | -0.0743 [-0.0943, -0.0504] | +0.0110 [+0.0025, +0.0210] | +0.0085 [+0.0011, +0.0164] |
| UniXcoder, structure-aware fine-tuning (ours, V100) | +0.0830 [+0.0716, +0.0975] | +0.0235 [+0.0155, +0.0335] | +0.0197 [+0.0136, +0.0275] |
| CPU method + CodeBERT, fine-tuned (V100) | +0.0664 [+0.0572, +0.0762] | +0.0075 [-0.0005, +0.0155] | +0.0039 [-0.0020, +0.0102] |
| CPU method + UniXcoder, structure-aware fine-tuning (ours, V100) | +0.1122 [+0.0994, +0.1269] | +0.0195 [+0.0115, +0.0300] | +0.0140 [+0.0074, +0.0224] |

* CPU method + CodeBERT, fine-tuned (V100): query expansion kept on validation; without it the same combination reaches MAP 0.8414, P@1 0.9770 and MRR 0.9831 on test (with it: 0.8621, 0.9730, 0.9765).
* CPU method + UniXcoder, structure-aware fine-tuning (ours, V100): query expansion kept on validation; without it the same combination reaches MAP 0.8947, P@1 0.9915 and MRR 0.9935 on test (with it: 0.9079, 0.9850, 0.9865).
* Same base model, our recipe (normalized code + hard batches) vs the plain recipe, test: CodeBERT: MAP 0.8285 vs 0.7957, +0.0328 [+0.0260, +0.0411]; UniXcoder, seed 881: MAP 0.8787 vs 0.8577, +0.0211 [+0.0153, +0.0269]; UniXcoder, seed 882: MAP 0.8773 vs 0.8582, +0.0191 [+0.0138, +0.0248] (training script's evaluation; details in the GPU section).

## The CPU-only method on test (frozen settings, evaluated once)

| Metric | Ours, final | LSSI encoder alone | Baseline hybrid (masked + AST) | TF-IDF masked (baseline) | Final − baseline hybrid [95 % CI] |
|---|---:|---:|---:|---:|---|
| MAP | 0.7735 | 0.7214 | 0.2296 | 0.2215 | +0.5438 [+0.5205, +0.5681] |
| P@1 | 0.9590 | 0.9765 | 0.8250 | 0.8260 | +0.1340 [+0.1150, +0.1555] |
| P@10 | 0.9526 | 0.9582 | 0.7191 | 0.7152 | – |
| MRR | 0.9648 | 0.9811 | 0.8613 | 0.8624 | +0.1035 [+0.0876, +0.1209] |

Without query expansion the same method reaches MAP 0.7324 and P@1 0.9710: expansion was kept because it raised validation MAP (the rule fixed before testing), and it costs some precision at rank 1 (section 9).

Control with a corpus of non-development problems only (no program of a training problem among the candidates): final MAP 0.8182 vs baseline hybrid 0.2799, so the gain does not come from having trained on the distractors' problems.

Differences are paired, with 95 % problem-level bootstrap intervals. For context, frozen CodeBERT (mean pooling) reached P@1 0.5553 and MAP 0.0522 in the proposal's Table 2 (all 8,000 queries, section 1; a different query set, so not a paired comparison).

## 1. Reproduction of the proposal's Table 2 (all 8,000 queries)

| View — source | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw — reproduced (this code) | 0.7216 | 0.6567 | 0.6198 | 0.0026 | 0.0117 | 0.0220 | 0.7800 | 0.2042 |
| masked — reproduced (this code) | 0.8100 | 0.7412 | 0.6952 | 0.0029 | 0.0131 | 0.0246 | 0.8492 | 0.2169 |
| ast — reproduced (this code) | 0.7308 | 0.6340 | 0.5744 | 0.0026 | 0.0112 | 0.0204 | 0.7828 | 0.1411 |
| raw — proposal Table 2 | 0.7216 | 0.6567 | 0.6198 | 0.0026 | 0.0117 | 0.0220 | 0.7800 | 0.2042 |
| masked — proposal Table 2 | 0.8100 | 0.7412 | 0.6952 | 0.0029 | 0.0131 | 0.0246 | 0.8492 | 0.2169 |
| ast — proposal Table 2 | 0.7308 | 0.6340 | 0.5744 | 0.0026 | 0.0112 | 0.0204 | 0.7828 | 0.1411 |
| CodeBERT (mean pooling) — proposal Table 2 (frozen, all 8,000 queries; not recomputed) | 0.5553 | 0.4397 | 0.3762 | 0.0020 | 0.0078 | 0.0134 | 0.6250 | 0.0522 |
| CodeBERT ([CLS]) — proposal Table 2 (frozen, all 8,000 queries; not recomputed) | 0.5295 | 0.4093 | 0.3438 | 0.0019 | 0.0073 | 0.0122 | 0.6073 | 0.0429 |

Frozen CodeBERT is listed as the proposal reports it (all 8,000 queries, including the development problems); this table does not recompute it. Job `30_codebert_frozen_gpu.sbatch` produces its test-split row.

## 2. Validation: feature families and normalization stages, one view at a time (2,000 queries)

Suffixes: `_np` = `ast.unparse` only, `_pr` = + unused-template pruning, `_nm` = + fast-I/O canonicalization, helper inlining and constant folding.

| View | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw (baseline) | 0.7040 | 0.6316 | 0.5970 | 0.0025 | 0.0112 | 0.0212 | 0.7623 | 0.1947 |
| masked (baseline) | 0.7980 | 0.7213 | 0.6742 | 0.0028 | 0.0128 | 0.0238 | 0.8363 | 0.2105 |
| masked, unparse-normalized | 0.8250 | 0.7513 | 0.7044 | 0.0029 | 0.0133 | 0.0249 | 0.8576 | 0.2547 |
| masked, + template pruning | 0.8520 | 0.7798 | 0.7344 | 0.0030 | 0.0138 | 0.0260 | 0.8853 | 0.2713 |
| masked, full normalization | 0.8610 | 0.7934 | 0.7453 | 0.0030 | 0.0140 | 0.0264 | 0.8925 | 0.2802 |
| API-aware masking | 0.7735 | 0.7062 | 0.6625 | 0.0027 | 0.0125 | 0.0234 | 0.8177 | 0.2156 |
| API-aware, unparse-normalized | 0.7920 | 0.7280 | 0.6871 | 0.0028 | 0.0129 | 0.0243 | 0.8319 | 0.2527 |
| API-aware, + template pruning | 0.8310 | 0.7620 | 0.7205 | 0.0029 | 0.0135 | 0.0255 | 0.8695 | 0.2690 |
| API-aware, full normalization | 0.8455 | 0.7793 | 0.7384 | 0.0030 | 0.0138 | 0.0261 | 0.8815 | 0.2814 |
| AST (baseline) | 0.7105 | 0.6216 | 0.5622 | 0.0025 | 0.0110 | 0.0199 | 0.7656 | 0.1358 |
| WL AST subtrees | 0.7350 | 0.6612 | 0.6097 | 0.0026 | 0.0117 | 0.0216 | 0.7893 | 0.1826 |
| WL AST subtrees, pruned | 0.7705 | 0.6953 | 0.6405 | 0.0027 | 0.0123 | 0.0227 | 0.8259 | 0.1944 |
| WL AST subtrees, full normalization | 0.7805 | 0.7122 | 0.6597 | 0.0028 | 0.0126 | 0.0233 | 0.8349 | 0.2028 |
| literals (strings + folded numbers) | 0.4100 | 0.3877 | 0.3752 | 0.0015 | 0.0069 | 0.0134 | 0.4678 | 0.2104 |
| identifier sub-words | 0.1275 | 0.0924 | 0.0769 | 0.0004 | 0.0016 | 0.0027 | 0.1653 | 0.0124 |

## 3. Validation: learned index (LSSI) and its shuffled-label control

Features: masked_nm (×1), wl_nm (×0.5), lit (×0.5); 524,288 hash buckets → 128 dimensions; SupCon τ = 0.05; 12 epochs, epoch 8 selected on validation MAP. Trained on development problems only.

| Model | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LSSI, development-problem labels | 0.9660 | 0.9529 | 0.9409 | 0.0034 | 0.0168 | 0.0332 | 0.9770 | 0.6928 |
| Control: labels shuffled across development programs (masked_nm, wl_nm, lit; 4 epochs) | 0.8270 | 0.7558 | 0.7045 | 0.0029 | 0.0134 | 0.0249 | 0.8659 | 0.1975 |

## 4. Validation: selected configuration

* Baseline hybrid (masked + AST): α = 0.8 chosen on validation MAP.
* Fusion weights (coordinate ascent from `lssi` = 1 on the pooled top-1000 candidates of every view): api_nm 0.01, lit 0.02, raw 0.2, lssi 1; weight 0 for masked_nm, wl_nm.
* Query expansion: depth 1000, m 20, α 1, β 2 (grid: depth ∈ {500, 1000}; m ∈ {3, 5, 10, 20}; alpha ∈ {1, 3}; beta ∈ {0.25, 0.5, 1, 2}). The selected depth, m, beta are the largest value(s) in the grid, so larger expansions might raise validation MAP further.

| Configuration (validation, exact) | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline hybrid: masked + AST (α on validation) | 0.7985 | 0.7268 | 0.6797 | 0.0028 | 0.0129 | 0.0240 | 0.8384 | 0.2147 |
| LSSI + sparse views (ours) | 0.9620 | 0.9561 | 0.9438 | 0.0034 | 0.0169 | 0.0333 | 0.9754 | 0.7061 |
| LSSI + sparse views + query expansion (ours, CPU-only final) | 0.9475 | 0.9452 | 0.9423 | 0.0033 | 0.0167 | 0.0333 | 0.9560 | 0.7501 |

## 5. Validation: contribution of each component (leave one out, other weights fixed, no QE)

| Configuration | weight removed | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP | ΔMAP | ΔP@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full (no QE) | – | 0.9620 | 0.9561 | 0.9438 | 0.0034 | 0.0169 | 0.0333 | 0.9754 | 0.7061 | +0.0000 | +0.0000 |
| without API-aware, full normalization | 0.01 | 0.9620 | 0.9561 | 0.9441 | 0.0034 | 0.0169 | 0.0333 | 0.9754 | 0.7060 | -0.0000 | +0.0000 |
| without literals (strings + folded numbers) | 0.02 | 0.9640 | 0.9558 | 0.9435 | 0.0034 | 0.0169 | 0.0333 | 0.9764 | 0.7036 | -0.0025 | +0.0020 |
| without raw (baseline) | 0.2 | 0.9680 | 0.9551 | 0.9409 | 0.0034 | 0.0169 | 0.0332 | 0.9785 | 0.6974 | -0.0087 | +0.0060 |
| without LSSI encoder | 1 | 0.7470 | 0.6872 | 0.6558 | 0.0026 | 0.0122 | 0.0232 | 0.8008 | 0.2653 | -0.4408 | -0.2150 |

## 6. Test: frozen settings, evaluated once (2,000 queries of 200 unseen problems)

2,000 queries × 226,989 candidate programs.

| Method | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF raw tokens (baseline) | 0.7520 | 0.6873 | 0.6505 | 0.0027 | 0.0123 | 0.0233 | 0.8032 | 0.2120 |
| TF-IDF masked tokens (baseline) | 0.8260 | 0.7582 | 0.7152 | 0.0030 | 0.0136 | 0.0256 | 0.8624 | 0.2215 |
| TF-IDF AST features (baseline) | 0.7570 | 0.6507 | 0.5912 | 0.0027 | 0.0116 | 0.0212 | 0.8039 | 0.1489 |
| Baseline hybrid: masked + AST (α on validation) | 0.8250 | 0.7602 | 0.7191 | 0.0030 | 0.0136 | 0.0257 | 0.8613 | 0.2296 |
| LSSI encoder alone (ours, CPU-trained) | 0.9765 | 0.9656 | 0.9582 | 0.0035 | 0.0173 | 0.0343 | 0.9811 | 0.7214 |
| Sparse views fused, no encoder (ours) | 0.7885 | 0.7388 | 0.7064 | 0.0028 | 0.0132 | 0.0253 | 0.8352 | 0.2866 |
| LSSI + sparse views (ours) | 0.9710 | 0.9612 | 0.9543 | 0.0035 | 0.0172 | 0.0341 | 0.9789 | 0.7324 |
| LSSI + sparse views + query expansion (ours, CPU-only final) | 0.9590 | 0.9556 | 0.9526 | 0.0034 | 0.0171 | 0.0341 | 0.9648 | 0.7735 |

Paired differences (problem-level cluster bootstrap, 1,000 resamples, seed 881, 95 % CI):

| Comparison | Metric | Difference | 95 % CI |
|---|---|---:|---|
| LSSI encoder alone (ours, CPU-trained) vs TF-IDF masked tokens (baseline) | map | +0.4999 | [+0.4757, +0.5233] |
| LSSI encoder alone (ours, CPU-trained) vs TF-IDF masked tokens (baseline) | precision@1 | +0.1505 | [+0.1315, +0.1715] |
| LSSI encoder alone (ours, CPU-trained) vs TF-IDF masked tokens (baseline) | mrr | +0.1187 | [+0.1032, +0.1353] |
| LSSI encoder alone (ours, CPU-trained) vs Baseline hybrid: masked + AST (α on validation) | map | +0.4918 | [+0.4677, +0.5157] |
| LSSI encoder alone (ours, CPU-trained) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | +0.1515 | [+0.1320, +0.1740] |
| LSSI encoder alone (ours, CPU-trained) vs Baseline hybrid: masked + AST (α on validation) | mrr | +0.1198 | [+0.1046, +0.1374] |
| Sparse views fused, no encoder (ours) vs TF-IDF masked tokens (baseline) | map | +0.0651 | [+0.0513, +0.0803] |
| Sparse views fused, no encoder (ours) vs TF-IDF masked tokens (baseline) | precision@1 | -0.0375 | [-0.0605, -0.0180] |
| Sparse views fused, no encoder (ours) vs TF-IDF masked tokens (baseline) | mrr | -0.0272 | [-0.0455, -0.0124] |
| Sparse views fused, no encoder (ours) vs Baseline hybrid: masked + AST (α on validation) | map | +0.0569 | [+0.0427, +0.0734] |
| Sparse views fused, no encoder (ours) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | -0.0365 | [-0.0605, -0.0155] |
| Sparse views fused, no encoder (ours) vs Baseline hybrid: masked + AST (α on validation) | mrr | -0.0261 | [-0.0449, -0.0104] |
| LSSI + sparse views (ours) vs TF-IDF masked tokens (baseline) | map | +0.5109 | [+0.4886, +0.5324] |
| LSSI + sparse views (ours) vs TF-IDF masked tokens (baseline) | precision@1 | +0.1450 | [+0.1270, +0.1640] |
| LSSI + sparse views (ours) vs TF-IDF masked tokens (baseline) | mrr | +0.1165 | [+0.1016, +0.1326] |
| LSSI + sparse views (ours) vs Baseline hybrid: masked + AST (α on validation) | map | +0.5027 | [+0.4802, +0.5250] |
| LSSI + sparse views (ours) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | +0.1460 | [+0.1270, +0.1655] |
| LSSI + sparse views (ours) vs Baseline hybrid: masked + AST (α on validation) | mrr | +0.1176 | [+0.1023, +0.1342] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs TF-IDF masked tokens (baseline) | map | +0.5520 | [+0.5284, +0.5759] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs TF-IDF masked tokens (baseline) | precision@1 | +0.1330 | [+0.1145, +0.1535] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs TF-IDF masked tokens (baseline) | mrr | +0.1024 | [+0.0868, +0.1186] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs Baseline hybrid: masked + AST (α on validation) | map | +0.5438 | [+0.5205, +0.5681] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | +0.1340 | [+0.1150, +0.1555] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs Baseline hybrid: masked + AST (α on validation) | mrr | +0.1035 | [+0.0876, +0.1209] |

## 7. Test, control: corpus restricted to programs of non-development problems

2,000 queries × 113,149 candidate programs.

| Method | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF raw tokens (baseline) | 0.7990 | 0.7417 | 0.7099 | 0.0029 | 0.0133 | 0.0254 | 0.8418 | 0.2651 |
| TF-IDF masked tokens (baseline) | 0.8635 | 0.8058 | 0.7682 | 0.0031 | 0.0144 | 0.0275 | 0.8925 | 0.2698 |
| TF-IDF AST features (baseline) | 0.8030 | 0.7071 | 0.6530 | 0.0029 | 0.0126 | 0.0234 | 0.8429 | 0.1917 |
| Baseline hybrid: masked + AST (α on validation) | 0.8645 | 0.8088 | 0.7722 | 0.0031 | 0.0145 | 0.0277 | 0.8937 | 0.2799 |
| LSSI encoder alone (ours, CPU-trained) | 0.9785 | 0.9713 | 0.9651 | 0.0035 | 0.0174 | 0.0345 | 0.9833 | 0.7720 |
| Sparse views fused, no encoder (ours) | 0.8310 | 0.7899 | 0.7651 | 0.0030 | 0.0141 | 0.0274 | 0.8694 | 0.3534 |
| LSSI + sparse views (ours) | 0.9800 | 0.9698 | 0.9643 | 0.0035 | 0.0173 | 0.0345 | 0.9850 | 0.7824 |
| LSSI + sparse views + query expansion (ours, CPU-only final) | 0.9680 | 0.9644 | 0.9631 | 0.0035 | 0.0172 | 0.0345 | 0.9720 | 0.8182 |

Paired differences (problem-level cluster bootstrap, 1,000 resamples, seed 881, 95 % CI):

| Comparison | Metric | Difference | 95 % CI |
|---|---|---:|---|
| LSSI encoder alone (ours, CPU-trained) vs TF-IDF masked tokens (baseline) | map | +0.5022 | [+0.4788, +0.5246] |
| LSSI encoder alone (ours, CPU-trained) vs TF-IDF masked tokens (baseline) | precision@1 | +0.1150 | [+0.0985, +0.1340] |
| LSSI encoder alone (ours, CPU-trained) vs TF-IDF masked tokens (baseline) | mrr | +0.0908 | [+0.0772, +0.1055] |
| LSSI encoder alone (ours, CPU-trained) vs Baseline hybrid: masked + AST (α on validation) | map | +0.4921 | [+0.4682, +0.5145] |
| LSSI encoder alone (ours, CPU-trained) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | +0.1140 | [+0.0980, +0.1325] |
| LSSI encoder alone (ours, CPU-trained) vs Baseline hybrid: masked + AST (α on validation) | mrr | +0.0896 | [+0.0766, +0.1043] |
| Sparse views fused, no encoder (ours) vs TF-IDF masked tokens (baseline) | map | +0.0836 | [+0.0679, +0.1005] |
| Sparse views fused, no encoder (ours) vs TF-IDF masked tokens (baseline) | precision@1 | -0.0325 | [-0.0540, -0.0140] |
| Sparse views fused, no encoder (ours) vs TF-IDF masked tokens (baseline) | mrr | -0.0231 | [-0.0391, -0.0090] |
| Sparse views fused, no encoder (ours) vs Baseline hybrid: masked + AST (α on validation) | map | +0.0735 | [+0.0571, +0.0911] |
| Sparse views fused, no encoder (ours) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | -0.0335 | [-0.0560, -0.0140] |
| Sparse views fused, no encoder (ours) vs Baseline hybrid: masked + AST (α on validation) | mrr | -0.0243 | [-0.0414, -0.0091] |
| LSSI + sparse views (ours) vs TF-IDF masked tokens (baseline) | map | +0.5126 | [+0.4900, +0.5342] |
| LSSI + sparse views (ours) vs TF-IDF masked tokens (baseline) | precision@1 | +0.1165 | [+0.1010, +0.1340] |
| LSSI + sparse views (ours) vs TF-IDF masked tokens (baseline) | mrr | +0.0925 | [+0.0796, +0.1068] |
| LSSI + sparse views (ours) vs Baseline hybrid: masked + AST (α on validation) | map | +0.5024 | [+0.4797, +0.5243] |
| LSSI + sparse views (ours) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | +0.1155 | [+0.0995, +0.1325] |
| LSSI + sparse views (ours) vs Baseline hybrid: masked + AST (α on validation) | mrr | +0.0913 | [+0.0782, +0.1049] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs TF-IDF masked tokens (baseline) | map | +0.5485 | [+0.5247, +0.5717] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs TF-IDF masked tokens (baseline) | precision@1 | +0.1045 | [+0.0885, +0.1230] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs TF-IDF masked tokens (baseline) | mrr | +0.0795 | [+0.0659, +0.0940] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs Baseline hybrid: masked + AST (α on validation) | map | +0.5383 | [+0.5147, +0.5616] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs Baseline hybrid: masked + AST (α on validation) | precision@1 | +0.1035 | [+0.0865, +0.1215] |
| LSSI + sparse views + query expansion (ours, CPU-only final) vs Baseline hybrid: masked + AST (α on validation) | mrr | +0.0783 | [+0.0640, +0.0925] |

## 8. Test: fixed hand-crafted views, one at a time (no learning, no tuning)

The normalization ladder and the other normalized views on the 2,000 test queries, each against all 226,989 corpus programs.

| View | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| masked (baseline) | 0.8260 | 0.7582 | 0.7152 | 0.0030 | 0.0136 | 0.0256 | 0.8624 | 0.2215 |
| masked, unparse-normalized | 0.8510 | 0.7905 | 0.7524 | 0.0030 | 0.0142 | 0.0269 | 0.8816 | 0.2822 |
| masked, + template pruning | 0.8850 | 0.8240 | 0.7863 | 0.0032 | 0.0147 | 0.0281 | 0.9124 | 0.3029 |
| masked, full normalization | 0.8870 | 0.8320 | 0.7957 | 0.0032 | 0.0149 | 0.0285 | 0.9148 | 0.3110 |
| API-aware, full normalization | 0.8875 | 0.8291 | 0.7889 | 0.0032 | 0.0148 | 0.0282 | 0.9155 | 0.3087 |
| WL AST subtrees, full normalization | 0.8255 | 0.7444 | 0.6921 | 0.0029 | 0.0133 | 0.0247 | 0.8660 | 0.2242 |
| literals (strings + folded numbers) | 0.4645 | 0.4486 | 0.4328 | 0.0017 | 0.0080 | 0.0154 | 0.5318 | 0.2473 |

Paired differences against the baseline masked view (problem-level bootstrap, 95 % CI):

| View | Metric | Difference | 95 % CI |
|---|---|---:|---|
| masked, unparse-normalized | map | +0.0606 | [+0.0501, +0.0725] |
| masked, unparse-normalized | precision@1 | +0.0250 | [+0.0165, +0.0335] |
| masked, unparse-normalized | mrr | +0.0192 | [+0.0130, +0.0258] |
| masked, + template pruning | map | +0.0814 | [+0.0704, +0.0940] |
| masked, + template pruning | precision@1 | +0.0590 | [+0.0485, +0.0705] |
| masked, + template pruning | mrr | +0.0500 | [+0.0408, +0.0604] |
| masked, full normalization | map | +0.0895 | [+0.0782, +0.1024] |
| masked, full normalization | precision@1 | +0.0610 | [+0.0495, +0.0740] |
| masked, full normalization | mrr | +0.0523 | [+0.0428, +0.0633] |
| API-aware, full normalization | map | +0.0872 | [+0.0755, +0.0996] |
| API-aware, full normalization | precision@1 | +0.0615 | [+0.0455, +0.0770] |
| API-aware, full normalization | mrr | +0.0531 | [+0.0405, +0.0650] |
| WL AST subtrees, full normalization | map | +0.0027 | [-0.0124, +0.0165] |
| WL AST subtrees, full normalization | precision@1 | -0.0005 | [-0.0220, +0.0210] |
| WL AST subtrees, full normalization | mrr | +0.0035 | [-0.0137, +0.0206] |
| literals (strings + folded numbers) | map | +0.0258 | [-0.0134, +0.0674] |
| literals (strings + folded numbers) | precision@1 | -0.3615 | [-0.4110, -0.3130] |
| literals (strings + folded numbers) | mrr | -0.3306 | [-0.3777, -0.2866] |

## 9. Test: what each stage adds (paired over the same 2,000 queries)

Each row compares a stage with the one before it; 95 % problem-level bootstrap intervals (1,000 resamples, seed 881), computed from the per-query files.

| Stage | ΔMAP [95 % CI] | ΔP@1 [95 % CI] | ΔMRR [95 % CI] |
|---|---|---|---|
| code normalization (masked view) | +0.0895 [+0.0782, +0.1024] | +0.0610 [+0.0495, +0.0740] | +0.0523 [+0.0428, +0.0633] |
| learned index (LSSI) over normalized features | +0.4104 [+0.3849, +0.4342] | +0.0895 [+0.0735, +0.1060] | +0.0664 [+0.0542, +0.0789] |
| adding the sparse views (raw, literals, API-aware) | +0.0110 [+0.0068, +0.0150] | -0.0055 [-0.0125, +0.0010] | -0.0022 [-0.0065, +0.0016] |
| query expansion | +0.0411 [+0.0359, +0.0458] | -0.0120 [-0.0210, -0.0035] | -0.0141 [-0.0218, -0.0073] |

## 10. Transformers fine-tuned on HPCC (one V100 each)

Supervised contrastive fine-tuning on the 400 development problems (2 epochs, 32 problems × 4 programs per batch, ≤320 tokens, lr 2e-5, τ 0.05, fp16); epoch chosen on validation MAP; test reported once. Numbers from the training script's own evaluation (same corpus, metrics and tie-breaking).

| Run | Base model | Training text → retrieval text | Hard batches | Seed | Epoch chosen | Val MAP | Test MAP | Test P@1 |
|---|---|---|---|---:|---:|---:|---:|---:|
| `codebert_frozen` | codebert-base | canonical → canonical | no | 881 | no training | 0.0459 | 0.0513 | 0.5560 |
| `codebert_supcon` | codebert-base | canonical → canonical | no | 881 | 2 of 2 | 0.7834 | 0.7957 | 0.9655 |
| `codebert_struct` | codebert-base | canonical,normalized → normalized | yes | 881 | 2 of 2 | 0.8175 | 0.8285 | 0.9780 |
| `unixcoder_frozen` | unixcoder-base | canonical → canonical | no | 881 | no training | 0.2077 | 0.2420 | 0.7815 |
| `unixcoder_plain` | unixcoder-base | canonical → canonical | no | 881 | 2 of 2 | 0.8512 | 0.8577 | 0.9855 |
| `unixcoder_plain_s882` | unixcoder-base | canonical → canonical | no | 882 | 2 of 2 | 0.8528 | 0.8582 | 0.9835 |
| `unixcoder_norm` | unixcoder-base | canonical,normalized → normalized | no | 881 | 2 of 2 | 0.8643 | 0.8722 | 0.9880 |
| `unixcoder_hard` | unixcoder-base | canonical → canonical | yes | 881 | 2 of 2 | 0.8572 | 0.8636 | 0.9835 |
| `unixcoder_struct` | unixcoder-base | canonical,normalized → normalized | yes | 881 | 2 of 2 | 0.8679 | 0.8787 | 0.9890 |
| `unixcoder_struct_s882` | unixcoder-base | canonical,normalized → normalized | yes | 882 | 2 of 2 | 0.8692 | 0.8773 | 0.9890 |

The training script evaluates on the GPU. Re-evaluating the same embeddings on the CPU (job 40) moves single-query APs by at most 0.0032 (near-tied scores) and the means by at most 0.0015; comparisons with CPU-evaluated methods use the CPU numbers, comparisons between GPU runs use these.

Paired test differences between runs (95 % problem-level bootstrap intervals):

| Comparison | ΔMAP | ΔP@1 | ΔMRR |
|---|---|---|---|
| base model without training: UniXcoder vs CodeBERT | +0.1907 [+0.1706, +0.2110] | +0.2255 [+0.2025, +0.2495] | +0.2058 [+0.1866, +0.2254] |
| base model, plain recipe: UniXcoder vs CodeBERT | +0.0620 [+0.0518, +0.0733] | +0.0200 [+0.0130, +0.0290] | +0.0165 [+0.0111, +0.0237] |
| our recipe on UniXcoder (normalized code + hard batches) | +0.0211 [+0.0153, +0.0269] | +0.0035 [-0.0010, +0.0085] | +0.0032 [+0.0002, +0.0067] |
| our recipe on UniXcoder, second seed | +0.0191 [+0.0138, +0.0248] | +0.0055 [+0.0015, +0.0105] | +0.0038 [+0.0006, +0.0075] |
| our recipe on CodeBERT | +0.0328 [+0.0260, +0.0411] | +0.0125 [+0.0075, +0.0190] | +0.0114 [+0.0072, +0.0168] |
| normalized code only (UniXcoder) | +0.0146 [+0.0107, +0.0190] | +0.0025 [-0.0010, +0.0065] | +0.0021 [-0.0003, +0.0050] |
| hard batches only (UniXcoder) | +0.0059 [+0.0021, +0.0103] | -0.0020 [-0.0065, +0.0020] | -0.0013 [-0.0037, +0.0010] |
| seed noise: plain recipe, seed 882 vs 881 | +0.0006 [-0.0024, +0.0032] | -0.0020 [-0.0050, +0.0010] | -0.0011 [-0.0031, +0.0006] |
| seed noise: our recipe, seed 882 vs 881 | -0.0014 [-0.0040, +0.0010] | +0.0000 [-0.0035, +0.0035] | -0.0004 [-0.0026, +0.0017] |

The same comparisons on validation MAP (where every choice was made): base model without training: UniXcoder vs CodeBERT +0.1619; base model, plain recipe: UniXcoder vs CodeBERT +0.0678; our recipe on UniXcoder (normalized code + hard batches) +0.0167; our recipe on UniXcoder, second seed +0.0164; our recipe on CodeBERT +0.0341; normalized code only (UniXcoder) +0.0130; hard batches only (UniXcoder) +0.0059; seed noise: plain recipe, seed 882 vs 881 +0.0016; seed noise: our recipe, seed 882 vs 881 +0.0013.

## 11. Test: the CPU method combined with each transformer

Score = CPU method + λ × cosine similarity of the transformer's embeddings; λ chosen on validation MAP without query expansion, from a grid of multiples of the method's total weight.

* CodeBERT, fine-tuned (V100): λ = 2.46; query expansion kept on validation.
* UniXcoder, structure-aware fine-tuning (ours, V100): λ = 4.92; query expansion kept on validation.

| Method | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TF-IDF raw tokens (baseline) | 0.7520 | 0.6873 | 0.6505 | 0.0027 | 0.0123 | 0.0233 | 0.8032 | 0.2120 |
| TF-IDF masked tokens (baseline) | 0.8260 | 0.7582 | 0.7152 | 0.0030 | 0.0136 | 0.0256 | 0.8624 | 0.2215 |
| TF-IDF AST features (baseline) | 0.7570 | 0.6507 | 0.5912 | 0.0027 | 0.0116 | 0.0212 | 0.8039 | 0.1489 |
| Baseline hybrid: masked + AST (α on validation) | 0.8250 | 0.7602 | 0.7191 | 0.0030 | 0.0136 | 0.0257 | 0.8613 | 0.2296 |
| LSSI encoder alone (ours, CPU-trained) | 0.9765 | 0.9656 | 0.9582 | 0.0035 | 0.0173 | 0.0343 | 0.9811 | 0.7214 |
| Sparse views fused, no encoder (ours) | 0.7885 | 0.7388 | 0.7064 | 0.0028 | 0.0132 | 0.0253 | 0.8352 | 0.2866 |
| LSSI + sparse views (ours) | 0.9710 | 0.9612 | 0.9543 | 0.0035 | 0.0172 | 0.0341 | 0.9789 | 0.7324 |
| LSSI + sparse views + query expansion (ours, CPU-only final) | 0.9590 | 0.9556 | 0.9526 | 0.0034 | 0.0171 | 0.0341 | 0.9648 | 0.7735 |
| CodeBERT, fine-tuned (V100) | 0.9655 | 0.9582 | 0.9517 | 0.0035 | 0.0171 | 0.0340 | 0.9726 | 0.7957 |
| CPU method without QE + CodeBERT, fine-tuned (V100) | 0.9770 | 0.9738 | 0.9701 | 0.0035 | 0.0174 | 0.0347 | 0.9831 | 0.8414 |
| CPU method + CodeBERT, fine-tuned (V100) | 0.9730 | 0.9709 | 0.9683 | 0.0035 | 0.0174 | 0.0346 | 0.9765 | 0.8621 |
| UniXcoder, structure-aware fine-tuning (ours, V100) | 0.9890 | 0.9855 | 0.9821 | 0.0035 | 0.0176 | 0.0351 | 0.9923 | 0.8787 |
| CPU method without QE + UniXcoder, structure-aware fine-tuning (ours, V100) | 0.9915 | 0.9880 | 0.9845 | 0.0035 | 0.0177 | 0.0352 | 0.9935 | 0.8947 |
| CPU method + UniXcoder, structure-aware fine-tuning (ours, V100) | 0.9850 | 0.9851 | 0.9835 | 0.0035 | 0.0176 | 0.0352 | 0.9865 | 0.9079 |

## 12. Compute used on HPCC (from the job logs)

| Job (name-Slurm id) | Node | Minutes | GPU training speed |
|---|---|---:|---:|
| abl-codebert_struct-22402908 | nvl-003 | 28 | 1.69 steps/s |
| abl-unixcoder_frozen-22402894 | nvl-005 | 5 | – |
| abl-unixcoder_hard-22402907 | nvl-003 | 29 | 1.66 steps/s |
| abl-unixcoder_norm-22402896 | nvl-003 | 26 | 1.71 steps/s |
| abl-unixcoder_plain-22402895 | nvl-001 | 28 | 1.67 steps/s |
| abl-unixcoder_plain_s882-22402909 | nvl-003 | 28 | 1.68 steps/s |
| abl-unixcoder_struct_s882-22402910 | nvl-005 | 26 | 1.71 steps/s |
| codebert-frozen-22328107 | nvl-006 | 6 | – |
| codebert-supcon-22328108 | nvl-006 | 30 | 1.67 steps/s |
| lexstruct-features-22328103 | skl-100 | 20 | – |
| lexstruct-hybrid-22328110 | amr-190 | 61 | – |
| lexstruct-hybrid-22402911 | amr-194 | 62 | – |
| lexstruct-lssi-22328104 | skl-100 | 6 | – |
| lexstruct-test-22328106 | amr-190 | 41 | – |
| lexstruct-tune-22328105 | amr-191 | 46 | – |
| struct-supcon-22328109 | nvl-007 | 27 | 1.68 steps/s |

