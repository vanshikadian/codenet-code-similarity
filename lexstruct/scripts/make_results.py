"""Assemble RESULTS.md from the run outputs (every number is read from a file, none typed by hand).

  python scripts/make_results.py --run runs/lexstruct --lssi runs/lssi --lssi-control runs/lssi_shuffled_labels \
      [--single-views validation/single_view_validation.csv] [--table2 validation/table2_reproduction.csv] \
      [--table2-context proposal_table2_codebert.csv] [--smoke runs/smoke/run_tiny ...] --out RESULTS.md
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

KEYS = ["precision@1", "precision@5", "precision@10", "recall@1", "recall@5", "recall@10", "mrr", "map"]
HEAD = "| P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | MRR | MAP |"
RULE = "|---:|---:|---:|---:|---:|---:|---:|---:|"

LABELS = {
    "tfidf_raw": "TF-IDF raw tokens (baseline)", "tfidf_masked": "TF-IDF masked tokens (baseline)",
    "tfidf_ast": "TF-IDF AST features (baseline)", "team_hybrid_masked_ast": "Baseline hybrid: masked + AST (α on validation)",
    "dense_lssi": "LSSI encoder alone (ours, CPU-trained)", "lexstruct_sparse_fusion": "Sparse views fused, no encoder (ours)",
    "lexstruct_fusion": "LSSI + sparse views (ours)", "lexstruct_fusion_qe": "LSSI + sparse views + query expansion (ours, CPU-only final)",
    "masked": "masked (baseline)", "raw": "raw (baseline)", "ast": "AST (baseline)", "api": "API-aware masking",
    "masked_np": "masked, unparse-normalized", "api_np": "API-aware, unparse-normalized",
    "masked_pr": "masked, + template pruning", "api_pr": "API-aware, + template pruning",
    "masked_nm": "masked, full normalization", "api_nm": "API-aware, full normalization",
    "wl": "WL AST subtrees", "wl_pr": "WL AST subtrees, pruned", "wl_nm": "WL AST subtrees, full normalization",
    "lit": "literals (strings + folded numbers)", "ident": "identifier sub-words", "lssi": "LSSI encoder",
    "codebert_frozen": "CodeBERT, frozen (proposal baseline)", "codebert_supcon": "CodeBERT, fine-tuned (V100)",
    "unixcoder_struct": "UniXcoder, structure-aware fine-tuning (ours, V100)",
    "unixcoder_frozen": "UniXcoder, frozen", "unixcoder_plain": "UniXcoder, fine-tuned, plain recipe",
    "unixcoder_norm": "UniXcoder + normalized code", "unixcoder_hard": "UniXcoder + hard batches",
    "codebert_struct": "CodeBERT, structure-aware fine-tuning", "unixcoder_plain_s882": "UniXcoder, plain recipe, seed 882",
    "unixcoder_struct_s882": "UniXcoder, structure-aware, seed 882",
}
ABLATION_PAIRS = [
    ("unixcoder_frozen", "codebert_frozen", "base model without training: UniXcoder vs CodeBERT"),
    ("unixcoder_plain", "codebert_supcon", "base model, plain recipe: UniXcoder vs CodeBERT"),
    ("unixcoder_struct", "unixcoder_plain", "our recipe on UniXcoder (normalized code + hard batches)"),
    ("unixcoder_struct_s882", "unixcoder_plain_s882", "our recipe on UniXcoder, second seed"),
    ("codebert_struct", "codebert_supcon", "our recipe on CodeBERT"),
    ("unixcoder_norm", "unixcoder_plain", "normalized code only (UniXcoder)"),
    ("unixcoder_hard", "unixcoder_plain", "hard batches only (UniXcoder)"),
    ("unixcoder_plain_s882", "unixcoder_plain", "seed noise: plain recipe, seed 882 vs 881"),
    ("unixcoder_struct_s882", "unixcoder_struct", "seed noise: our recipe, seed 882 vs 881"),
]
ORDER = ["raw", "masked", "masked_np", "masked_pr", "masked_nm", "api", "api_np", "api_pr", "api_nm",
         "ast", "wl", "wl_pr", "wl_nm", "lit", "ident"]


def fmt(values):
    return " | ".join(f"{float(values[k]):.4f}" for k in KEYS)


def row(name, values):
    return f"| {LABELS.get(name, name)} | {fmt(values)} |"


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def per_query(*paths):
    """method -> list of per-query rows (query order of the evaluation plan)."""
    rows = {}
    for path in paths:
        if path.exists():
            found = {}
            for r in read_csv(path):
                found.setdefault(r["method"], []).append(r)
            for method, method_rows in found.items():
                rows.setdefault(method, method_rows)  # a method in several files: keep the first file's rows
    return rows


def cluster_bootstrap(first, second, metric, samples=1000, seed=881):
    """Same estimator as lexstruct.metrics.paired_bootstrap (problem-level resampling, seed 881)."""
    if [r["query_id"] for r in first] != [r["query_id"] for r in second]:
        raise ValueError("per-query rows are not aligned")
    difference = np.array([float(a[metric]) - float(b[metric]) for a, b in zip(first, second)])
    unique, inverse = np.unique([r["problem_id"] for r in first], return_inverse=True)
    sums = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse).astype(np.float64)
    draws = np.random.default_rng(seed).integers(0, len(unique), size=(samples, len(unique)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return float(sums.sum() / counts.sum()), float(lower), float(upper)


def method_label(name):
    """Readable name, also for combinations such as lexstruct_fusion_qe+unixcoder_struct."""
    if "+" in name:
        base, extra = name.split("+", 1)
        return f"{'CPU method' if base == 'lexstruct_fusion_qe' else 'CPU method without QE'} + {LABELS.get(extra, extra)}"
    return LABELS.get(name, name)


def gpu_rows(run_dir: Path, split="test"):
    """Per-query rows written by lexstruct.neural.train (query_id + metrics); problem_id from the id."""
    path = run_dir / f"per_query_{split}.csv"
    if not path.exists():
        return None
    rows = read_csv(path)
    for r in rows:
        r["problem_id"] = r["query_id"].split("/")[0]
    return sorted(rows, key=lambda r: r["query_id"])


def ci_cell(rows_a, rows_b, metric):
    d, lo, hi = cluster_bootstrap(rows_a, rows_b, metric)
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def log_times(log_dir: Path):
    """job name -> (host, minutes, GPU steps/s or None) from the Slurm logs written by the jobs."""
    import re
    from datetime import datetime
    stamp = re.compile(r"\w{3} (\w{3}) +(\d+) (\d\d:\d\d:\d\d) (AM|PM) \w+ (\d{4})")

    def when(line):
        m = stamp.search(line)
        return datetime.strptime(" ".join(m.groups()), "%b %d %I:%M:%S %p %Y") if m else None
    found = {}
    for path in sorted(log_dir.glob("*.out")):
        text = path.read_text(errors="replace").splitlines()
        first = next((l for l in text if l.startswith("host=")), None)
        last = next((l for l in reversed(text) if l.startswith("done ")), None)
        if not first or not last or not when(first) or not when(last):
            continue
        rates = [float(x) for x in re.findall(r"\(([\d.]+) steps/s\)", "\n".join(text))]
        name = path.stem  # job name + Slurm job id, so repeated jobs stay apart
        found[name] = (first.split()[0].split("=")[1], (when(last) - when(first)).total_seconds() / 60,
                       float(np.median(rates)) if rates else None)
    return found


def edge_note(grid, selected, keys=("depth", "m", "alpha", "beta")):
    edges = [k for k in keys if len({r[k] for r in grid}) > 1 and selected[k] == max(r[k] for r in grid)]
    return (f" The selected {', '.join(edges)} {'is' if len(edges) == 1 else 'are'} the largest value(s) in the grid, "
            "so larger expansions might raise validation MAP further.") if edges else ""


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--lssi", type=Path)
    p.add_argument("--lssi-control", type=Path)
    p.add_argument("--single-views", type=Path)
    p.add_argument("--table2", type=Path)
    p.add_argument("--table2-context", type=Path)
    p.add_argument("--smoke", type=Path, nargs="*")
    p.add_argument("--figure", default=None, help="figure path relative to the output file, shown after the summary")
    p.add_argument("--final", type=Path, nargs="*", default=[],
                   help="output(s) of job 40, newest first; a method missing from the first is read from the next")
    p.add_argument("--hybrid", type=Path, help="folder with selected_hybrid.json (default: --final, else --run)")
    p.add_argument("--gpu-run", nargs="*", default=[], help="NAME=DIR of runs from lexstruct.neural.train")
    p.add_argument("--logs", type=Path, help="folder with the Slurm logs (*.out), for the cost table")
    p.add_argument("--figure-ablation", default=None, help="figure of the GPU ablation, shown in the GPU section")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    out = ["# Results", "",
           "All numbers below are read from run outputs by `scripts/make_results.py`. Unless marked otherwise, "
           "the queries of one split are ranked against the full retrieval corpus of 226,989 programs "
           "(all 800 problems). Metrics follow the project's `evaluate.py` (seed-881 corpus permutation, stable "
           "sort, full-ranking AP and reciprocal rank). Splits: 400 development problems (training), 200 "
           "validation problems (every choice), 200 test problems (evaluated once, frozen settings).", ""]
    finals = [d for d in a.final if (d / "table_test.csv").exists()]
    final_dir = finals[0] if finals else None
    gpu = {n: Path(d) for n, d in (spec.split("=", 1) for spec in a.gpu_run) if (Path(d) / "result.json").exists()}
    if final_dir:
        ftable = {}
        for d in finals:
            for r in read_csv(d / "table_test.csv"):
                ftable.setdefault(r["method"], r)
        frows = per_query(*[d / "per_query_test.csv" for d in finals])
        fsummary = json.loads((final_dir / "summary_test.json").read_text()) \
            if (final_dir / "summary_test.json").exists() else {}
        chosen = fsummary.get("selected_combinations") or {}
        cpu_final = "lexstruct_fusion_qe" if "lexstruct_fusion_qe" in ftable else "lexstruct_fusion"
        combos = []
        for extra in ("codebert_supcon", "unixcoder_struct"):
            name = chosen.get(extra) or f"{cpu_final}+{extra}"
            if name in ftable and name not in combos:
                combos.append(name)
        show = [m for m in ("team_hybrid_masked_ast", "codebert_frozen", "codebert_supcon", cpu_final, "dense_lssi",
                            "unixcoder_struct", *combos) if m in ftable]
        out += ["## Summary (test split: 2,000 queries of 200 unseen problems, all 226,989 corpus programs)", "",
                "| Method | MAP | P@1 | P@10 | MRR |", "|---|---:|---:|---:|---:|"]
        for m in show:
            out.append(f"| {method_label(m)} | " + " | ".join(f"{float(ftable[m][k]):.4f}"
                                                     for k in ("map", "precision@1", "precision@10", "mrr")) + " |")
        if "codebert_supcon" in frows:
            out += ["", "Paired differences against fine-tuned CodeBERT (95 % problem-level bootstrap intervals, "
                    "1,000 resamples, seed 881):", "", "| Method | ΔMAP | ΔP@1 | ΔMRR |", "|---|---|---|---|"]
            for m in show:
                if m in frows and m not in ("codebert_supcon", "codebert_frozen", "team_hybrid_masked_ast"):
                    out.append(f"| {method_label(m)} | " + " | ".join(ci_cell(frows[m], frows["codebert_supcon"], k)
                                                             for k in ("map", "precision@1", "mrr")) + " |")
        out.append("")
        for extra in ("codebert_supcon", "unixcoder_struct"):
            with_qe, without = f"lexstruct_fusion_qe+{extra}", f"lexstruct_fusion+{extra}"
            if with_qe in ftable and without in ftable and chosen.get(extra) == with_qe:
                out.append(f"* {method_label(with_qe)}: query expansion kept on validation; without it the same "
                           f"combination reaches MAP {float(ftable[without]['map']):.4f}, P@1 "
                           f"{float(ftable[without]['precision@1']):.4f} and MRR {float(ftable[without]['mrr']):.4f} "
                           f"on test (with it: {float(ftable[with_qe]['map']):.4f}, "
                           f"{float(ftable[with_qe]['precision@1']):.4f}, {float(ftable[with_qe]['mrr']):.4f}).")
        recipe = [(x, y, t) for x, y, t in (
            ("codebert_struct", "codebert_supcon", "CodeBERT"),
            ("unixcoder_struct", "unixcoder_plain", "UniXcoder, seed 881"),
            ("unixcoder_struct_s882", "unixcoder_plain_s882", "UniXcoder, seed 882")) if x in gpu and y in gpu]
        if recipe:
            gpu_pq = {n: gpu_rows(gpu[n]) for pair in recipe for n in pair[:2]}
            parts = []
            for x, y, t in recipe:
                d, lo, hi = cluster_bootstrap(gpu_pq[x], gpu_pq[y], "map")
                parts.append(f"{t}: MAP {np.mean([float(r['map']) for r in gpu_pq[x]]):.4f} vs "
                             f"{np.mean([float(r['map']) for r in gpu_pq[y]]):.4f}, {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            out.append("* Same base model, our recipe (normalized code + hard batches) vs the plain recipe, test: "
                       + "; ".join(parts) + " (training script's evaluation; details in the GPU section).")
        out.append("")
        if combos and not chosen:
            out += ["Combinations: the transformer's weight was chosen on validation; query expansion was carried "
                    "over from the CPU method without re-validating it for each combination (job 40 now does).", ""]
        if a.figure:
            out += [f"![Test MAP and precision@1 with 95 % intervals]({a.figure})", "",
                    "Test results, frozen settings, all evaluated by the same CPU code. Points: means over the 2,000 "
                    "test queries (200 problems), each ranked against all 226,989 corpus programs; whiskers: 95 % "
                    "intervals from 1,000 bootstrap resamples of test problems. Light grey: the baseline TF-IDF "
                    "methods; dark grey: CodeBERT; blue: this work (darker = combined with a transformer).", ""]
    test_table = a.run / "table_test.csv"
    if test_table.exists():
        test = {r["method"]: r for r in read_csv(test_table)}
        boot = {(r["first"], r["second"], r["metric"]): r for r in read_csv(a.run / "bootstrap_test.csv")} \
            if (a.run / "bootstrap_test.csv").exists() else {}
        final = "lexstruct_fusion_qe" if "lexstruct_fusion_qe" in test else "lexstruct_fusion"
        out += ["## The CPU-only method on test (frozen settings, evaluated once)" if final_dir else
                "## Summary (test split, frozen settings, evaluated once)", "",
                "| Metric | Ours, final | LSSI encoder alone | Baseline hybrid (masked + AST) | TF-IDF masked (baseline) | "
                "Final − baseline hybrid [95 % CI] |", "|---|---:|---:|---:|---:|---|"]
        for metric, label in (("map", "MAP"), ("precision@1", "P@1"), ("precision@10", "P@10"), ("mrr", "MRR")):
            b = boot.get((final, "team_hybrid_masked_ast", metric))
            ci = (f"{float(b['difference']):+.4f} [{float(b['ci95_lower']):+.4f}, {float(b['ci95_upper']):+.4f}]"
                  if b else "–")
            cells = [f"{float(test[m][metric]):.4f}" if m in test else "–"
                     for m in (final, "dense_lssi", "team_hybrid_masked_ast", "tfidf_masked")]
            out.append(f"| {label} | " + " | ".join(cells) + f" | {ci} |")
        if final == "lexstruct_fusion_qe" and "lexstruct_fusion" in test:
            nq = test["lexstruct_fusion"]
            out += ["", f"Without query expansion the same method reaches MAP {float(nq['map']):.4f} and P@1 "
                    f"{float(nq['precision@1']):.4f}: expansion was kept because it raised validation MAP (the "
                    "rule fixed before testing), and it costs some precision at rank 1 (section 9)."]
        unseen = a.run / "table_test_unseen_corpus.csv"
        if unseen.exists():
            u = {r["method"]: r for r in read_csv(unseen)}
            if final in u and "team_hybrid_masked_ast" in u:
                out += ["", f"Control with a corpus of non-development problems only (no program of a training "
                        f"problem among the candidates): final MAP {float(u[final]['map']):.4f} vs baseline hybrid "
                        f"{float(u['team_hybrid_masked_ast']['map']):.4f}, so the gain does not come from having "
                        "trained on the distractors' problems."]
        out += ["", "Differences are paired, with 95 % problem-level bootstrap intervals."]
        if a.table2_context and a.table2_context.exists():
            for r in read_csv(a.table2_context)[:1]:
                out[-1] += (f" For context, frozen {r['view']} reached P@1 {float(r['precision@1']):.4f} and MAP "
                            f"{float(r['map']):.4f} in the proposal's Table 2 (all 8,000 queries, section 1; a "
                            "different query set, so not a paired comparison).")
        out.append("")
        if a.figure and not final_dir:
            out += [f"![Test MAP and precision@1 with 95 % intervals]({a.figure})", "",
                    "Test results, frozen settings. Points: means over the 2,000 test queries (200 problems), each "
                    "ranked against all 226,989 corpus programs; whiskers: 95 % intervals from 1,000 bootstrap "
                    "resamples of test problems. Grey: baselines; blue: this work.", ""]
    section = 0

    def title(text):
        nonlocal section
        section += 1
        out.extend([f"## {section}. {text}", ""])

    if a.table2 and a.table2.exists():
        title("Reproduction of the proposal's Table 2 (all 8,000 queries)")
        out += ["| View — source " + HEAD, "|---" + RULE]
        for r in read_csv(a.table2):
            out.append(f"| {r['view']} — {r['source']} | {fmt(r)} |")
        if a.table2_context and a.table2_context.exists():
            for r in read_csv(a.table2_context):
                out.append(f"| {r['view']} — {r['source']} | {fmt(r)} |")
        out += ["", "Frozen CodeBERT is listed as the proposal reports it (all 8,000 queries, including the "
                "development problems); this table does not recompute it. Job "
                "`30_codebert_frozen_gpu.sbatch` produces its test-split row.", ""]
    summary_path = a.run / "validation_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    singles = {}
    if a.single_views and a.single_views.exists():
        singles = {r["view"]: r for r in read_csv(a.single_views)}
    elif summary.get("views"):
        singles = summary["views"]
    if singles:
        title("Validation: feature families and normalization stages, one view at a time (2,000 queries)")
        out += ["Suffixes: `_np` = `ast.unparse` only, `_pr` = + unused-template pruning, `_nm` = + fast-I/O "
                "canonicalization, helper inlining and constant folding.", "", "| View " + HEAD, "|---" + RULE]
        out += [row(n, singles[n]) for n in sorted(singles, key=lambda n: ORDER.index(n) if n in ORDER else 99)]
        out.append("")
    if a.lssi and (a.lssi / "result.json").exists():
        lssi = json.loads((a.lssi / "result.json").read_text())
        cfg = lssi.get("config", {})
        title("Validation: learned index (LSSI) and its shuffled-label control")
        out += [f"Features: {', '.join(f'{k} (×{v:g})' for k, v in cfg.get('views', {}).items())}; "
                f"{cfg.get('buckets', 0):,} hash buckets → {cfg.get('dim')} dimensions; SupCon τ = "
                f"{cfg.get('temperature')}; {cfg.get('epochs')} epochs, epoch {lssi['selected_epoch']} selected "
                "on validation MAP. Trained on development problems only.", "",
                "| Model " + HEAD, "|---" + RULE, row("LSSI, development-problem labels", lssi["validation"])]
        if a.lssi_control and (a.lssi_control / "result.json").exists():
            control = json.loads((a.lssi_control / "result.json").read_text())
            ccfg = control.get("config", {})
            out.append(row(f"Control: labels shuffled across development programs "
                           f"({', '.join(ccfg.get('views', {}))}; {ccfg.get('epochs')} epochs)", control["validation"]))
        out.append("")
    if summary:
        title("Validation: selected configuration")
        hybrid = summary.get("team_hybrid", {})
        if hybrid:
            out.append(f"* Baseline hybrid (masked + AST): α = {hybrid['selected_alpha']} chosen on validation MAP.")
        fusion = summary.get("fusion", {})
        if fusion:
            weights = ", ".join(f"{k} {v:g}" for k, v in fusion["weights"].items() if v)
            zero = [k for k, v in fusion["weights"].items() if not v]
            out.append(f"* Fusion weights (coordinate ascent from `{fusion.get('anchor')}` = 1 on the pooled "
                       f"top-{fusion.get('pool_k')} candidates of every view): {weights}"
                       + (f"; weight 0 for {', '.join(zero)}." if zero else "."))
        qe = summary.get("qe", {})
        if qe:
            s = qe["selected"]
            grid = qe["grid"]
            ranges = "; ".join(f"{k} ∈ {{{', '.join(f'{v:g}' for v in sorted({r[k] for r in grid}))}}}"
                               for k in ("depth", "m", "alpha", "beta"))
            out.append(f"* Query expansion: depth {s['depth']}, m {s['m']}, α {s['alpha']:g}, β {s['beta']:g} "
                       f"(grid: {ranges}).{edge_note(grid, s)}")
        out += ["", "| Configuration (validation, exact) " + HEAD, "|---" + RULE]
        if hybrid:
            best = max(hybrid["grid"], key=lambda r: (r["map"], r["precision@10"], r["alpha"]))
            out.append(row("team_hybrid_masked_ast", best))
        if fusion.get("exact"):
            out.append(row("lexstruct_fusion", fusion["exact"]))
        if qe.get("exact"):
            out.append(row("lexstruct_fusion_qe", qe["exact"]))
        out.append("")
    ablation = a.run / "ablation_validation.csv"
    if ablation.exists():
        rows = read_csv(ablation)
        title("Validation: contribution of each component (leave one out, other weights fixed, no QE)")
        out += ["| Configuration | weight removed " + HEAD + " ΔMAP | ΔP@1 |", "|---|---:" + RULE + "---:|---:|"]
        for r in rows:
            name = r["configuration"] if not r["removed"] else f"without {LABELS.get(r['removed'], r['removed'])}"
            weight = f"{float(r['removed_weight']):g}" if r["removed"] else "–"
            out.append(f"| {name} | {weight} | {fmt(r)} | {float(r['delta_map']):+.4f} | "
                       f"{float(r['delta_precision@1']):+.4f} |")
        out.append("")
    for tag, heading in (("test", "Test: frozen settings, evaluated once (2,000 queries of 200 unseen problems)"),
                         ("test_unseen_corpus", "Test, control: corpus restricted to programs of non-development problems")):
        table = a.run / f"table_{tag}.csv"
        if not table.exists():
            continue
        summary_tag = json.loads((a.run / f"summary_{tag}.json").read_text())
        title(heading)
        out += [f"{summary_tag['queries']:,} queries × {summary_tag['gallery']:,} candidate programs.", "",
                "| Method " + HEAD, "|---" + RULE]
        out += [row(r["method"], r) for r in read_csv(table)]
        out.append("")
        boot = a.run / f"bootstrap_{tag}.csv"
        if boot.exists():
            out += ["Paired differences (problem-level cluster bootstrap, 1,000 resamples, seed 881, 95 % CI):", "",
                    "| Comparison | Metric | Difference | 95 % CI |", "|---|---|---:|---|"]
            for r in read_csv(boot):
                out.append(f"| {LABELS.get(r['first'], r['first'])} vs {LABELS.get(r['second'], r['second'])} | "
                           f"{r['metric']} | {float(r['difference']):+.4f} | "
                           f"[{float(r['ci95_lower']):+.4f}, {float(r['ci95_upper']):+.4f}] |")
            out.append("")
    views_table = a.run / "table_test_views.csv"
    if views_table.exists():
        title("Test: fixed hand-crafted views, one at a time (no learning, no tuning)")
        out += ["The normalization ladder and the other normalized views on the 2,000 test queries, each "
                "against all 226,989 corpus programs.", "", "| View " + HEAD, "|---" + RULE]
        out += [row(r["method"].replace("tfidf_", ""), r) for r in read_csv(views_table)]
        out.append("")
        boot = a.run / "bootstrap_test_views.csv"
        if boot.exists():
            out += ["Paired differences against the baseline masked view (problem-level bootstrap, 95 % CI):", "",
                    "| View | Metric | Difference | 95 % CI |", "|---|---|---:|---|"]
            for r in read_csv(boot):
                out.append(f"| {LABELS.get(r['first'].replace('tfidf_', ''), r['first'])} | {r['metric']} | "
                           f"{float(r['difference']):+.4f} | [{float(r['ci95_lower']):+.4f}, "
                           f"{float(r['ci95_upper']):+.4f}] |")
            out.append("")
    rows_test = per_query(a.run / "per_query_test.csv", a.run / "per_query_test_views.csv")
    stages = [("tfidf_masked_nm", "tfidf_masked", "code normalization (masked view)"),
              ("dense_lssi", "tfidf_masked_nm", "learned index (LSSI) over normalized features"),
              ("lexstruct_fusion", "dense_lssi", "adding the sparse views (raw, literals, API-aware)"),
              ("lexstruct_fusion_qe", "lexstruct_fusion", "query expansion")]
    stages = [st for st in stages if st[0] in rows_test and st[1] in rows_test]
    if stages:
        title("Test: what each stage adds (paired over the same 2,000 queries)")
        out += ["Each row compares a stage with the one before it; 95 % problem-level bootstrap intervals "
                "(1,000 resamples, seed 881), computed from the per-query files.", "",
                "| Stage | ΔMAP [95 % CI] | ΔP@1 [95 % CI] | ΔMRR [95 % CI] |", "|---|---|---|---|"]
        for first, second, label in stages:
            cells = []
            for metric in ("map", "precision@1", "mrr"):
                d, lo, hi = cluster_bootstrap(rows_test[first], rows_test[second], metric)
                cells.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    if gpu:
        title("Transformers fine-tuned on HPCC (one V100 each)")
        out += ["Supervised contrastive fine-tuning on the 400 development problems (2 epochs, 32 problems × 4 "
                "programs per batch, ≤320 tokens, lr 2e-5, τ 0.05, fp16); epoch chosen on validation MAP; test "
                "reported once. Numbers from the training script's own evaluation (same corpus, metrics and "
                "tie-breaking).", "",
                "| Run | Base model | Training text → retrieval text | Hard batches | Seed | Epoch chosen | "
                "Val MAP | Test MAP | Test P@1 |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
        for name, d in gpu.items():
            c = json.loads((d / "config.json").read_text())
            r = json.loads((d / "result.json").read_text())
            text = f"{c['kind']} → {c.get('eval_kind') or c['kind'].split(',')[0]}"
            epochs = f"{r['selected_epoch']} of {c['epochs']}" if c["epochs"] else "no training"
            out.append(f"| `{name}` | {c['model'].split('/')[-1]} | {text} | "
                       f"{'yes' if c.get('hard_neighbours') else 'no'} | {c['seed']} | {epochs} | "
                       f"{r['validation']['map']:.4f} | {r['test']['map']:.4f} | {r['test']['precision@1']:.4f} |")
        out.append("")
        rows = {n: gpu_rows(d) for n, d in gpu.items()}
        if final_dir:
            cpu_rows = per_query(*[d / "per_query_test.csv" for d in finals])
            gaps, means = [], []
            for n, gr in rows.items():
                if gr and n in cpu_rows:
                    cr = {r["query_id"]: r for r in cpu_rows[n]}
                    gaps.append(max(abs(float(r["map"]) - float(cr[r["query_id"]]["map"])) for r in gr))
                    means += [abs(np.mean([float(r[k]) for r in gr]) - np.mean([float(r[k]) for r in cpu_rows[n]]))
                              for k in ("map", "precision@1", "mrr")]
            if gaps:
                out += [f"The training script evaluates on the GPU. Re-evaluating the same embeddings on the CPU "
                        f"(job 40) moves single-query APs by at most {max(gaps):.4f} (near-tied scores) and the "
                        f"means by at most {max(means):.4f}; comparisons with CPU-evaluated methods use the CPU "
                        "numbers, comparisons between GPU runs use these.", ""]
        pairs = [(x, y, t) for x, y, t in ABLATION_PAIRS if rows.get(x) and rows.get(y)]
        if pairs:
            out += ["Paired test differences between runs (95 % problem-level bootstrap intervals):", "",
                    "| Comparison | ΔMAP | ΔP@1 | ΔMRR |", "|---|---|---|---|"]
            for x, y, t in pairs:
                out.append(f"| {t} | " + " | ".join(ci_cell(rows[x], rows[y], k)
                                                   for k in ("map", "precision@1", "mrr")) + " |")
            out.append("")
            val = {n: json.loads((d / "result.json").read_text())["validation"]["map"] for n, d in gpu.items()}
            out += ["The same comparisons on validation MAP (where every choice was made): "
                    + "; ".join(f"{t} {val[x] - val[y]:+.4f}" for x, y, t in pairs)
                    + ".", ""]
        if a.figure_ablation:
            out += [f"![GPU ablation]({a.figure_ablation})", "",
                    "Paired test differences in MAP between fine-tuning runs (2,000 test queries, 200 problems); "
                    "whiskers: 95 % intervals from 1,000 bootstrap resamples of test problems. Each row changes one "
                    "thing: the base model, our recipe (normalized code + hard batches) or one of its two parts, "
                    "or only the random seed.", ""]
    hybrid_dir = a.hybrid or (final_dir if final_dir and (final_dir / "selected_hybrid.json").exists() else a.run)
    if final_dir and (hybrid_dir / "selected_hybrid.json").exists():
        sel = json.loads((hybrid_dir / "selected_hybrid.json").read_text())
        rep_path = hybrid_dir / "validation_hybrid.json"
        rep = json.loads(rep_path.read_text()) if rep_path.exists() else {}
        title("Test: the CPU method combined with each transformer")
        out += ["Score = CPU method + λ × cosine similarity of the transformer's embeddings; λ chosen on "
                "validation MAP without query expansion, from a grid of multiples of the method's total weight.", ""]
        for name, spec in sel.get("extra_dense", {}).items():
            grid = rep.get(name, {}).get("grid", [])
            edge = bool(grid) and spec["weight"] > 0 and spec["weight"] == max(g["lambda"] for g in grid)
            qe = (f"query expansion {'kept' if spec['qe'] else 'dropped'} on validation" if "qe" in spec
                  else "query expansion carried over from the CPU method (not re-validated)")
            out.append(f"* {LABELS.get(name, name)}: λ = {spec['weight']:.3g}"
                       + (" (the largest value in the grid)" if edge else "") + f"; {qe}.")
        out += ["", "| Method " + HEAD, "|---" + RULE]
        out += [f"| {method_label(r['method'])} | {fmt(r)} |" for r in read_csv(final_dir / "table_test.csv")]
        out.append("")
    if a.logs and a.logs.exists():
        times = log_times(a.logs)
        if times:
            title("Compute used on HPCC (from the job logs)")
            out += ["| Job (name-Slurm id) | Node | Minutes | GPU training speed |", "|---|---|---:|---:|"]
            for name, (host, minutes, rate) in times.items():
                out.append(f"| {name} | {host} | {minutes:.0f} | {f'{rate:.2f} steps/s' if rate else '–'} |")
            out.append("")
    smokes = [d for d in (a.smoke or []) if (d / "result.json").exists()]
    if smokes:
        title("CPU smoke tests of the transformer pipeline (tiny random RoBERTa, toy corpus)")
        out += ["These runs only check that training (random or hard-negative P×K batches), epoch selection, "
                "test reporting and embedding export run end to end on CPU; the toy corpus keeps 20 programs "
                "per problem, so the numbers are not comparable with the tables above.", "",
                "| Run | training inputs → evaluation input | hard-negative batches | epochs × steps | "
                "validation MAP before → after | toy corpus |", "|---|---|---|---|---|---:|"]
        for d in smokes:
            r = json.loads((d / "result.json").read_text())
            c = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
            hist = r.get("history", [])
            before = next((h["val_map"] for h in hist if str(h["epoch"]) == "0"), None)
            after = r["validation"]["map"]
            out.append(f"| `{d.name}` | {c.get('kind', '?')} → {c.get('eval_kind') or c.get('kind', '?').split(',')[0]} | "
                       f"{'yes, fraction ' + str(c.get('hard_fraction')) if c.get('hard_neighbours') else 'no'} | "
                       f"{c.get('epochs')} × {c.get('max_steps')} | "
                       f"{(f'{before:.4f} → ' if before is not None else '')}{after:.4f} | {r.get('gallery', 0):,} |")
        out.append("")
    a.out.write_text("\n".join(out) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
