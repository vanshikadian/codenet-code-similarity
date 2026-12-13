"""Command line for tuning (validation only) and one-shot evaluation (test).

  # 1) tune on validation: the baseline masked/AST hybrid alpha, view weights (sparse views and any
  #    dense encoders such as the CPU-trained LSSI encoder) and query expansion
  python -m lexstruct.run tune --tfidf work/tfidf --memberships M.json --splits S.json --out runs/lexstruct \
      --views masked_nm api_nm wl_nm lit raw --dense lssi=runs/lssi
  # 2) frozen settings, evaluated once on test; extra dense models (e.g. CodeBERT) are reported alone
  #    and, after `hybrid`, added to the final method with a validation-chosen weight
  python -m lexstruct.run evaluate --tfidf work/tfidf --memberships M.json --splits S.json \
      --selected runs/lexstruct/selected.json --split test --out runs/lexstruct [--dense codebert=DIR]
  # optional: --unseen-corpus restricts candidates to programs of non-development problems
  # 3) analysis: leave-one-out contribution of each component (validation), fixed single views on a split
  python -m lexstruct.run ablate ... --selected runs/lexstruct/selected.json --out runs/lexstruct
  python -m lexstruct.run views ... --split test --views masked masked_nm api_nm --out runs/lexstruct
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .metrics import METRIC_KEYS, batch_metrics, format_row, make_plan, paired_bootstrap, write_per_query
from .retrieval import FusedIndex, ViewIndex, build_pool, pool_rerank_terms, weighted_hstack
from .tfidf import load_csr
from .tuning import coordinate_ascent, summary_of, tune_qe

BASELINE_VIEWS = ("raw", "masked", "ast")


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def context(args, split, unseen_corpus: bool = False):
    members = json.loads(Path(args.memberships).read_text())
    splits = json.loads(Path(args.splits).read_text())
    split_of = {p: s for s in ("development", "validation", "test") for p in splits[s]}
    row_ids = json.loads((Path(args.tfidf) / "program_ids.json").read_text())
    gallery = members["gallery_ids"]
    if unseen_corpus:  # only programs of problems never used for training
        gallery = [g for g in gallery if split_of[g.split("/")[0]] != "development"]
    plan = make_plan(row_ids, members["query_ids"], gallery, seed=881)
    if split != "all":
        plan = plan.subset([q for q in plan.query_ids if split_of[q.split("/")[0]] == split])
    return plan


def build_fused(tfidf: Path, weights: dict, plan) -> FusedIndex:
    """Weighted concatenation of the selected sparse views, built with a low memory peak."""
    matrices = {n: load_csr(Path(tfidf) / f"{n}.npz") for n, w in weights.items() if w}
    if not matrices:
        from scipy import sparse
        rows = len(plan.row_ids)
        return FusedIndex(sparse.csr_matrix((rows, 0), dtype=np.float32), plan)
    stacked = weighted_hstack(matrices, {n: weights[n] for n in matrices})
    del matrices
    return FusedIndex(stacked, plan)


def exact(score_fn, plan, batch=64):
    parts = []
    for start in range(0, len(plan.query_ids), batch):
        index = np.arange(start, min(start + batch, len(plan.query_ids)))
        parts.append(batch_metrics(score_fn(index), plan.query_problems[index], plan.gallery_problems,
                                   plan.relevant_counts[index]))
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def team_hybrid_grid(masked: ViewIndex, ast: ViewIndex, plan, alphas=np.linspace(0, 1, 11).round(1), batch=64):
    """The baseline hybrid: alpha * masked + (1 - alpha) * AST, all alphas in one pass."""
    parts = {a: [] for a in alphas}
    for start in range(0, len(plan.query_ids), batch):
        index = np.arange(start, min(start + batch, len(plan.query_ids)))
        left, right = masked.scores(index), ast.scores(index)
        for a in alphas:
            parts[a].append(batch_metrics(a * left + (1 - a) * right, plan.query_problems[index],
                                          plan.gallery_problems, plan.relevant_counts[index]))
    return {a: {k: np.concatenate([p[k] for p in v]) for k in v[0]} for a, v in parts.items()}


# ----------------------------------------------------------------------------- dense views
class DenseScorer:
    """Cosine similarity of L2-normalised embeddings (queries x corpus in the plan's order)."""

    def __init__(self, embeddings: np.ndarray, plan):
        self.query = np.ascontiguousarray(embeddings[plan.query_rows], dtype=np.float32)
        self.gallery = np.ascontiguousarray(embeddings[plan.gallery_rows], dtype=np.float32)

    def scores(self, index):
        return self.query[index] @ self.gallery.T

    __call__ = scores


def load_dense(path: Path, row_ids) -> np.ndarray:
    """Embeddings from lexstruct.neural (embeddings_best.npy) or the original pipeline's embeddings.py (mean.npy)."""
    path = Path(path)
    ids = json.loads((path / "program_ids.json").read_text())
    file = path / "embeddings_best.npy"
    if not file.exists():
        file = path / "mean.npy"
    emb = np.load(file, mmap_mode="r")
    position = {pid: i for i, pid in enumerate(ids)}
    emb = np.asarray(emb[[position[pid] for pid in row_ids]], dtype=np.float32)
    return emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)


def parse_dense(specs) -> dict:
    return dict(spec.split("=", 1) for spec in (specs or []))


class Method:
    """score = sum_v w_v cos_v (sparse views) + sum_d w_d cos_d (dense encoders), optionally followed by
    two-stage query expansion in the same similarity space."""

    def __init__(self, tfidf, plan, sparse_weights: dict, dense_weights: dict, dense_paths: dict):
        self.fused = build_fused(tfidf, sparse_weights, plan)
        self.dense = {n: (DenseScorer(load_dense(Path(dense_paths[n]), plan.row_ids), plan), w)
                      for n, w in dense_weights.items() if w}

    def scores(self, index):
        base = self.fused.scores(index) if self.fused.gallery.shape[1] else None
        for scorer, weight in self.dense.values():
            part = np.float32(weight) * scorer.scores(index)
            base = part if base is None else base + part
        return base

    def dense_pairs(self):
        return [(scorer.gallery, weight) for scorer, weight in self.dense.values()]

    def qe_scores(self, index, qe: dict):
        return self.fused.rerank_qe(self.scores(index), qe["depth"], qe["m"], qe["alpha"], qe["beta"],
                                    self.dense_pairs())


# ----------------------------------------------------------------------------- tune
def cmd_tune(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = context(args, "validation", args.unseen_corpus)
    log(f"validation: {len(plan.query_ids)} queries x {len(plan.gallery_ids)} candidates")
    summary = {"split": "validation", "queries": len(plan.query_ids), "gallery": len(plan.gallery_ids),
               "views": {}}
    dense_paths = parse_dense(args.dense)
    candidates = list(args.views) + list(dense_paths)
    indexes = {}
    for name in dict.fromkeys(("masked", "ast", *args.views)):
        indexes[name] = ViewIndex(load_csr(Path(args.tfidf) / f"{name}.npz"), plan)
    for name, path in dense_paths.items():
        indexes[name] = DenseScorer(load_dense(Path(path), plan.row_ids), plan)
    if not args.skip_single:
        for name in dict.fromkeys(("masked", "ast", *candidates)):
            summary["views"][name] = summary_of(exact(indexes[name].scores, plan))
            log(format_row(name, summary["views"][name]))
    grid = team_hybrid_grid(indexes["masked"], indexes["ast"], plan)
    hybrid_rows = [{"alpha": float(a), **summary_of(v)} for a, v in grid.items()]
    best_hybrid = max(hybrid_rows, key=lambda r: (r["map"], r["precision@10"], r["alpha"]))
    summary["team_hybrid"] = {"grid": hybrid_rows, "selected_alpha": best_hybrid["alpha"]}
    log(f"baseline hybrid alpha={best_hybrid['alpha']}: MAP={best_hybrid['map']:.4f} P@1={best_hybrid['precision@1']:.4f}")
    for name in [n for n in indexes if n not in candidates]:
        del indexes[name]
    pool = build_pool({n: indexes[n] for n in candidates}, plan, k=args.pool_k)
    del indexes
    log(f"pool width {pool['candidates'].shape[1]}")
    anchor = args.anchor or candidates[0]
    init = {n: (1.0 if n == anchor else 0.0) for n in candidates}
    weights, best, trace = coordinate_ascent(pool, plan, candidates, init, log=log)
    sparse_weights = {n: w for n, w in weights.items() if n not in dense_paths}
    dense_weights = {n: w for n, w in weights.items() if n in dense_paths}
    summary["fusion"] = {"weights": weights, "anchor": anchor, "pool_estimate": best, "pool_k": args.pool_k}
    json.dump(trace, open(out / "fusion_trace.json", "w"))
    method = Method(args.tfidf, plan, sparse_weights, dense_weights, dense_paths)
    summary["fusion"]["exact"] = summary_of(exact(method.scores, plan))
    log(format_row("fusion (exact)", summary["fusion"]["exact"]))
    base_pool = np.zeros_like(pool["scores"][candidates[0]])
    for name, w in weights.items():
        if w:
            base_pool += np.float32(w) * pool["scores"][name]
    positions, sims = pool_rerank_terms(method.fused, pool, base_pool, depth=max(args.qe_depth),
                                        m_max=max(args.qe_m), dense=method.dense_pairs())
    best_qe, qe_rows = tune_qe(base_pool, positions, sims, pool, plan, depths=tuple(args.qe_depth),
                               ms=tuple(args.qe_m), log=log)
    qe = {k: best_qe[k] for k in ("depth", "m", "alpha", "beta")}
    summary["qe"] = {"selected": best_qe, "grid": qe_rows}
    summary["qe"]["exact"] = summary_of(exact(lambda i: method.qe_scores(i, qe), plan))
    log(format_row("fusion + QE (exact)", summary["qe"]["exact"]))
    use_qe = summary["qe"]["exact"]["map"] > summary["fusion"]["exact"]["map"]
    selected = {"views": sparse_weights, "dense": {n: {"weight": w, "path": str(dense_paths[n])}
                                                  for n, w in dense_weights.items()},
                "qe": qe if use_qe else None, "team_hybrid_alpha": best_hybrid["alpha"],
                "selection": "validation MAP (then P@10); QE kept only if it raises exact validation MAP",
                "unseen_corpus": bool(args.unseen_corpus)}
    (out / "selected.json").write_text(json.dumps(selected, indent=1))
    (out / "validation_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def cmd_hybrid(args):
    """Weight for each extra dense model (e.g. fine-tuned CodeBERT) added to the frozen method, chosen on
    validation without QE (one exact pass over a grid of weights). Then, on validation too, whether the
    method's query expansion is kept for that combination: only if it raises validation MAP, the rule
    already used for the method itself. Writes selected_hybrid.json and validation_hybrid.json."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    selected = json.loads(Path(args.selected).read_text())
    plan = context(args, "validation", selected.get("unseen_corpus", False))
    method = Method(args.tfidf, plan, selected["views"], {n: d["weight"] for n, d in selected["dense"].items()},
                    {n: d["path"] for n, d in selected["dense"].items()})
    total = float(sum(selected["views"].values()) + sum(d["weight"] for d in selected["dense"].values()))
    lambdas = [0.0] + [total * f for f in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)]
    qe = selected.get("qe")
    selected["extra_dense"] = {}
    report = {}
    for name, path in parse_dense(args.dense).items():
        dense = DenseScorer(load_dense(Path(path), plan.row_ids), plan)
        parts, alone = {lam: [] for lam in lambdas}, []
        for start in range(0, len(plan.query_ids), 64):
            index = np.arange(start, min(start + 64, len(plan.query_ids)))
            base, extra = method.scores(index), dense.scores(index)
            labels = (plan.query_problems[index], plan.gallery_problems, plan.relevant_counts[index])
            alone.append(batch_metrics(extra, *labels))
            for lam in lambdas:
                parts[lam].append(batch_metrics(base + np.float32(lam) * extra, *labels))
        rows = [{"lambda": lam, **summary_of({k: np.concatenate([p[k] for p in v]) for k in v[0]})}
                for lam, v in parts.items()]
        best = max(rows, key=lambda r: (r["map"], r["precision@10"]))
        entry = {"weight": best["lambda"], "path": str(path), "qe": bool(qe)}
        report[name] = {"dense_alone": summary_of({k: np.concatenate([p[k] for p in alone]) for k in alone[0]}),
                        "grid": rows, "selected_lambda": best["lambda"],
                        "lambda_at_grid_edge": best["lambda"] == lambdas[-1], "without_qe": best}
        log(format_row(f"{name} alone (validation)", report[name]["dense_alone"]))
        log(format_row(f"method + {name} (lambda={best['lambda']:.3g}, no QE)", best))
        if qe and best["lambda"] > 0:  # with weight 0 the combination is the method, which keeps its QE
            method.dense[name] = (dense, np.float32(best["lambda"]))
            with_qe = summary_of(exact(lambda i: method.qe_scores(i, qe), plan))
            del method.dense[name]
            entry["qe"] = bool(with_qe["map"] > best["map"])
            report[name]["with_qe"] = with_qe
            log(format_row(f"method + {name} (lambda={best['lambda']:.3g}, QE)", with_qe)
                + (" -> QE kept" if entry["qe"] else " -> QE dropped"))
        selected["extra_dense"][name] = entry
    (out / "selected_hybrid.json").write_text(json.dumps(selected, indent=1))
    (out / "validation_hybrid.json").write_text(json.dumps(report, indent=1))


# ----------------------------------------------------------------------------- ablate
def cmd_ablate(args):
    """Contribution of each component (feature family or encoder) of the frozen method: the full score
    sum without QE, then the same sum with one component left out and every other weight unchanged
    (no re-tuning), all evaluated exactly in one pass. Default split: validation."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    selected = json.loads(Path(args.selected).read_text())
    split = args.split
    if split == "test" and not args.allow_test:
        raise SystemExit("ablate: pass --allow-test to analyse the frozen method on test (default: validation)")
    plan = context(args, split, args.unseen_corpus or selected.get("unseen_corpus", False))
    log(f"ablation on {split}: {len(plan.query_ids)} queries x {len(plan.gallery_ids)} candidates")
    weights = {n: float(w) for n, w in selected["views"].items() if w}
    scorers = {n: ViewIndex(load_csr(Path(args.tfidf) / f"{n}.npz"), plan) for n in weights}
    for name, spec in selected.get("dense", {}).items():
        if spec["weight"]:
            weights[name] = float(spec["weight"])
            scorers[name] = DenseScorer(load_dense(Path(spec["path"]), plan.row_ids), plan)
    configs = {"full (no QE)": dict(weights)}
    for name in weights:
        configs[f"without {name}"] = {n: w for n, w in weights.items() if n != name}
    parts = {c: [] for c in configs}
    for start in range(0, len(plan.query_ids), 64):
        index = np.arange(start, min(start + 64, len(plan.query_ids)))
        block = {n: s.scores(index) for n, s in scorers.items()}
        labels = (plan.query_problems[index], plan.gallery_problems, plan.relevant_counts[index])
        for config, chosen in configs.items():
            total = np.zeros_like(block[next(iter(block))])
            for n, w in chosen.items():
                total += np.float32(w) * block[n]
            parts[config].append(batch_metrics(total, *labels))
    summaries = {c: summary_of({k: np.concatenate([p[k] for p in v]) for k in v[0]}) for c, v in parts.items()}
    full = summaries["full (no QE)"]
    rows = []
    for config, summary in summaries.items():
        removed = config[len("without "):] if config.startswith("without ") else None
        rows.append({"configuration": config, "removed": removed or "",
                     "removed_weight": weights[removed] if removed else 0.0, **summary,
                     "delta_map": summary["map"] - full["map"],
                     "delta_precision@1": summary["precision@1"] - full["precision@1"]})
        log(format_row(config, summary))
    path = out / f"ablation_{split}.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})
    log(f"wrote {path}")


# ----------------------------------------------------------------------------- single views
def cmd_views(args):
    """Fixed single views on one split (no tuning involved), with a paired bootstrap of each view
    against the first one; writes table_<split>_views.csv, bootstrap_<split>_views.csv, per-query rows."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = context(args, args.split, args.unseen_corpus)
    tag = args.split + ("_unseen_corpus" if args.unseen_corpus else "") + "_views"
    log(f"{tag}: {len(plan.query_ids)} queries x {len(plan.gallery_ids)} candidates")
    per_query_path = out / f"per_query_{tag}.csv"
    per_query_path.unlink(missing_ok=True)
    results, rows = {}, {}
    for name in args.views:
        index = ViewIndex(load_csr(Path(args.tfidf) / f"{name}.npz"), plan)
        rows[name] = exact(index.scores, plan)
        del index
        results[name] = summary_of(rows[name])
        write_per_query(per_query_path, plan, rows[name], f"tfidf_{name}", args.split)
        log(format_row(name, results[name]))
    reference = args.views[0]
    comparisons = [{"first": f"tfidf_{n}", "second": f"tfidf_{reference}",
                    **paired_bootstrap(rows[n], rows[reference], plan, metric, args.bootstrap_samples)}
                   for n in args.views[1:] for metric in ("map", "precision@1", "mrr")]
    if comparisons:
        with open(out / f"bootstrap_{tag}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    with open(out / f"table_{tag}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", *METRIC_KEYS])
        for name, values in results.items():
            writer.writerow([f"tfidf_{name}", *[f"{values[k]:.4f}" for k in METRIC_KEYS]])


# ----------------------------------------------------------------------------- evaluate
def cmd_evaluate(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    selected = json.loads(Path(args.selected).read_text())
    unseen = args.unseen_corpus or selected.get("unseen_corpus", False)
    plan = context(args, args.split, unseen)
    tag = args.split + ("_unseen_corpus" if unseen else "")
    log(f"{tag}: {len(plan.query_ids)} queries x {len(plan.gallery_ids)} candidates")
    per_query_path = out / f"per_query_{tag}.csv"
    per_query_path.unlink(missing_ok=True)
    results, rows = {}, {}

    def record(name, per_query):
        rows[name] = per_query
        results[name] = summary_of(per_query)
        write_per_query(per_query_path, plan, per_query, name, args.split)
        log(format_row(name, results[name]))

    indexes = {n: ViewIndex(load_csr(Path(args.tfidf) / f"{n}.npz"), plan) for n in BASELINE_VIEWS}
    for name in BASELINE_VIEWS:
        record(f"tfidf_{name}", exact(indexes[name].scores, plan))
    a = selected["team_hybrid_alpha"]
    record("team_hybrid_masked_ast",
           exact(lambda i: a * indexes["masked"].scores(i) + (1 - a) * indexes["ast"].scores(i), plan))
    del indexes
    dense_weights = {n: d["weight"] for n, d in selected["dense"].items()}
    dense_paths = {n: d["path"] for n, d in selected["dense"].items()}
    for name in dense_weights:
        record(f"dense_{name}", exact(DenseScorer(load_dense(Path(dense_paths[name]), plan.row_ids), plan).scores,
                                      plan))
    if any(selected["views"].values()):
        sparse_only = Method(args.tfidf, plan, selected["views"], {}, {})
        record("lexstruct_sparse_fusion", exact(sparse_only.scores, plan))
        del sparse_only
    method = Method(args.tfidf, plan, selected["views"], dense_weights, dense_paths)
    record("lexstruct_fusion", exact(method.scores, plan))
    qe = selected.get("qe")
    if qe:
        record("lexstruct_fusion_qe", exact(lambda i: method.qe_scores(i, qe), plan))
    final = "lexstruct_fusion_qe" if qe else "lexstruct_fusion"
    chosen = {}  # extra model -> name of its validation-selected combination
    for name, path in parse_dense(args.dense).items():
        extra = DenseScorer(load_dense(Path(path), plan.row_ids), plan)
        record(name, exact(extra.scores, plan))
        spec = selected.get("extra_dense", {}).get(name)
        if spec and spec["weight"]:
            method.dense[name] = (extra, np.float32(spec["weight"]))
            record(f"lexstruct_fusion+{name}", exact(method.scores, plan))
            if qe:
                record(f"lexstruct_fusion_qe+{name}", exact(lambda i: method.qe_scores(i, qe), plan))
            del method.dense[name]
            chosen[name] = f"lexstruct_fusion_qe+{name}" if qe and spec.get("qe", True) else f"lexstruct_fusion+{name}"
        elif spec:
            chosen[name] = final  # weight 0 on validation: the combination is the method itself
    comparisons = []
    references = [n for n in ("tfidf_masked", "team_hybrid_masked_ast") if n in results]
    references += [n for n in parse_dense(args.dense) if n in results]
    if chosen and final in results:
        references.append(final)
    for name in results:
        if name.startswith(("lexstruct", "dense_")) or "+" in name:
            for other in references:
                if other != name:
                    for metric in ("map", "precision@1", "mrr"):
                        comparisons.append({"first": name, "second": other,
                                            **paired_bootstrap(rows[name], rows[other], plan, metric,
                                                               args.bootstrap_samples)})
    if comparisons:
        with open(out / f"bootstrap_{tag}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    (out / f"summary_{tag}.json").write_text(json.dumps(
        {"split": args.split, "unseen_corpus": unseen, "queries": len(plan.query_ids),
         "gallery": len(plan.gallery_ids), "selected": selected, "selected_combinations": chosen,
         "methods": results}, indent=1))
    with open(out / f"table_{tag}.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", *METRIC_KEYS])
        for name, values in results.items():
            writer.writerow([name, *[f"{values[k]:.4f}" for k in METRIC_KEYS]])
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("tune", "hybrid", "ablate", "views", "evaluate"))
    p.add_argument("--tfidf", type=Path, required=True)
    p.add_argument("--memberships", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--views", nargs="+", default=["masked_nm", "api_nm", "wl_nm", "lit", "raw"])
    p.add_argument("--anchor", default=None, help="view whose weight stays 1 (default: first candidate)")
    p.add_argument("--dense", nargs="*", help="name=run_dir pairs (embeddings_best.npy or mean.npy + program_ids.json)")
    p.add_argument("--pool-k", type=int, default=1000)
    p.add_argument("--skip-single", action="store_true", help="tune: do not report single-view metrics")
    p.add_argument("--qe-m", type=int, nargs="+", default=[3, 5, 10, 20])
    p.add_argument("--qe-depth", type=int, nargs="+", default=[500, 1000])
    p.add_argument("--selected", type=Path)
    p.add_argument("--split", default=None, choices=("validation", "test", "development", "all"),
                   help="evaluate: default test; ablate: default validation")
    p.add_argument("--unseen-corpus", action="store_true",
                   help="candidates only from non-development problems (control for learned encoders)")
    p.add_argument("--bootstrap-samples", type=int, default=1000)
    p.add_argument("--allow-test", action="store_true",
                   help="ablate: allow --split test (analysis of the frozen method only; default validation)")
    args = p.parse_args(argv)
    if args.split is None:
        args.split = "validation" if args.command == "ablate" else "test"
    {"tune": cmd_tune, "hybrid": cmd_hybrid, "ablate": cmd_ablate, "views": cmd_views,
     "evaluate": cmd_evaluate}[args.command](args)


if __name__ == "__main__":
    main()
