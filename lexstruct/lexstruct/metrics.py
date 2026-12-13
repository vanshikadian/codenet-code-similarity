"""Evaluation identical in definition to the original pipeline's evaluate.py.

* gallery = sorted retrieval-corpus IDs, then permuted once with
  numpy.random.default_rng(seed).permutation (seed 881); ranking is a stable
  descending sort, so exact ties are broken by that fixed permutation;
* relevance = same problem_id; P@k = hits in top k / k; R@k = hits / relevant count;
  RR = 1 / rank of first relevant; AP = mean over all relevant of (j / rank_j)
  over the complete ranking; all averaged over queries;
* queries of one split are ranked against the complete corpus (all 800 problems).
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KS = (1, 5, 10)
METRIC_KEYS = [f"precision@{k}" for k in KS] + [f"recall@{k}" for k in KS] + ["mrr", "map"]


@dataclass
class Plan:
    row_ids: list
    query_ids: list
    gallery_ids: list          # permuted order
    query_rows: np.ndarray     # indices into row_ids
    gallery_rows: np.ndarray   # indices into row_ids, permuted order
    query_problems: np.ndarray  # int codes
    gallery_problems: np.ndarray
    relevant_counts: np.ndarray
    problem_names: list
    seed: int

    def subset(self, query_ids) -> "Plan":
        wanted = sorted(query_ids)
        position = {q: i for i, q in enumerate(self.query_ids)}
        idx = np.array([position[q] for q in wanted], dtype=np.int64)
        return Plan(self.row_ids, wanted, self.gallery_ids, self.query_rows[idx], self.gallery_rows,
                    self.query_problems[idx], self.gallery_problems, self.relevant_counts[idx],
                    self.problem_names, self.seed)


def make_plan(row_ids, query_ids, gallery_ids, seed: int = 881, query_subset=None) -> Plan:
    master = sorted(query_ids)
    gallery = sorted(gallery_ids)
    if set(master) & set(gallery):
        raise ValueError("queries and gallery overlap")
    if not (set(master) | set(gallery)) <= set(row_ids):
        raise ValueError("every query and gallery id must be a row id")
    permutation = np.random.default_rng(seed).permutation(len(gallery))
    gallery = [gallery[i] for i in permutation]
    queries = master if query_subset is None else sorted(query_subset)
    index = {pid: i for i, pid in enumerate(row_ids)}
    names = sorted({pid.split("/")[0] for pid in row_ids})
    code = {p: i for i, p in enumerate(names)}
    gallery_problems = np.array([code[p.split("/")[0]] for p in gallery], dtype=np.int32)
    query_problems = np.array([code[p.split("/")[0]] for p in queries], dtype=np.int32)
    per_problem = np.bincount(gallery_problems, minlength=len(names))
    return Plan(list(row_ids), queries, gallery,
                np.array([index[p] for p in queries], dtype=np.int64),
                np.array([index[p] for p in gallery], dtype=np.int64),
                query_problems, gallery_problems, per_problem[query_problems].astype(np.int64), names, seed)


def batch_metrics(scores: np.ndarray, query_problems: np.ndarray, gallery_problems: np.ndarray,
                  relevant_counts: np.ndarray | None = None, candidates: np.ndarray | None = None) -> dict:
    """Metrics for a block of queries.

    scores: (B, G) scores aligned with the plan's gallery order, or (B, P) scores of pooled
    candidates given as gallery positions in `candidates` (B, P; -1 = padding). With a pool,
    relevant items outside it count as unretrieved (AP lower bound; P@k exact when the
    true top-k lies inside the pool).
    """
    scores = np.asarray(scores)
    if candidates is None:
        order = np.argsort(-scores, axis=1, kind="stable")
        labels = gallery_problems[order]
    else:
        # break ties by gallery position, exactly as in the full ranking
        padded = np.where(candidates < 0, np.iinfo(np.int64).max, candidates)
        pre = np.argsort(padded, axis=1, kind="stable")
        cand = np.take_along_axis(candidates, pre, axis=1)
        sc = np.take_along_axis(scores, pre, axis=1)
        sc = np.where(cand < 0, -np.inf, sc)
        order = np.argsort(-sc, axis=1, kind="stable")
        ranked = np.take_along_axis(cand, order, axis=1)
        labels = np.where(ranked >= 0, gallery_problems[np.maximum(ranked, 0)], -1)
    relevant = labels == query_problems[:, None]
    if relevant_counts is None:
        relevant_counts = relevant.sum(axis=1)
    cumulative = np.cumsum(relevant, axis=1, dtype=np.int32)
    positions = np.arange(1, relevant.shape[1] + 1, dtype=np.float64)
    out = {}
    for k in KS:
        found = cumulative[:, k - 1]
        out[f"precision@{k}"] = found / k
        out[f"recall@{k}"] = found / relevant_counts
    any_relevant = relevant.any(axis=1)
    first = np.argmax(relevant, axis=1)
    out["mrr"] = np.where(any_relevant, 1.0 / (first + 1), 0.0)
    precision_at_hits = np.where(relevant, cumulative / positions, 0.0)
    out["map"] = precision_at_hits.sum(axis=1) / relevant_counts
    out["first_relevant_rank"] = np.where(any_relevant, first + 1, -1)
    # copy: a column view would keep the whole (B x G) ranking alive in the caller's result list
    out["top1"] = (order[:, 0] if candidates is None else ranked[:, 0]).copy()
    return out


def evaluate_scores(score_fn, plan: Plan, batch: int = 64) -> dict:
    """score_fn(query_index_array) -> (B, G) scores in plan.gallery order. Returns per-query arrays."""
    parts = []
    for start in range(0, len(plan.query_ids), batch):
        index = np.arange(start, min(start + batch, len(plan.query_ids)))
        scores = score_fn(index)
        parts.append(batch_metrics(scores, plan.query_problems[index], plan.gallery_problems,
                                   plan.relevant_counts[index]))
    return {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}


def summarize(per_query: dict) -> dict:
    return {key: float(np.mean(per_query[key])) for key in METRIC_KEYS}


def format_row(name: str, summary: dict) -> str:
    return name + ": " + ", ".join(f"{k.replace('precision', 'P').replace('recall', 'R')}={summary[k]:.4f}"
                                   for k in METRIC_KEYS)


def paired_bootstrap(first: dict, second: dict, plan: Plan, metric: str = "map", samples: int = 1000,
                     seed: int = 881) -> dict:
    """Problem-level cluster bootstrap of the mean paired difference (the original pipeline's resampling unit)."""
    difference = np.asarray(first[metric], dtype=np.float64) - np.asarray(second[metric], dtype=np.float64)
    groups = plan.query_problems
    unique, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=difference)
    counts = np.bincount(inverse).astype(np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(unique), size=(samples, len(unique)))
    estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    return {"metric": metric, "difference": float(sums.sum() / counts.sum()), "ci95_lower": float(lower),
            "ci95_upper": float(upper), "p_value_two_sided": float(min(1.0, 2 * min((estimates <= 0).mean(),
                                                                                     (estimates >= 0).mean()))),
            "groups": int(len(unique)), "queries": int(len(difference)), "samples": samples, "seed": seed}


def write_per_query(path: Path, plan: Plan, per_query: dict, method: str, split: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["method", "split", "query_id", "problem_id", *METRIC_KEYS, "first_relevant_rank",
                             "top_candidate_id"])
        for i, query in enumerate(plan.query_ids):
            writer.writerow([method, split, query, query.split("/")[0],
                             *[f"{per_query[k][i]:.6f}" for k in METRIC_KEYS],
                             int(per_query["first_relevant_rank"][i]),
                             plan.gallery_ids[int(per_query["top1"][i])]])


def load_json(path):
    return json.loads(Path(path).read_text())
