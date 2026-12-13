"""Validation-only tuning of view weights and query-expansion settings on a candidate pool."""
from __future__ import annotations

import itertools

import numpy as np

from .metrics import METRIC_KEYS, batch_metrics
from .retrieval import pool_metrics, pool_rerank_scores

GRID = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def summary_of(per_query: dict) -> dict:
    return {k: float(np.mean(per_query[k])) for k in METRIC_KEYS}


def coordinate_ascent(pool: dict, plan, names, init: dict, grid=GRID, rounds: int = 4,
                      objective: str = "map", log=print) -> tuple[dict, dict, list]:
    """Greedy coordinate ascent over non-negative view weights (scale-free: one weight fixed at 1)."""
    weights = {n: float(init.get(n, 0.0)) for n in names}
    trace = []

    def score(w):
        s = summary_of(pool_metrics(pool, plan, w))
        trace.append({"weights": dict(w), **s})
        return s

    best = score(weights)
    anchor = max(weights, key=weights.get)
    for round_index in range(rounds):
        improved = False
        for name in names:
            if name == anchor:
                continue
            for value in grid:
                if value == weights[name]:
                    continue
                trial = dict(weights)
                trial[name] = value
                result = score(trial)
                if (result[objective], result["precision@10"]) > (best[objective], best["precision@10"]) and \
                        result[objective] > best[objective] + 1e-5:
                    best, weights, improved = result, trial, True
        log(f"round {round_index + 1}: {objective}={best[objective]:.4f} weights={weights}")
        if not improved:
            break
    return weights, best, trace


def tune_qe(base_pool: np.ndarray, positions: np.ndarray, sims: np.ndarray, pool: dict, plan,
            depths=(500, 1000), ms=(3, 5, 10, 20), alphas=(1.0, 3.0), betas=(0.25, 0.5, 1.0, 2.0),
            objective: str = "map", log=print) -> tuple:
    """Grid over re-ranking depth, number of feedback programs m, alpha and beta (pool estimate)."""
    results = []
    for depth, m, alpha, beta in itertools.product(depths, ms, alphas, betas):
        if m > sims.shape[1] or depth > positions.shape[1]:
            continue
        scores = pool_rerank_scores(base_pool, positions[:, :depth], sims[:, :, :depth], m, alpha, beta)
        per_query = batch_metrics(scores, plan.query_problems, plan.gallery_problems, plan.relevant_counts,
                                  candidates=pool["candidates"])
        results.append({"depth": depth, "m": m, "alpha": alpha, "beta": beta, **summary_of(per_query)})
    best = max(results, key=lambda r: (r[objective], r["precision@10"]))
    log(f"QE grid: {len(results)} settings; best {best}")
    return best, results
