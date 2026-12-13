"""Scoring, candidate pools for fast tuning, weighted multi-view fusion."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

from .metrics import Plan, batch_metrics
from .tfidf import load_csr


class ViewIndex:
    """Query rows and transposed corpus rows of one TF-IDF view for a given plan."""

    def __init__(self, matrix: sparse.csr_matrix, plan: Plan):
        self.query = matrix[plan.query_rows].tocsr()
        self.gallery_t = matrix[plan.gallery_rows].T.tocsr()

    def scores(self, index) -> np.ndarray:
        block = self.query[index] @ self.gallery_t
        return block.toarray().astype(np.float32, copy=False)


def load_indexes(tfidf_dir: Path, names, plan: Plan) -> dict:
    out = {}
    for name in names:
        out[name] = ViewIndex(load_csr(Path(tfidf_dir) / f"{name}.npz"), plan)
    return out


def fused_scores(indexes: dict, weights: dict, index) -> np.ndarray:
    total = None
    for name, weight in weights.items():
        if weight == 0:
            continue
        block = indexes[name].scores(index)
        if weight != 1:
            block *= np.float32(weight)
        total = block if total is None else total + block
    return total


def build_pool(indexes: dict, plan: Plan, k: int = 1000, batch: int = 32, progress: bool = True) -> dict:
    """Union of each view's top-k candidates per query, with every view's exact score."""
    names = list(indexes)
    pools, pooled = [], {n: [] for n in names}
    for start in range(0, len(plan.query_ids), batch):
        index = np.arange(start, min(start + batch, len(plan.query_ids)))
        blocks = {n: indexes[n].scores(index) for n in names}
        for b in range(len(index)):
            candidates = np.unique(np.concatenate(
                [np.argpartition(-blocks[n][b], k)[:k] for n in names]))
            pools.append(candidates)
            for n in names:
                pooled[n].append(blocks[n][b, candidates])
        if progress and (start // batch) % 10 == 0:
            print(f"pool: {index[-1] + 1}/{len(plan.query_ids)}", flush=True)
    width = max(len(c) for c in pools)
    candidates = np.full((len(pools), width), -1, dtype=np.int64)
    scores = {n: np.zeros((len(pools), width), dtype=np.float32) for n in names}
    for i, c in enumerate(pools):
        candidates[i, :len(c)] = c
        for n in names:
            scores[n][i, :len(c)] = pooled[n][i]
    return {"candidates": candidates, "scores": scores, "k": k, "names": names}


def pool_metrics(pool: dict, plan: Plan, weights: dict, rows=None) -> dict:
    rows = np.arange(len(plan.query_ids)) if rows is None else rows
    fused = None
    for name, weight in weights.items():
        if weight:
            part = pool["scores"][name][rows] * np.float32(weight)
            fused = part if fused is None else fused + part
    return batch_metrics(fused, plan.query_problems[rows], plan.gallery_problems, plan.relevant_counts[rows],
                         candidates=pool["candidates"][rows])


def weighted_hstack(matrices: dict, weights: dict) -> sparse.csr_matrix:
    """Concatenate views scaled by sqrt(weight); inner products equal the weighted score sum."""
    parts = [matrices[n] * np.float32(np.sqrt(w)) for n, w in weights.items() if w]
    return sparse.hstack(parts, format="csr", dtype=np.float32)


# ----------------------------------------------------------------------------- pseudo-relevance feedback
class FusedIndex:
    """Weighted concatenation of views; supports exact alpha-query-expansion re-scoring."""

    def __init__(self, fused: sparse.csr_matrix, plan: Plan):
        self.query = fused[plan.query_rows].tocsr()
        self.gallery = fused[plan.gallery_rows].tocsr()
        self.gallery.sort_indices()
        self.gallery_t = self.gallery.T.tocsr()

    def scores(self, index) -> np.ndarray:
        return (self.query[index] @ self.gallery_t).toarray().astype(np.float32, copy=False)

    def rerank_qe(self, base: np.ndarray, depth: int, m: int, alpha: float, beta: float,
                  dense: list | None = None) -> np.ndarray:
        """Two-stage alpha query expansion (pseudo-relevance feedback).

        For each query, the top-`depth` corpus programs by score are re-scored as
        s'(q, j) = s(q, j) + beta * sum_{i <= m} max(s(q, d_i), 0)^alpha * s(d_i, j),
        where d_1..d_m are the top-m programs and s(d_i, j) is the exact program-program
        similarity in the same space: the sparse fusion plus weight * cosine for every
        (dense_gallery, weight) pair in `dense`. Everything below rank `depth` keeps its score."""
        out = base.copy()
        for b in range(base.shape[0]):
            row = base[b]
            top = np.argpartition(-row, depth)[:depth]
            top = top[np.lexsort((top, -row[top]))]
            neighbours = top[:m]
            weights = (np.maximum(row[neighbours], 0.0) ** alpha * beta).astype(np.float32)
            sims = (self.gallery[neighbours] @ self.gallery[top].T).toarray() if self.gallery.shape[1] else \
                np.zeros((len(neighbours), len(top)), dtype=np.float32)
            for gallery, weight in dense or ():
                sims += np.float32(weight) * (gallery[neighbours] @ gallery[top].T)
            out[b, top] = row[top] + weights @ sims
        return out


def pool_rerank_terms(fused_index: FusedIndex, pool: dict, base_pool: np.ndarray, depth: int, m_max: int,
                      dense: list | None = None):
    """Tuning helper: for each validation query, its fused top-`depth` positions inside the pool and
    the exact similarities of its top-m_max programs to them (rows x m_max x depth), in the same
    space as FusedIndex.rerank_qe (sparse fusion + weighted dense cosines)."""
    rows, width = base_pool.shape
    depth = min(depth, width)
    positions = np.zeros((rows, depth), dtype=np.int64)
    sims = np.zeros((rows, m_max, depth), dtype=np.float32)
    gallery = fused_index.gallery
    candidates = pool["candidates"]
    for r in range(rows):
        scores = np.where(candidates[r] >= 0, base_pool[r], -np.inf)
        top = np.argpartition(-scores, depth)[:depth]
        top = top[np.lexsort((candidates[r, top], -scores[top]))]
        positions[r] = top
        ids = candidates[r, top]
        if gallery.shape[1]:
            sims[r] = (gallery[ids[:m_max]] @ gallery[ids].T).toarray()
        for dense_gallery, weight in dense or ():
            sims[r] += np.float32(weight) * (dense_gallery[ids[:m_max]] @ dense_gallery[ids].T)
    return positions, sims


def pool_rerank_scores(base_pool: np.ndarray, positions: np.ndarray, sims: np.ndarray, m: int, alpha: float,
                       beta: float) -> np.ndarray:
    rows = np.arange(base_pool.shape[0])[:, None]
    top_scores = base_pool[rows, positions[:, :m]]
    weights = np.maximum(top_scores, 0.0) ** alpha * beta
    out = base_pool.copy()
    out[rows, positions] = base_pool[rows, positions] + np.einsum("rm,rmp->rp", weights, sims[:, :m, :])
    return out


# ----------------------------------------------------------------------------- local graph diffusion
def local_diffusion(scores_top: np.ndarray, affinity: np.ndarray, k: int = 10, alpha: float = 0.9,
                    gamma: float = 3.0, iters: int = 20) -> np.ndarray:
    """Manifold ranking on the query's top-P candidates (Zhou et al. 2004; Iscen et al. 2017).

    scores_top: (P,) initial scores; affinity: (P, P) candidate-candidate similarities.
    A mutual-ish kNN graph (k neighbours, similarities^gamma) is symmetrically normalised and
    f = (1 - alpha) * sum_t (alpha S)^t y is computed by power iteration with y = scores^gamma.
    """
    affinity = np.maximum(affinity, 0.0)
    np.fill_diagonal(affinity, 0.0)
    keep = np.argpartition(-affinity, k, axis=1)[:, :k]
    w = np.zeros_like(affinity)
    rows = np.arange(affinity.shape[0])[:, None]
    w[rows, keep] = affinity[rows, keep] ** gamma
    w = (w + w.T) / 2
    degree = w.sum(1)
    degree[degree == 0] = 1.0
    inv = 1.0 / np.sqrt(degree)
    s = w * inv[:, None] * inv[None, :]
    y = np.maximum(scores_top, 0.0) ** gamma
    f = y.copy()
    for _ in range(iters):
        f = alpha * (s @ f) + (1 - alpha) * y
    return f
