"""Hashed n-gram bags and TF-IDF fitted on the retrieval corpus only.

Settings match the original vectorize.py / scikit-learn TfidfTransformer:
sublinear tf (1 + log tf), smoothed idf log((1 + n) / (1 + df)) + 1, L2 row norm,
vocabulary and idf from retrieval-corpus (gallery) rows only, query features that
never occur in the corpus are dropped (out of vocabulary). Features are 64-bit hashes
of the exact token / n-gram strings, so collisions are negligible (~1e-7 expected).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse

_SALTS = np.array([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
                   0x27D4EB2F165667C5, 0x85EBCA77C2B2AE63, 0xFF51AFD7ED558CCD], dtype=np.uint64)


def _mix(x: np.ndarray) -> np.ndarray:
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _chunk_keys(values: np.ndarray, lengths: np.ndarray, orders):
    """(row, key) pairs for one chunk of rows; orders=None means the values are already features."""
    rows = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    if orders is None:
        return rows, np.asarray(values, dtype=np.uint64)
    keys_list, rows_list = [], []
    values = np.asarray(values, dtype=np.uint64)
    for order in orders:
        span = len(values) - order + 1
        if span <= 0:
            continue
        key = _mix(values[:span] ^ _SALTS[order])
        for offset in range(1, order):
            key = _mix(key + values[offset:offset + span])
        if order > 1:
            same_row = rows[:span] == rows[order - 1:order - 1 + span]
            key, owner = key[same_row], rows[:span][same_row]
        else:
            owner = rows
        keys_list.append(key)
        rows_list.append(owner)
    return np.concatenate(rows_list), np.concatenate(keys_list)


def row_counts(values: np.ndarray, offsets: np.ndarray, orders=None, rows: np.ndarray | None = None,
               chunk_rows: int = 20000):
    """Unique (row, feature) pairs with counts. `rows` selects/reorders rows (output row i = rows[i])."""
    if rows is None:
        rows = np.arange(len(offsets) - 1)
    out_rows, out_keys, out_counts = [], [], []
    for start in range(0, len(rows), chunk_rows):
        selected = rows[start:start + chunk_rows]
        lengths = (offsets[selected + 1] - offsets[selected]).astype(np.int64)
        if len(selected) and np.all(np.diff(selected) == 1):
            chunk_values = np.asarray(values[offsets[selected[0]]:offsets[selected[-1] + 1]])
        else:
            chunk_values = np.concatenate([np.asarray(values[offsets[r]:offsets[r + 1]]) for r in selected]) \
                if len(selected) else np.zeros(0, np.uint64)
        owner, key = _chunk_keys(chunk_values, lengths, orders)
        order = np.lexsort((key, owner))
        owner, key = owner[order], key[order]
        if len(key):
            boundary = np.ones(len(key), dtype=bool)
            boundary[1:] = (key[1:] != key[:-1]) | (owner[1:] != owner[:-1])
            first = np.flatnonzero(boundary)
            counts = np.diff(np.append(first, len(key))).astype(np.int32)
            out_rows.append(owner[first].astype(np.int64) + start)
            out_keys.append(key[first])
            out_counts.append(counts)
    if not out_rows:
        return np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.int32)
    return np.concatenate(out_rows), np.concatenate(out_keys), np.concatenate(out_counts)


class Tfidf:
    """A fitted vocabulary + idf; transform() maps (row, key, count) triples to a CSR matrix."""

    def __init__(self, vocabulary: np.ndarray, idf: np.ndarray, n_fit: int):
        self.vocabulary, self.idf, self.n_fit = vocabulary, idf, n_fit

    @classmethod
    def fit(cls, rows, keys, fit_mask_rows: np.ndarray) -> "Tfidf":
        selected = fit_mask_rows[rows]
        vocabulary, df = np.unique(keys[selected], return_counts=True)
        n_fit = int(fit_mask_rows.sum())
        idf = np.log((1.0 + n_fit) / (1.0 + df)) + 1.0
        return cls(vocabulary, idf, n_fit)

    def transform(self, rows, keys, counts, n_rows: int, weighting: str = "tfidf") -> sparse.csr_matrix:
        if len(self.vocabulary) == 0:
            return sparse.csr_matrix((n_rows, 0), dtype=np.float32)
        column = np.searchsorted(self.vocabulary, keys)
        np.minimum(column, len(self.vocabulary) - 1, out=column)
        known = self.vocabulary[column] == keys
        rows, column, counts = rows[known], column[known], counts[known]
        if weighting == "tfidf":
            data = (1.0 + np.log(counts.astype(np.float64))) * self.idf[column]
        elif weighting == "binary_idf":
            data = self.idf[column].copy()
        else:
            raise ValueError(weighting)
        norms = np.sqrt(np.bincount(rows, weights=data * data, minlength=n_rows))
        data /= norms[rows]
        indptr = np.zeros(n_rows + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=n_rows), out=indptr[1:])
        matrix = sparse.csr_matrix((data.astype(np.float32), column.astype(np.int32), indptr),
                                   shape=(n_rows, len(self.vocabulary)))
        matrix.has_sorted_indices = True
        return matrix

    def oov_fraction(self, keys, counts, row_mask) -> float:
        column = np.searchsorted(self.vocabulary, keys[row_mask])
        np.minimum(column, len(self.vocabulary) - 1, out=column)
        known = self.vocabulary[column] == keys[row_mask]
        total = counts[row_mask].sum()
        return float(counts[row_mask][~known].sum() / total) if total else 0.0


def build_view_matrix(features_dir: Path, view: str, orders, fit_mask_rows: np.ndarray,
                      weighting: str = "tfidf") -> tuple[sparse.csr_matrix, dict]:
    values = np.load(Path(features_dir) / f"{view}.values.npy", mmap_mode="r")
    offsets = np.load(Path(features_dir) / f"{view}.offsets.npy")
    rows, keys, counts = row_counts(values, offsets, orders)
    model = Tfidf.fit(rows, keys, fit_mask_rows)
    n_rows = len(offsets) - 1
    matrix = model.transform(rows, keys, counts, n_rows, weighting)
    query_mask = ~fit_mask_rows[rows]
    info = {"view": view, "orders": list(orders) if orders else None, "vocabulary": int(len(model.vocabulary)),
            "nnz": int(matrix.nnz), "empty_rows": int(np.count_nonzero(np.diff(matrix.indptr) == 0)),
            "query_oov_fraction": model.oov_fraction(keys, counts, query_mask)}
    return matrix, info


def save_csr(path: Path, matrix: sparse.csr_matrix) -> None:
    np.savez(path, data=matrix.data, indices=matrix.indices, indptr=matrix.indptr, shape=np.array(matrix.shape))


def load_csr(path: Path) -> sparse.csr_matrix:
    with np.load(path) as f:
        return sparse.csr_matrix((f["data"], f["indices"], f["indptr"]), shape=tuple(f["shape"]))
