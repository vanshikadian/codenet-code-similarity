"""Search engine of the website: loads an index bundle and scores programs.

The similarity of a corpus program d to a query program q is the weighted mean
    s(q, d) = (w_lssi * cos_LSSI(q, d) + sum_v w_v * cos_v(q, d)) / (w_lssi + sum_v w_v)
of the LSSI cosine (a linear index learned on the features of normalized code) and the TF-IDF cosines of
three views (raw tokens, literals and API-aware tokens). A new program goes through the same extraction
code, TF-IDF vocabularies and idf, and LSSI embedding table as the corpus programs.

The bundle is built with the full lexstruct package (python -m lexstruct.search build ...).
"""
from __future__ import annotations

import ast
import hashlib
import json
import keyword
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from .extract import hash_list, string_views
from .features import decode
from .neural.inputs import normalized_source
from .tfidf import Tfidf, row_counts
from .vectorize import VIEW_SPECS

FORMAT = 1
FAMILIES_USED = ("base", "nm")
HASH_MULTIPLIER = 2654435761  # column id -> LSSI embedding bucket, as in training


class QueryError(ValueError):
    """A program the extractor cannot read (decoding or parsing failed)."""


def text_key(text: str) -> int:
    """Whitespace-insensitive key used to recognise a corpus program given as text."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")]
    digest = hashlib.blake2b("\n".join(lines).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def display_text(raw: bytes) -> str:
    try:
        return decode(raw)[0]
    except (UnicodeError, LookupError, SyntaxError):
        return raw.decode("utf-8", errors="replace")


def _load_csr(prefix: Path, shape, mmap: bool = False) -> sparse.csr_matrix:
    mode = "r" if mmap else None
    data = np.load(f"{prefix}.data.npy", mmap_mode=mode)
    indices = np.load(f"{prefix}.indices.npy", mmap_mode=mode)
    indptr = np.load(f"{prefix}.indptr.npy")
    matrix = sparse.csr_matrix((data, indices, indptr), shape=tuple(shape), copy=False)
    matrix.has_sorted_indices = True
    return matrix


@dataclass
class Program:
    """One featurized program: L2-normalised TF-IDF rows per view and its LSSI embedding."""
    text: str
    vectors: dict
    lssi: np.ndarray
    removed_statements: int
    names: list
    known_id: str | None = None
    normalized: str | None = None


@dataclass
class Hit:
    rank: int
    program_id: str
    problem: str
    similarity: float   # weighted mean of the component cosines
    score: float        # the ranking score (after query expansion, when it is used)


@dataclass
class Result:
    method: str
    hits: list
    seconds: float
    order: np.ndarray = field(repr=False)


class Engine:
    """mmap=True maps the large corpus matrices from disk (page cache) instead of copying them into memory,
    which keeps the process small on hosts with a tight memory limit."""

    def __init__(self, bundle, mmap: bool = False):
        self.dir = Path(bundle)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        if self.meta.get("format") != FORMAT:
            raise ValueError(f"bundle format {self.meta.get('format')} != {FORMAT}: rebuild the bundle")
        self.programs = json.loads((self.dir / "programs.json").read_text())
        self.row_of = {pid: i for i, pid in enumerate(self.programs)}
        self.gallery_rows = np.load(self.dir / "gallery_rows.npy")
        self.gallery_ids = [self.programs[r] for r in self.gallery_rows]
        self.gallery_index = {pid: i for i, pid in enumerate(self.gallery_ids)}
        problems = [pid.split("/")[0] for pid in self.gallery_ids]
        self.problem_names = sorted(set(pid.split("/")[0] for pid in self.programs))
        code = {p: i for i, p in enumerate(self.problem_names)}
        self.gallery_problem = np.array([code[p] for p in problems], dtype=np.int32)
        self.problem_sizes = Counter(problems)
        self.models = {}
        for name, info in self.meta["views"].items():
            self.models[name] = Tfidf(np.load(self.dir / "views" / f"{name}.vocab.npy"),
                                      np.load(self.dir / "views" / f"{name}.idf.npy"), info["n_fit"])
        fz = self.meta["fused"]
        self.fused = _load_csr(self.dir / "fused", fz["shape"], mmap)
        self.fused_order, self.fused_offsets, self.fused_weights = fz["order"], fz["offsets"], fz["weights"]
        lz = self.meta["lssi"]
        self.lssi_cfg = lz
        self.lssi_gallery = np.load(self.dir / "lssi_gallery.npy").astype(np.float32)
        self.lssi_table = np.load(self.dir / "lssi_weights.npy", mmap_mode="r")
        self.total_weight = float(sum(self.fused_weights.values()) + lz["weight"])
        self.qe = self.meta.get("qe")
        self.source_offsets = np.load(self.dir / "sources.offsets.npy")
        self.sources = np.memmap(self.dir / "sources.bin", dtype=np.uint8, mode="r")
        self._keys = None

    # ----------------------------------------------------------------- programs
    def raw_source(self, program_id: str) -> bytes:
        r = self.row_of[program_id]
        return bytes(self.sources[self.source_offsets[r]:self.source_offsets[r + 1]])

    def source(self, program_id: str) -> str:
        return display_text(self.raw_source(program_id))

    def lookup(self, text: str) -> str | None:
        """The corpus program with exactly this code (up to trailing whitespace), if any."""
        if self._keys is None:
            keys = np.load(self.dir / "sources.keys.npy")
            self._keys = {int(k): i for i, k in enumerate(keys)}
        row = self._keys.get(text_key(text))
        return None if row is None else self.programs[row]

    def _vector(self, name: str, hashed: np.ndarray) -> sparse.csr_matrix:
        model = self.models[name]
        if len(hashed) == 0:
            return sparse.csr_matrix((1, len(model.vocabulary)), dtype=np.float32)
        rows, keys, counts = row_counts(hashed, np.array([0, len(hashed)], dtype=np.int64), VIEW_SPECS[name][1])
        return model.transform(rows, keys, counts, 1)

    def featurize(self, text: str) -> Program:
        known = self.lookup(text)
        raw = self.raw_source(known) if known else text.encode("utf-8")
        status, views, info = string_views(raw, 2, FAMILIES_USED)
        if status == "decode_error":
            raise QueryError("The text could not be decoded.")
        if status != "ok":
            try:
                ast.parse(display_text(raw))
            except SyntaxError as error:
                raise QueryError(f"This is not valid Python 3 code (line {error.lineno}: {error.msg}).") from None
            raise QueryError(f"This program could not be read ({info.get('error', status)}).")
        if not views["raw"]:
            raise QueryError("There is no code to compare, only comments or blank lines.")
        vectors = {name: self._vector(name, hash_list(views[VIEW_SPECS[name][0]])) for name in self.models}
        names = sorted({t[5:] for t in views["api_nm"] if t.startswith("NAME:") and t != "NAME:ID"
                        and not keyword.iskeyword(t[5:]) and not keyword.issoftkeyword(t[5:])})
        text = display_text(raw)
        try:
            normalized = normalized_source(text)
        except Exception:  # shown for information only; the views fall back exactly as in extraction
            normalized = None
        return Program(text=text, vectors=vectors, lssi=self._lssi(vectors),
                       removed_statements=int(info.get("pruned_statements_nm", 0)), names=names, known_id=known,
                       normalized=normalized)

    def _lssi(self, vectors: dict) -> np.ndarray:
        cols, data = [], []
        for (name, weight), offset in zip(self.lssi_cfg["views"].items(), self.lssi_cfg["offsets"]):
            v = vectors[name]
            cols.append(v.indices.astype(np.int64) + offset)
            data.append(v.data.astype(np.float32) * np.float32(np.sqrt(weight)))
        cols, data = np.concatenate(cols), np.concatenate(data)
        buckets = (cols * HASH_MULTIPLIER) % (2 ** 31) % self.lssi_cfg["buckets"]
        z = data @ np.asarray(self.lssi_table[buckets], dtype=np.float32) if len(cols) else \
            np.zeros(self.lssi_cfg["dim"], dtype=np.float32)
        return (z / max(float(np.linalg.norm(z)), 1e-12)).astype(np.float32)

    # ----------------------------------------------------------------- search
    def _fused_query(self, program: Program) -> np.ndarray:
        q = np.zeros(self.fused.shape[1], dtype=np.float32)
        for name, offset in zip(self.fused_order, self.fused_offsets):
            v = program.vectors[name]
            q[v.indices + offset] = v.data * np.float32(np.sqrt(self.fused_weights[name]))
        return q

    def _expand(self, base: np.ndarray) -> np.ndarray:
        """Two-stage query expansion: the top-m programs re-score the top-depth candidates."""
        depth, m, alpha, beta = (self.qe[k] for k in ("depth", "m", "alpha", "beta"))
        depth = min(int(depth), len(base) - 1)
        top = np.argpartition(-base, depth)[:depth]
        top = top[np.lexsort((top, -base[top]))]
        neighbours = top[:int(m)]
        weights = (np.maximum(base[neighbours], 0.0) ** alpha * beta).astype(np.float32)
        sims = (self.fused[neighbours] @ self.fused[top].T).toarray()
        sims += np.float32(self.lssi_cfg["weight"]) * (self.lssi_gallery[neighbours] @ self.lssi_gallery[top].T)
        out = base.copy()
        out[top] = base[top] + weights @ sims
        return out

    def search(self, program: Program, method: str = "ours", k: int = 10, expand: bool = False) -> Result:
        """Rank the whole corpus by similarity. A corpus program given as the query is left out of its results."""
        if method != "ours":
            raise ValueError(method)
        t0 = time.perf_counter()
        base = self.fused @ self._fused_query(program)
        base += np.float32(self.lssi_cfg["weight"]) * (self.lssi_gallery @ program.lssi)
        score = self._expand(base) if expand and self.qe else base
        similarity = base / np.float32(self.total_weight)
        order = np.lexsort((np.arange(len(score)), -score))
        if program.known_id in self.gallery_index:
            order = order[order != self.gallery_index[program.known_id]]
        hits = [Hit(rank=i + 1, program_id=self.gallery_ids[g], problem=self.gallery_ids[g].split("/")[0],
                    similarity=float(similarity[g]), score=float(score[g])) for i, g in enumerate(order[:k])]
        return Result(method=method, hits=hits, seconds=time.perf_counter() - t0, order=order)

    # ----------------------------------------------------------------- pairs
    def similarity(self, a: Program, b: Program) -> tuple[float, list]:
        """The similarity of two programs (the score that orders search results without query expansion).
        Returns (score, [(component, cosine, weight), ...]) with the components by decreasing weight."""
        parts = [("lssi", float(a.lssi @ b.lssi), float(self.lssi_cfg["weight"]))]
        for name in self.fused_order:
            cosine = float(a.vectors[name].multiply(b.vectors[name]).sum())
            parts.append((name, cosine, float(self.fused_weights[name])))
        parts.sort(key=lambda part: -part[2])
        return sum(c * w for _, c, w in parts) / self.total_weight, parts

    def reference_pairs(self, n: int = 4000, seed: int = 7) -> dict:
        """Similarities of random pairs of corpus programs from the test problems (never used for training or
        tuning): n pairs that solve the same task and n pairs that solve different tasks, each sorted."""
        split = self.meta.get("split_of_problem", {})
        held_out = [i for i, p in enumerate(self.problem_names) if split.get(p) == "test"]
        held_out = held_out or list(range(len(self.problem_names)))
        members = {}
        for row in np.flatnonzero(np.isin(self.gallery_problem, held_out)):
            members.setdefault(int(self.gallery_problem[row]), []).append(int(row))
        problems = sorted(p for p, rows in members.items() if len(rows) > 1)
        rng = np.random.default_rng(seed)
        same, different = ([], []), ([], [])
        for p in rng.choice(problems, size=n):
            x, y = rng.choice(members[int(p)], size=2, replace=False)
            same[0].append(x)
            same[1].append(y)
        for _ in range(n):
            p, q = rng.choice(problems, size=2, replace=False)
            different[0].append(rng.choice(members[int(p)]))
            different[1].append(rng.choice(members[int(q)]))

        def scores(pairs) -> np.ndarray:
            x, y = np.asarray(pairs[0]), np.asarray(pairs[1])
            views = np.asarray(self.fused[x].multiply(self.fused[y]).sum(axis=1)).ravel()
            dense = np.einsum("ij,ij->i", self.lssi_gallery[x], self.lssi_gallery[y])
            return np.sort((views + np.float32(self.lssi_cfg["weight"]) * dense) / np.float32(self.total_weight))

        return {"same": scores(same), "different": scores(different), "problems": len(problems), "pairs": n}

    def warm_up(self) -> None:
        """Search once, so that the first real search does not wait for the corpus matrices to be read from disk."""
        self.search(self.featurize("print(sum(map(int, input().split())))"), k=1, expand=False)
