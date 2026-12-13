"""Search service behind the demo website: a self-contained index bundle and a query engine.

The engine serves the CPU method evaluated in the report, unchanged:
    s(q, d) = w_lssi * cos_LSSI(q, d) + sum_v w_v * cos_v(q, d)      (v: raw tokens, literals, API-aware tokens)
followed by exact query expansion on the top 1,000, plus the masked TF-IDF baseline of the proposal.
A pasted program goes through the corpus extraction code itself (lexstruct.extract.string_views), the
TF-IDF vocabularies and idf fitted on the retrieval corpus, and the trained LSSI embedding table.

Build the bundle once (CPU; about 15 minutes with 4 cores, most of it re-training LSSI to keep its weights):
  python -m lexstruct.search build --features WORK/features --memberships memberships.json \
      --splits problem_splits.json --source-root DATA/Project_CodeNet_Python800 \
      --selected WORK/runs/lexstruct/selected.json --out WORK/app_bundle --threads 4 [--check-lssi WORK/runs/lssi]
Check it against the evaluation's TF-IDF matrices and per-query test results:
  python -m lexstruct.search check --bundle WORK/app_bundle --tfidf WORK/tfidf \
      --per-query WORK/runs/lexstruct/final/per_query_test.csv --queries 200
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import hashlib
import json
import keyword
import platform
import shutil
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse

from .extract import hash_list, string_views
from .features import decode
from .neural.inputs import normalized_source
from .tfidf import Tfidf, load_csr, row_counts, save_csr
from .vectorize import VIEW_SPECS

FORMAT = 1
FAMILIES_USED = ("base", "nm")
# the frozen settings of the report (validation-selected); --selected reads them from the tune job instead
DEFAULT_SELECTED = {"views": {"masked_nm": 0.0, "api_nm": 0.01, "wl_nm": 0.0, "lit": 0.02, "raw": 0.2},
                    "dense": {"lssi": {"weight": 1.0}},
                    "qe": {"depth": 1000, "m": 20, "alpha": 1.0, "beta": 2.0}}
LSSI_CONFIG = {"views": {"masked_nm": 1.0, "wl_nm": 0.5, "lit": 0.5}, "buckets": 2 ** 19, "dim": 128, "epochs": 12,
               "eval_every": 4, "batch_problems": 128, "per_problem": 4, "lr": 3e-3, "temperature": 0.05, "seed": 881}
TEAM_VIEW = "masked"
HASH_MULTIPLIER = 2654435761  # lexstruct.neural.linear: column id -> embedding bucket
TALK_EXAMPLE = "p03760/s063871162"
VIEW_LABELS = {"lssi": "LSSI (learned)", "api_nm": "API-aware tokens", "wl_nm": "AST subtrees",
               "masked_nm": "Normalized tokens", "lit": "Literals", "raw": "Raw tokens", "masked": "Baseline TF-IDF"}


class QueryError(ValueError):
    """A program the extractor cannot read (decoding or parsing failed)."""


def text_key(text: str) -> int:
    """Whitespace-insensitive key used to recognise a pasted benchmark program."""
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").strip().split("\n")]
    digest = hashlib.blake2b("\n".join(lines).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def showcase_queries(per_query_csv: Path, test_queries, ours_min: float = 0.9, team_max: float = 0.2) -> dict:
    """Test queries on which the baseline TF-IDF fails and ours succeeds (a labelled demo button, not a metric)."""
    opener = gzip.open if str(per_query_csv).endswith(".gz") else open
    with opener(per_query_csv, "rt") as handle:
        rows = list(csv.DictReader(handle))
    p10 = {(r["method"], r["query_id"]): float(r["precision@10"]) for r in rows}
    chosen = sorted(q for q in test_queries if p10.get(("lexstruct_fusion_qe", q), 0.0) >= ours_min
                    and p10.get(("tfidf_masked", q), 1.0) <= team_max)
    return {"queries": chosen, "rule": f"test queries with P@10 >= {ours_min:g} for ours and <= {team_max:g} for "
                                       f"the masked TF-IDF baseline in the final evaluation",
            "out_of": len(test_queries)}


def display_text(raw: bytes) -> str:
    try:
        return decode(raw)[0]
    except (UnicodeError, LookupError, SyntaxError):
        return raw.decode("utf-8", errors="replace")


def _save_csr(prefix: Path, matrix: sparse.csr_matrix) -> dict:
    matrix = matrix.tocsr()
    matrix.sort_indices()
    np.save(f"{prefix}.data.npy", matrix.data.astype(np.float32, copy=False))
    np.save(f"{prefix}.indices.npy", matrix.indices.astype(np.int32, copy=False))
    np.save(f"{prefix}.indptr.npy", matrix.indptr.astype(np.int64, copy=False))
    return {"shape": list(matrix.shape), "nnz": int(matrix.nnz)}


def _load_csr(prefix: Path, shape, mmap: bool = False) -> sparse.csr_matrix:
    mode = "r" if mmap else None
    data = np.load(f"{prefix}.data.npy", mmap_mode=mode)
    indices = np.load(f"{prefix}.indices.npy", mmap_mode=mode)
    indptr = np.load(f"{prefix}.indptr.npy")
    matrix = sparse.csr_matrix((data, indices, indptr), shape=tuple(shape), copy=False)
    matrix.has_sorted_indices = True
    return matrix


# ============================================================================= build
def _fit_view(features: Path, name: str, fit_mask: np.ndarray) -> tuple[Tfidf, sparse.csr_matrix]:
    stream, orders = VIEW_SPECS[name]
    values = np.load(features / f"{stream}.values.npy", mmap_mode="r")
    offsets = np.load(features / f"{stream}.offsets.npy")
    rows, keys, counts = row_counts(values, offsets, orders)
    model = Tfidf.fit(rows, keys, fit_mask)
    matrix = model.transform(rows, keys, counts, len(offsets) - 1)
    return model, matrix


def build(args) -> dict:
    started = time.perf_counter()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    features = Path(args.features)
    program_ids = json.loads((features / "program_ids.json").read_text())
    members = json.loads(Path(args.memberships).read_text())
    splits = json.loads(Path(args.splits).read_text())
    split_of = {p: s for s in ("development", "validation", "test") for p in splits[s]}
    gallery = set(members["gallery_ids"])
    fit_mask = np.array([pid in gallery for pid in program_ids], dtype=bool)
    gallery_rows = np.flatnonzero(fit_mask)
    selected = json.loads(Path(args.selected).read_text()) if args.selected else DEFAULT_SELECTED
    fused_weights = {n: float(w) for n, w in selected["views"].items() if float(w)}
    lssi_weight = float(selected["dense"]["lssi"]["weight"])
    qe = selected.get("qe")
    work = out / "_build"
    (work / "tfidf").mkdir(parents=True, exist_ok=True)
    (work / "tfidf" / "program_ids.json").write_text(json.dumps(program_ids))
    (out / "views").mkdir(exist_ok=True)
    meta = {"format": FORMAT, "created": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version(),
            "counts": {"programs": len(program_ids), "gallery": int(fit_mask.sum()),
                       "queries": len(members["query_ids"]), "problems": len({p.split("/")[0] for p in program_ids})},
            "views": {}, "timings": {}}

    # 1) TF-IDF vocabularies and idf (fitted on the retrieval corpus), corpus matrices
    fused_parts = {}
    needed = list(dict.fromkeys(list(fused_weights) + list(LSSI_CONFIG["views"]) + [TEAM_VIEW]))
    for name in needed:
        t0 = time.perf_counter()
        model, matrix = _fit_view(features, name, fit_mask)
        np.save(out / "views" / f"{name}.vocab.npy", model.vocabulary)
        np.save(out / "views" / f"{name}.idf.npy", model.idf)
        meta["views"][name] = {"orders": list(VIEW_SPECS[name][1]) if VIEW_SPECS[name][1] else None,
                               "vocabulary": int(len(model.vocabulary)), "n_fit": int(model.n_fit)}
        if name in LSSI_CONFIG["views"]:
            save_csr(work / "tfidf" / f"{name}.npz", matrix)
        if name in fused_weights:
            fused_parts[name] = (matrix[gallery_rows] * np.float32(np.sqrt(fused_weights[name]))).tocsr()
        if name == TEAM_VIEW:
            meta["team"] = {"view": name, **_save_csr(out / "team", matrix[gallery_rows])}
        del matrix
        meta["timings"][f"view_{name}"] = round(time.perf_counter() - t0, 1)
        print(f"view {name}: vocabulary {len(model.vocabulary):,} ({meta['timings'][f'view_{name}']}s)", flush=True)
    order = list(fused_weights)
    offsets = np.cumsum([0] + [meta["views"][n]["vocabulary"] for n in order]).tolist()
    fused = sparse.hstack([fused_parts.pop(n) for n in order], format="csr", dtype=np.float32)
    meta["fused"] = {"order": order, "weights": fused_weights, "offsets": offsets, **_save_csr(out / "fused", fused)}
    del fused

    # 2) LSSI, trained again with the report's settings so that its embedding table is kept
    t0 = time.perf_counter()
    lssi_dir = Path(args.lssi_dir) if args.lssi_dir else work / "lssi"
    if not (lssi_dir / "weights_best.npy").exists():
        from .neural import linear  # torch is needed for building only
        cfg = LSSI_CONFIG
        result = linear.run(argparse.Namespace(
            tfidf=work / "tfidf", memberships=Path(args.memberships), splits=Path(args.splits), views=dict(cfg["views"]),
            out=lssi_dir, buckets=cfg["buckets"], dim=cfg["dim"], epochs=cfg["epochs"], eval_every=cfg["eval_every"],
            batch_problems=cfg["batch_problems"], per_problem=cfg["per_problem"], lr=cfg["lr"],
            temperature=cfg["temperature"], threads=args.threads, seed=cfg["seed"], report_test=False,
            permute_labels=False, save_weights=True))
    else:
        result = json.loads((lssi_dir / "result.json").read_text())
    emb = np.load(lssi_dir / "embeddings_best.npy")
    if json.loads((lssi_dir / "program_ids.json").read_text()) != program_ids:
        raise ValueError("LSSI rows do not follow the feature rows")
    weights = np.load(lssi_dir / "weights_best.npy")
    shutil.copyfile(lssi_dir / "weights_best.npy", out / "lssi_weights.npy")
    gal = emb[gallery_rows].astype(np.float32)
    gal /= np.maximum(np.linalg.norm(gal, axis=1, keepdims=True), 1e-12)
    np.save(out / "lssi_gallery.npy", gal.astype(np.float16))
    lssi_offsets = np.cumsum([0] + [meta["views"][n]["vocabulary"] for n in LSSI_CONFIG["views"]]).tolist()
    meta["lssi"] = {**{k: v for k, v in LSSI_CONFIG.items()}, "weight": lssi_weight, "offsets": lssi_offsets,
                    "selected_epoch": result.get("selected_epoch"),
                    "validation_map": result.get("validation", {}).get("map")}
    if args.check_lssi:
        reference = np.load(Path(args.check_lssi) / "embeddings_best.npy")
        ref_ids = json.loads((Path(args.check_lssi) / "program_ids.json").read_text())
        if ref_ids == program_ids:
            diff = float(np.abs(reference.astype(np.float32) - emb.astype(np.float32)).max())
            meta["lssi"]["check"] = {"reference": str(args.check_lssi), "max_abs_difference": diff}
            print(f"LSSI embeddings vs {args.check_lssi}: max |difference| {diff:.3g}", flush=True)
    # a new program is encoded from the table: confirm on corpus rows that this reproduces the trained embeddings
    tfidf_parts = [load_csr(work / "tfidf" / f"{n}.npz") * np.float32(np.sqrt(w)) for n, w in LSSI_CONFIG["views"].items()]
    stacked = sparse.hstack(tfidf_parts, format="csr", dtype=np.float32)
    sample = np.random.default_rng(881).choice(len(program_ids), size=500, replace=False)
    cosines = []
    for r in sample:
        row = stacked[r]
        buckets = (row.indices.astype(np.int64) * HASH_MULTIPLIER) % (2 ** 31) % LSSI_CONFIG["buckets"]
        z = row.data @ weights[buckets].astype(np.float32)
        e = emb[r].astype(np.float32)
        cosines.append(float(z @ e / max(np.linalg.norm(z) * np.linalg.norm(e), 1e-12)))
    meta["lssi"]["table_check_min_cosine"] = min(cosines)
    print(f"LSSI table reproduces corpus embeddings: min cosine {min(cosines):.6f} on 500 rows", flush=True)
    del stacked, tfidf_parts, emb, weights, gal
    meta["timings"]["lssi"] = round(time.perf_counter() - t0, 1)

    # 3) source code of every program (for display) and keys to recognise pasted benchmark programs
    t0 = time.perf_counter()
    root = Path(args.source_root)
    lengths = np.zeros(len(program_ids), dtype=np.int64)
    keys = np.zeros(len(program_ids), dtype=np.uint64)
    with open(out / "sources.bin", "wb") as blob:
        for i, pid in enumerate(program_ids):
            raw = (root / f"{pid}.py").read_bytes()
            blob.write(raw)
            lengths[i] = len(raw)
            keys[i] = text_key(display_text(raw))
    source_offsets = np.zeros(len(program_ids) + 1, dtype=np.int64)
    np.cumsum(lengths, out=source_offsets[1:])
    np.save(out / "sources.offsets.npy", source_offsets)
    np.save(out / "sources.keys.npy", keys)
    meta["timings"]["sources"] = round(time.perf_counter() - t0, 1)

    # 4) ids, example queries, settings
    (out / "programs.json").write_text(json.dumps(program_ids))
    np.save(out / "gallery_rows.npy", gallery_rows.astype(np.int64))
    meta["queries"] = {s: sorted(q for q in members["query_ids"] if split_of[q.split("/")[0]] == s)
                       for s in ("test", "validation", "development")}
    meta["split_of_problem"] = split_of
    meta["qe"] = qe
    meta["examples"] = {"talk": TALK_EXAMPLE} if TALK_EXAMPLE in set(program_ids) else {}
    if args.summary:
        meta["evaluation"] = json.loads(Path(args.summary).read_text())
    if args.per_query:
        meta["showcase"] = showcase_queries(args.per_query, meta["queries"]["test"])
    meta["timings"]["total"] = round(time.perf_counter() - started, 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if not args.keep_build_files:
        shutil.rmtree(work, ignore_errors=True)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"bundle written to {out} ({size / 1e9:.2f} GB) in {meta['timings']['total']:.0f}s", flush=True)
    return meta


# ============================================================================= engine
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
    similarity: float   # interpretable: weighted mean cosine (ours) or cosine (baseline)
    score: float        # the ranking score (ours: after query expansion)


@dataclass
class Result:
    method: str
    hits: list
    seconds: float
    order: np.ndarray = field(repr=False)


class Engine:
    """mmap=True maps the large corpus matrices from disk (page cache) instead of copying them into memory,
    which keeps the process small on hosts with a tight memory limit; the first searches are then slower."""

    def __init__(self, bundle, load_team: bool = False, mmap: bool = False):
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
        self.team = _load_csr(self.dir / "team", self.meta["team"]["shape"], mmap) if load_team else None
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
        """The benchmark program with exactly this code (up to trailing whitespace), if any."""
        if self._keys is None:
            keys = np.load(self.dir / "sources.keys.npy")
            self._keys = {int(k): i for i, k in enumerate(keys)}
        row = self._keys.get(text_key(text))
        return None if row is None else self.programs[row]

    def split_of(self, program_id: str) -> str | None:
        return self.meta["split_of_problem"].get(program_id.split("/")[0])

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
        """Exact two-stage query expansion of lexstruct.retrieval.FusedIndex.rerank_qe."""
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

    def search(self, program: Program, method: str = "ours", k: int = 10, expand: bool = True) -> Result:
        """Rank the whole corpus. A pasted corpus program is left out of its own results."""
        t0 = time.perf_counter()
        if method == "ours":
            base = self.fused @ self._fused_query(program)
            base += np.float32(self.lssi_cfg["weight"]) * (self.lssi_gallery @ program.lssi)
            score = self._expand(base) if expand and self.qe else base
            similarity = base / np.float32(self.total_weight)
        elif method == "team":
            v = program.vectors[TEAM_VIEW]
            q = np.zeros(self.team.shape[1], dtype=np.float32)
            q[v.indices] = v.data
            score = similarity = self.team @ q
        else:
            raise ValueError(method)
        order = np.lexsort((np.arange(len(score)), -score))
        if program.known_id in self.gallery_index:
            order = order[order != self.gallery_index[program.known_id]]
        hits = [Hit(rank=i + 1, program_id=self.gallery_ids[g], problem=self.gallery_ids[g].split("/")[0],
                    similarity=float(similarity[g]), score=float(score[g])) for i, g in enumerate(order[:k])]
        return Result(method=method, hits=hits, seconds=time.perf_counter() - t0, order=order)

    def relevance(self, result: Result, problem: str, k: int = 10) -> dict:
        """Metrics of one ranking when the query's problem is known (as in the evaluation)."""
        code = self.problem_names.index(problem)
        relevant = self.gallery_problem[result.order] == code
        positions = np.flatnonzero(relevant) + 1
        if not len(positions):
            return {"relevant": 0}
        ap = float(np.mean(np.arange(1, len(positions) + 1) / positions))
        return {"relevant": int(len(positions)), "first_rank": int(positions[0]),
                "hits_at_k": int(relevant[:k].sum()), "precision@1": float(relevant[0]),
                "precision@10": float(relevant[:10].mean()), "ap": ap}

    def breakdown(self, program: Program, program_id: str) -> tuple:
        """Per-view cosine between a query and one corpus program (why it matched)."""
        other = self.featurize(self.source(program_id))
        rows = [("lssi", float(program.lssi @ other.lssi))]
        for name in ("api_nm", "wl_nm", "masked_nm", "lit", "raw", TEAM_VIEW):
            a, b = program.vectors[name], other.vectors[name]
            rows.append((name, float(a.multiply(b).sum())))
        shared = sorted(set(program.names) & set(other.names))
        return rows, shared, other

    # ----------------------------------------------------------------- pairs
    def similarity(self, a: Program, b: Program) -> tuple[float, list]:
        """The similarity of two programs: the weighted mean of the LSSI cosine and the cosines of the fused
        views, i.e. the ranking score of search() before query expansion, divided by the total weight.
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


# ============================================================================= check
def check(args) -> dict:
    """Does the service reproduce the evaluation? Same TF-IDF rows, same LSSI, same per-query results."""
    engine = Engine(args.bundle, load_team=True)
    rng = np.random.default_rng(881)
    report = {}
    if args.tfidf:
        ids = json.loads((Path(args.tfidf) / "program_ids.json").read_text())
        if ids != engine.programs:
            raise ValueError("tfidf rows differ from the bundle's programs")
        sample = rng.choice(len(ids), size=min(args.programs, len(ids)), replace=False)
        mismatches = Counter()
        lssi_cos = []
        matrices = {name: load_csr(Path(args.tfidf) / f"{name}.npz") for name in engine.models}
        for r in sample:
            prog = engine.featurize(engine.source(ids[r]))
            for name, matrix in matrices.items():
                ref, got = matrix[r], prog.vectors[name]
                same = (np.array_equal(ref.indices, got.indices)
                        and np.allclose(ref.data, got.data, rtol=1e-5, atol=1e-7))
                mismatches[name] += not same
            g = engine.gallery_index.get(ids[r])
            if g is not None:
                lssi_cos.append(float(prog.lssi @ engine.lssi_gallery[g]))
        report["tfidf_rows_checked"] = len(sample)
        report["tfidf_mismatches"] = dict(mismatches)
        report["lssi_min_cosine_vs_corpus_embedding"] = min(lssi_cos) if lssi_cos else None
        print(json.dumps(report, indent=1), flush=True)
    if args.per_query:
        opener = gzip.open if str(args.per_query).endswith(".gz") else open
        with opener(args.per_query, "rt") as handle:
            rows = [r for r in csv.DictReader(handle)]
        for method, name in (("ours", "lexstruct_fusion_qe"), ("team", "tfidf_masked")):
            ref = {r["query_id"]: r for r in rows if r["method"] == name and r.get("split", "test") == "test"}
            if not ref:
                continue
            queries = sorted(ref)
            chosen = [queries[i] for i in rng.choice(len(queries), size=min(args.queries, len(queries)), replace=False)]
            d_ap, same_p10, seconds = [], 0, []
            for q in chosen:
                prog = engine.featurize(engine.source(q))
                res = engine.search(prog, method)
                seconds.append(res.seconds)
                rel = engine.relevance(res, q.split("/")[0])
                d_ap.append(abs(rel["ap"] - float(ref[q]["map"])))
                same_p10 += abs(rel["precision@10"] - float(ref[q]["precision@10"])) < 1e-9
            report[method] = {"reference": name, "queries": len(chosen), "mean_abs_ap_difference": float(np.mean(d_ap)),
                              "max_abs_ap_difference": float(np.max(d_ap)), "same_precision@10": same_p10,
                              "median_seconds": float(np.median(seconds))}
            print(json.dumps({method: report[method]}, indent=1), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the index bundle for the website")
    b.add_argument("--features", type=Path, required=True)
    b.add_argument("--memberships", type=Path, required=True)
    b.add_argument("--splits", type=Path, required=True)
    b.add_argument("--source-root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--selected", type=Path, help="selected.json of the tune job (default: the report's settings)")
    b.add_argument("--summary", type=Path, help="optional summary_test.json to show the evaluated numbers")
    b.add_argument("--per-query", type=Path, help="optional per_query_test.csv: offers the 'hard case' examples")
    b.add_argument("--lssi-dir", type=Path, help="an LSSI run that already has weights_best.npy (skips training)")
    b.add_argument("--check-lssi", type=Path, help="an earlier LSSI run to compare the re-trained embeddings with")
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--keep-build-files", action="store_true")
    c = sub.add_parser("check", help="compare the service with the evaluation")
    c.add_argument("--bundle", type=Path, required=True)
    c.add_argument("--tfidf", type=Path)
    c.add_argument("--programs", type=int, default=300)
    c.add_argument("--per-query", type=Path)
    c.add_argument("--queries", type=int, default=200)
    a = sub.add_parser("annotate", help="add the evaluated numbers and hard-case examples to an existing bundle")
    a.add_argument("--bundle", type=Path, required=True)
    a.add_argument("--summary", type=Path)
    a.add_argument("--per-query", type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args)
    elif args.command == "check":
        check(args)
    else:
        meta_path = Path(args.bundle) / "meta.json"
        meta = json.loads(meta_path.read_text())
        if args.summary:
            meta["evaluation"] = json.loads(Path(args.summary).read_text())
        if args.per_query:
            meta["showcase"] = showcase_queries(args.per_query, meta["queries"]["test"])
            print(f"{len(meta['showcase']['queries'])} hard-case queries: {meta['showcase']['rule']}")
        meta_path.write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
