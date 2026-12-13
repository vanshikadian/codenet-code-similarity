"""Parallel extraction of every view for all query and retrieval-corpus programs.

Output (in --out):
  program_ids.json                    row order (lexicographic program_id, as the evaluation matrices)
  <view>.values.npy / <view>.offsets.npy   hashed tokens (token views) or hashed features (bag views)
  extraction_summary.json             statuses, timings, pruning statistics

Usage:
  python -m lexstruct.extract --source-root DATA/Project_CodeNet_Python800 \
      --memberships memberships.json --out work/features --workers 8
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .features import ExtractionError, analyse_text, decode, normalised_views, parse

TOKEN_VIEWS = ("raw", "masked", "api", "masked_np", "api_np", "masked_pr", "api_pr", "masked_nm", "api_nm")
BAG_VIEWS = ("ast", "wl", "lit", "ident", "wl_pr", "wl_nm")
ALL_VIEWS = TOKEN_VIEWS + BAG_VIEWS
FAMILIES = {"base": ("raw", "masked", "api", "ast", "wl", "lit", "ident"), "np": ("masked_np", "api_np"),
            "pr": ("masked_pr", "api_pr", "wl_pr"), "nm": ("masked_nm", "api_nm", "wl_nm")}

_CACHE: dict[str, int] = {}


def h64(text: str) -> int:
    value = _CACHE.get(text)
    if value is None:
        value = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")
        if len(_CACHE) < 2_000_000:
            _CACHE[text] = value
    return value


def hash_list(items: list[str]) -> np.ndarray:
    return np.fromiter((h64(s) for s in items), dtype=np.uint64, count=len(items))


def extract_one(path: str, wl_depth: int = 2, families=("base", "np", "pr")) -> tuple[str, dict, dict]:
    return extract_bytes(Path(path).read_bytes(), wl_depth, families)


def extract_bytes(raw: bytes, wl_depth: int = 2, families=("base", "np", "pr")) -> tuple[str, dict, dict]:
    """Hashed views of one program's source bytes (the corpus path and the search service share it)."""
    status, views, info = string_views(raw, wl_depth, families)
    if status != "ok":
        return status, {}, info
    wanted = [name for family in families for name in FAMILIES[family]]
    return "ok", {name: hash_list(views[name]) for name in wanted}, info


def string_views(raw: bytes, wl_depth: int = 2, families=("base", "np", "pr")) -> tuple[str, dict, dict]:
    """Every view of one program as lists of strings, before hashing."""
    try:
        text, _ = decode(raw)
    except (UnicodeError, LookupError, SyntaxError) as error:
        return "decode_error", {}, {"error": f"{type(error).__name__}: {error}"}
    try:
        views = analyse_text(text, wl_depth=wl_depth)
    except ExtractionError as error:
        return error.status, {}, {"error": str(error)}
    tree = views.pop("_tree")
    info = {"tokens": len(views["raw"])}
    try:
        if "np" in families:
            normal, _ = normalised_views(tree, prune=False, wl_depth=wl_depth)
            views["masked_np"], views["api_np"] = normal["masked"], normal["api"]
            info.update(tokens_np=len(normal["api"]))
        if "pr" in families:
            pruned, removed = normalised_views(parse(text), prune=True, wl_depth=wl_depth)
            views["masked_pr"], views["api_pr"], views["wl_pr"] = pruned["masked"], pruned["api"], pruned["wl"]
            info.update(pruned_statements=removed, tokens_pr=len(pruned["api"]))
        if "nm" in families:
            more, removed = normalised_views(parse(text), prune=True, wl_depth=wl_depth, inline=True, fold=True)
            views["masked_nm"], views["api_nm"], views["wl_nm"] = more["masked"], more["api"], more["wl"]
            info.update(tokens_nm=len(more["api"]), pruned_statements_nm=removed)
    except Exception as error:  # unparse round trip failed: fall back to the original views
        for suffix in ("_np", "_pr", "_nm"):
            for base in ("api", "masked", "wl"):
                views.setdefault(base + suffix, views[base])
        info.update(normalise_error=f"{type(error).__name__}: {error}")
    return "ok", views, info


def _work(task):
    chunk_index, paths, wl_depth, families = task
    names = [name for family in families for name in FAMILIES[family]]
    lengths = {name: np.zeros(len(paths), dtype=np.int32) for name in names}
    values = {name: [] for name in names}
    statuses, infos = [], []
    for i, path in enumerate(paths):
        status, views, info = extract_one(path, wl_depth, families)
        statuses.append(status)
        infos.append(info)
        for name in names:
            array = views.get(name)
            if array is not None:
                lengths[name][i] = len(array)
                values[name].append(array)
    packed = {name: (lengths[name], np.concatenate(values[name]) if values[name] else np.zeros(0, np.uint64))
              for name in names}
    return chunk_index, packed, statuses, infos


def run(source_root: Path, memberships: Path, out: Path, workers: int = 2, chunk: int = 1000,
        wl_depth: int = 2, limit: int | None = None, families=("base", "np", "pr", "nm")) -> dict:
    started = time.perf_counter()
    members = json.loads(Path(memberships).read_text())
    program_ids = sorted(members["query_ids"] + members["gallery_ids"])
    if len(set(program_ids)) != len(program_ids):
        raise ValueError("query and gallery memberships overlap")
    if limit:
        program_ids = program_ids[:limit]
    families = tuple(families)
    names = [name for family in families for name in FAMILIES[family]]
    out.mkdir(parents=True, exist_ok=True)
    paths = [str(Path(source_root) / f"{pid}.py") for pid in program_ids]
    tasks = [(k, paths[s:s + chunk], wl_depth, families) for k, s in enumerate(range(0, len(paths), chunk))]
    chunk_dir = out / "chunks"
    chunk_dir.mkdir(exist_ok=True)
    meta = {}
    context = get_context("fork" if sys.platform != "win32" else "spawn")
    with context.Pool(workers) as pool:
        for done, (k, packed, statuses, infos) in enumerate(pool.imap_unordered(_work, tasks), 1):
            arrays = {}
            for name, (lengths, values) in packed.items():
                arrays[name + "__len"] = lengths
                arrays[name + "__val"] = values
            np.savez(chunk_dir / f"chunk_{k:05d}.npz", **arrays)  # keep the parent's memory flat
            meta[k] = (statuses, infos)
            del packed, arrays
            if done % 20 == 0 or done == len(tasks):
                print(f"extracted {min(done * chunk, len(paths)):,}/{len(paths):,} programs "
                      f"({time.perf_counter() - started:.0f}s)", flush=True)
    order = sorted(meta)
    statuses = [s for k in order for s in meta[k][0]]
    infos = [i for k in order for i in meta[k][1]]
    for name in names:
        lengths, values = [], []
        for k in order:
            with np.load(chunk_dir / f"chunk_{k:05d}.npz") as part:
                lengths.append(part[name + "__len"])
                values.append(part[name + "__val"])
        lengths = np.concatenate(lengths).astype(np.int64)
        offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
        np.cumsum(lengths, out=offsets[1:])
        np.save(out / f"{name}.values.npy", np.concatenate(values))
        np.save(out / f"{name}.offsets.npy", offsets)
        del lengths, values
    for k in order:
        (chunk_dir / f"chunk_{k:05d}.npz").unlink()
    chunk_dir.rmdir()
    (out / "program_ids.json").write_text(json.dumps(program_ids))
    failures = {pid: (status, info.get("error")) for pid, status, info in zip(program_ids, statuses, infos)
                if status != "ok"}
    tokens = np.array([i.get("tokens", 0) for i in infos])
    summary = {"programs": len(program_ids), "ok": statuses.count("ok"), "failures": failures,
               "normalise_errors": sum("normalise_error" in i for i in infos), "families": list(families),
               "views": names, "token_count_mean": float(tokens.mean()), "wl_depth": wl_depth,
               "python": platform.python_version(), "workers": workers}
    for suffix, key in (("pr", "pruned_statements"), ("nm", "pruned_statements_nm")):
        if suffix in families:
            removed = np.array([i.get(key, 0) for i in infos])
            reduced = np.array([i.get(f"tokens_{suffix}", i.get("tokens", 0)) for i in infos])
            summary[suffix] = {"programs_with_removals": int(np.count_nonzero(removed)),
                               "statements_removed": int(removed.sum()),
                               "token_count_mean": float(reduced.mean()),
                               "token_reduction_fraction": float(1 - reduced.sum() / max(tokens.sum(), 1))}
            np.save(out / f"removed_statements_{suffix}.npy", removed.astype(np.int32))
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    name = "extraction_summary.json" if set(families) >= {"base"} else f"extraction_summary_{'_'.join(families)}.json"
    (out / name).write_text(json.dumps(summary, indent=1))
    return summary


def load_view(features_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.load(Path(features_dir) / f"{name}.values.npy", mmap_mode="r")
    offsets = np.load(Path(features_dir) / f"{name}.offsets.npy")
    return values, offsets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--memberships", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    parser.add_argument("--chunk", type=int, default=1000)
    parser.add_argument("--wl-depth", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--families", nargs="+", default=["base", "np", "pr", "nm"], choices=sorted(FAMILIES))
    args = parser.parse_args(argv)
    summary = run(args.source_root, args.memberships, args.out, args.workers, args.chunk, args.wl_depth, args.limit,
                  args.families)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1))
    print(f"failures: {len(summary['failures'])}")


if __name__ == "__main__":
    main()
