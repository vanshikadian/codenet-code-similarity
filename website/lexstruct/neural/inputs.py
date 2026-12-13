"""Model input texts for every query and corpus program.

kinds:
  canonical   the original CodeBERT input (embeddings.canonical_source): comments and docstrings
              blanked with spaces, everything else verbatim (positions preserved)
  pruned      unused-template pruning + ast.unparse (comments, docstrings, unused imports and
              helpers gone, formatting normalised) - shorter inputs, fewer truncations
  normalized  full normalization of the *_nm views: fast-I/O canonicalization, helper inlining,
              constant folding, pruning, ast.unparse

Usage:
  python -m lexstruct.neural.inputs --source-root DATA/Project_CodeNet_Python800 \
      --memberships memberships.json --out work/inputs --workers 8
"""
from __future__ import annotations

import argparse
import ast
import gzip
import json
import os
import tokenize
from multiprocessing import get_context
from pathlib import Path

from ..features import (canonicalize_input, decode, docstring_statements, fold_constants, inline_helpers, parse,
                        prune_unused, tokenize_text, without_docstrings)


def canonical_source(text: str) -> str:
    tokens = tokenize_text(text)
    tree = parse(text)
    retained = {id(t) for t in without_docstrings(tokens, docstring_statements(tree), text)}
    starts = [0]
    for i, ch in enumerate(text):
        if ch == "\n":
            starts.append(i + 1)
    chars = list(text)
    for token in tokens:
        if token.type != tokenize.COMMENT and id(token) in retained:
            continue
        begin = starts[token.start[0] - 1] + token.start[1]
        end = starts[token.end[0] - 1] + token.end[1]
        for i in range(begin, min(end, len(text))):
            if chars[i] != "\n":
                chars[i] = " "
    return "".join(chars)


def pruned_source(text: str) -> str:
    tree, _ = prune_unused(parse(text))
    return ast.unparse(tree)


def normalized_source(text: str) -> str:
    """Full normalization used by the *_nm views: fast-I/O canonicalization, helper inlining,
    constant folding, unused-template pruning, ast.unparse."""
    tree = canonicalize_input(parse(text))
    tree, _ = inline_helpers(tree)
    tree = fold_constants(tree)
    tree, _ = prune_unused(tree)
    return ast.unparse(tree)


KINDS = ("canonical", "pruned", "normalized")


def _one(path: str) -> tuple[str, str, str]:
    text, _ = decode(Path(path).read_bytes())
    try:
        canonical = canonical_source(text)
    except Exception:
        canonical = text
    try:
        pruned = pruned_source(text)
    except Exception:
        pruned = canonical
    try:
        normalized = normalized_source(text)
    except Exception:
        normalized = pruned
    return canonical, pruned, normalized


def build(source_root: Path, memberships: Path, out: Path, workers: int = 2) -> None:
    members = json.loads(Path(memberships).read_text())
    ids = sorted(members["query_ids"] + members["gallery_ids"])
    out.mkdir(parents=True, exist_ok=True)
    paths = [str(Path(source_root) / f"{pid}.py") for pid in ids]
    with get_context("fork").Pool(workers) as pool:
        results = pool.map(_one, paths, chunksize=500)
    for index, kind in enumerate(KINDS):
        with gzip.open(out / f"{kind}.jsonl.gz", "wt", encoding="utf-8") as handle:
            for pid, texts in zip(ids, results):
                handle.write(json.dumps({"program_id": pid, "text": texts[index]}, ensure_ascii=False) + "\n")
    (out / "program_ids.json").write_text(json.dumps(ids))
    print(f"wrote {len(ids):,} canonical, pruned and normalized inputs to {out}")


def load(inputs_dir: Path, kind: str) -> tuple[list[str], list[str]]:
    ids, texts = [], []
    with gzip.open(Path(inputs_dir) / f"{kind}.jsonl.gz", "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            ids.append(row["program_id"])
            texts.append(row["text"])
    return ids, texts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--memberships", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 2)))
    args = parser.parse_args(argv)
    build(args.source_root, args.memberships, args.out, args.workers)


if __name__ == "__main__":
    main()
