"""Build TF-IDF matrices (rows = lexicographic program IDs) for each named view.

Usage:
  python -m lexstruct.vectorize --features work/features --memberships memberships.json \
      --out work/tfidf [--views raw masked ast api api_pr wl lit ident]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .tfidf import build_view_matrix, save_csr

# name -> (extracted stream, n-gram orders or None for bag-of-features streams)
VIEW_SPECS = {
    # baselines (original definitions)
    "raw": ("raw", (1, 2, 3)),
    "masked": ("masked", (1, 2, 3)),
    "ast": ("ast", None),
    # new lexical views
    "api": ("api", (1, 2, 3)),
    "api_np": ("api_np", (1, 2, 3)),
    "api_pr": ("api_pr", (1, 2, 3)),
    "masked_np": ("masked_np", (1, 2, 3)),
    "masked_pr": ("masked_pr", (1, 2, 3)),
    "masked_nm": ("masked_nm", (1, 2, 3)),
    "api_nm": ("api_nm", (1, 2, 3)),
    "masked_nm_1234": ("masked_nm", (1, 2, 3, 4)),
    "api_pr_1234": ("api_pr", (1, 2, 3, 4)),
    "api_pr_12345": ("api_pr", (1, 2, 3, 4, 5)),
    # new structural / auxiliary views
    "wl": ("wl", None),
    "wl_pr": ("wl_pr", None),
    "wl_nm": ("wl_nm", None),
    "lit": ("lit", None),
    "ident": ("ident", None),
}
DEFAULT_VIEWS = ("raw", "masked", "ast", "api", "api_np", "api_pr", "masked_pr", "wl", "wl_pr", "lit", "ident")


def run(features: Path, memberships: Path, out: Path, views=DEFAULT_VIEWS) -> dict:
    program_ids = json.loads((Path(features) / "program_ids.json").read_text())
    members = json.loads(Path(memberships).read_text())
    gallery = set(members["gallery_ids"])
    fit_mask = np.array([pid in gallery for pid in program_ids], dtype=bool)
    out.mkdir(parents=True, exist_ok=True)
    (out / "program_ids.json").write_text(json.dumps(program_ids))
    infos = {}
    summary_path = out / "vectorization_summary.json"
    if summary_path.exists():
        infos = json.loads(summary_path.read_text())
    for name in views:
        stream, orders = VIEW_SPECS[name]
        started = time.perf_counter()
        matrix, info = build_view_matrix(features, stream, orders, fit_mask)
        save_csr(out / f"{name}.npz", matrix)
        info.update(name=name, seconds=round(time.perf_counter() - started, 1), rows=matrix.shape[0])
        infos[name] = info
        summary_path.write_text(json.dumps(infos, indent=1))
        print(f"{name}: {info}", flush=True)
        del matrix
    return infos


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--memberships", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--views", nargs="+", default=list(DEFAULT_VIEWS), choices=sorted(VIEW_SPECS))
    args = parser.parse_args(argv)
    run(args.features, args.memberships, args.out, args.views)


if __name__ == "__main__":
    main()
