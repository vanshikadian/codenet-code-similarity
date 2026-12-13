"""Nearest development problems (for hard-negative batches), from lexical-structural centroids.

Only development (training) problems and their programs are used, so no validation or test
label leaks into training.

  python -m lexstruct.neural.neighbours --tfidf work/tfidf --view masked_nm \
      --splits S.json --out work/dev_problem_neighbours.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from ..tfidf import load_csr


def build(tfidf: Path, view: str, splits: Path, out: Path, k: int = 10) -> dict:
    row_ids = json.loads((Path(tfidf) / "program_ids.json").read_text())
    development = sorted(json.loads(Path(splits).read_text())["development"])
    code = {p: i for i, p in enumerate(development)}
    rows = [i for i, pid in enumerate(row_ids) if pid.split("/")[0] in code]
    labels = np.array([code[row_ids[i].split("/")[0]] for i in rows])
    matrix = load_csr(Path(tfidf) / f"{view}.npz")[rows]
    assign = sparse.csr_matrix((np.ones(len(rows), np.float32), (labels, np.arange(len(rows)))),
                               shape=(len(development), len(rows)))
    centroids = (assign @ matrix).toarray()
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12
    similarity = centroids @ centroids.T
    np.fill_diagonal(similarity, -np.inf)
    nearest = np.argsort(-similarity, axis=1)[:, :k]
    result = {development[i]: [development[j] for j in nearest[i]] for i in range(len(development))}
    Path(out).write_text(json.dumps(result, indent=0))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tfidf", type=Path, required=True)
    p.add_argument("--view", default="masked_nm")
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--k", type=int, default=10)
    args = p.parse_args(argv)
    build(args.tfidf, args.view, args.splits, args.out, args.k)


if __name__ == "__main__":
    main()
