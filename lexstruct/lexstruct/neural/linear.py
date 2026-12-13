"""Supervised semantic indexing over lexical-structural features (CPU, minutes).

A learned linear encoder  z(x) = normalize(x E)  maps the (sparse) TF-IDF vector x of a
program's lexical-structural views to a d-dimensional embedding. E is an embedding table over
hashed feature ids, trained with the same supervised contrastive loss as the transformer
track on development problems only, and selected by validation MAP. Features never seen in
training keep their random initialisation, i.e. they act as a random projection, so exact
matches on new constants still contribute. It is meant (i) as CPU evidence that similarity
features can be learned from the development problems and transfer to unseen problems, and
(ii) as a cheap dense view to fuse with the sparse views.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf

from ..metrics import make_plan
from ..tfidf import load_csr
from .train import ProblemBatchSampler, retrieval_metrics, supcon_loss


class SparseEncoder(torch.nn.Module):
    def __init__(self, buckets: int, dim: int, seed: int = 881):
        super().__init__()
        torch.manual_seed(seed)
        self.bag = torch.nn.EmbeddingBag(buckets, dim, mode="sum", sparse=True)
        torch.nn.init.normal_(self.bag.weight, std=1.0 / np.sqrt(dim))

    def forward(self, indices, offsets, weights):
        return nnf.normalize(self.bag(indices, offsets, per_sample_weights=weights), dim=-1)


def _batch_tensors(matrix, rows, buckets):
    sub = matrix[rows]
    indices = torch.from_numpy((sub.indices.astype(np.int64) % buckets))
    offsets = torch.from_numpy(sub.indptr[:-1].astype(np.int64))
    weights = torch.from_numpy(sub.data.astype(np.float32))
    return indices, offsets, weights


@torch.inference_mode()
def embed_all(model, matrix, buckets, batch=8192) -> np.ndarray:
    out = np.zeros((matrix.shape[0], model.bag.embedding_dim), dtype=np.float32)
    for start in range(0, matrix.shape[0], batch):
        rows = np.arange(start, min(start + batch, matrix.shape[0]))
        out[rows] = model(*_batch_tensors(matrix, rows, buckets)).numpy()
    return out


def run(args) -> dict:
    torch.set_num_threads(args.threads)
    members = json.loads(Path(args.memberships).read_text())
    splits = json.loads(Path(args.splits).read_text())
    split_of = {p: s for s in ("development", "validation", "test") for p in splits[s]}
    row_ids = json.loads((Path(args.tfidf) / "program_ids.json").read_text())
    from scipy import sparse
    parts = [load_csr(Path(args.tfidf) / f"{v}.npz") * np.float32(np.sqrt(w)) for v, w in args.views.items()]
    matrix = sparse.hstack(parts, format="csr", dtype=np.float32)
    del parts
    # distinct hash per (view, column): offset columns then multiplicative hashing into buckets
    matrix.indices = ((matrix.indices.astype(np.int64) * 2654435761) % (2 ** 31)).astype(np.int32)
    plan = make_plan(row_ids, members["query_ids"], members["gallery_ids"], seed=881)
    query_split = np.array([split_of[q.split("/")[0]] for q in plan.query_ids])
    val_q = np.flatnonzero(query_split == "validation")
    test_q = np.flatnonzero(query_split == "test")
    train_rows = np.array([i for i, pid in enumerate(row_ids) if split_of[pid.split("/")[0]] == "development"])
    codes = {p: c for c, p in enumerate(sorted(splits["development"]))}
    labels = np.array([codes[row_ids[i].split("/")[0]] for i in train_rows])
    if args.permute_labels:  # negative control: same batches, problem labels shuffled across programs
        labels = np.random.default_rng(args.seed).permutation(labels)
    assert not {row_ids[i].split("/")[0] for i in train_rows} & (set(splits["validation"]) | set(splits["test"]))
    model = SparseEncoder(args.buckets, args.dim, args.seed)
    optimizer = torch.optim.SparseAdam(model.parameters(), lr=args.lr)
    sampler = ProblemBatchSampler(labels, args.batch_problems, args.per_problem, args.seed)
    device = torch.device("cpu")
    history, best = [], (-1.0, None, 0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        started, losses = time.perf_counter(), []
        model.train()
        for _ in range(sampler.steps_per_epoch):
            batch = sampler.batch()
            z = model(*_batch_tensors(matrix, train_rows[batch], args.buckets))
            loss = supcon_loss(z, torch.from_numpy(labels[batch]), args.temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss))
        record = {"epoch": epoch, "loss": float(np.mean(losses)), "seconds": round(time.perf_counter() - started, 1)}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            emb = embed_all(model, matrix, args.buckets)
            val = retrieval_metrics(emb, plan, val_q, device)["summary"]
            record.update({"val_" + k: v for k, v in val.items()})
            if val["map"] > best[0]:
                best = (val["map"], emb, epoch)
                np.save(out / "embeddings_best.npy", emb.astype(np.float16))
                if getattr(args, "save_weights", False):  # the search service encodes new programs with them
                    np.save(out / "weights_best.npy", model.bag.weight.detach().numpy().astype(np.float16))
        history.append(record)
        print(json.dumps(record), flush=True)
    emb = best[1]
    result = {"selected_epoch": best[2], "validation": retrieval_metrics(emb, plan, val_q, device)["summary"],
              "history": history, "config": {k: (v if not isinstance(v, Path) else str(v)) for k, v in vars(args).items()}}
    if args.report_test:
        result["test"] = retrieval_metrics(emb, plan, test_q, device)["summary"]
    (out / "result.json").write_text(json.dumps(result, indent=1))
    (out / "program_ids.json").write_text(json.dumps(row_ids))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tfidf", type=Path, required=True)
    p.add_argument("--memberships", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--views", type=json.loads, default={"api_pr": 1.0, "wl": 0.5, "lit": 0.2})
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--buckets", type=int, default=2 ** 19)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--batch-problems", type=int, default=128)
    p.add_argument("--per-problem", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=881)
    p.add_argument("--report-test", action="store_true")
    p.add_argument("--permute-labels", action="store_true", help="negative control (shuffled labels)")
    p.add_argument("--save-weights", action="store_true", help="also save the selected epoch's embedding table")
    args = p.parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
