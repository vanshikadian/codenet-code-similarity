"""Supervised contrastive fine-tuning of a pretrained code encoder (CodeBERT, UniXcoder, ...).

Protocol (no leakage): trains only on programs of the 400 development problems; picks the
epoch by validation MAP (2,000 validation queries ranked against the full 226,989-program
corpus); reports test metrics once, for the selected epoch. Embeddings of every program are
saved for later fusion with the sparse lexical-structural scores.

Loss: multi-positive supervised contrastive loss (Khosla et al., 2020) on P problems x K
programs per batch, temperature tau; mean pooling over non-special tokens, L2-normalised.

Examples
  # frozen baseline (no training) with the original input text:
  python -m lexstruct.neural.train --inputs work/inputs --kind canonical --epochs 0 --out runs/codebert_frozen
  # fine-tuned CodeBERT on pruned inputs:
  python -m lexstruct.neural.train --inputs work/inputs --kind pruned --epochs 3 --out runs/codebert_supcon_pruned
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as nnf

from ..metrics import KS, METRIC_KEYS, make_plan
from .inputs import load as load_inputs

MODEL_REVISIONS = {"microsoft/codebert-base": "3b0952feddeffad0063f274080e3c23d75e7eb39"}


# ----------------------------------------------------------------------------- utilities
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


class Encoder(torch.nn.Module):
    def __init__(self, name: str, revision: str | None, local_only: bool, grad_checkpointing: bool = False,
                 prefix: str | None = None):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        options = {"local_files_only": local_only}
        if revision:
            options["revision"] = revision
        self.tokenizer = AutoTokenizer.from_pretrained(name, **options)
        self.model = AutoModel.from_pretrained(name, **options)
        if grad_checkpointing:
            self.model.gradient_checkpointing_enable()
        limit = getattr(self.model.config, "max_position_embeddings", 514) - 2
        self.max_supported = min(limit, 512)
        # UniXcoder expects "<s> <encoder-only> </s> code </s>" for embeddings
        self.prefix = prefix if prefix is not None else ("<encoder-only></s>" if "unixcoder" in name.lower() else "")

    def forward(self, texts: list[str], max_length: int, device) -> torch.Tensor:
        if self.prefix:
            texts = [self.prefix + t for t in texts]
        batch = self.tokenizer(texts, padding=True, truncation=True, max_length=min(max_length, self.max_supported),
                               return_tensors="pt", return_special_tokens_mask=True)
        special = batch.pop("special_tokens_mask").bool()
        batch = {k: v.to(device) for k, v in batch.items()}
        hidden = self.model(**batch).last_hidden_state
        mask = (batch["attention_mask"].bool() & ~special.to(device)).unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
        return nnf.normalize(pooled.float(), dim=-1)


def supcon_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    logits = embeddings @ embeddings.T / temperature
    n = logits.shape[0]
    eye = torch.eye(n, dtype=torch.bool, device=logits.device)
    logits = logits.masked_fill(eye, float("-inf"))
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    positive = (labels[:, None] == labels[None, :]) & ~eye
    count = positive.sum(1)
    loss = -(log_prob.masked_fill(~positive, 0.0).sum(1)) / count.clamp(min=1)
    return loss[count > 0].mean()


class ProblemBatchSampler:
    """P distinct problems x K programs; every program is used about once per epoch.
    With hard_fraction > 0, part of each batch is filled with groups of mutually similar
    problems (neighbours from the lexical-structural index) to create hard negatives."""

    def __init__(self, labels: np.ndarray, problems_per_batch: int, per_problem: int, seed: int,
                 neighbours: dict | None = None, hard_fraction: float = 0.0, group: int = 4):
        self.labels, self.P, self.K = labels, problems_per_batch, per_problem
        self.rng = np.random.default_rng(seed)
        self.by_problem = {p: np.flatnonzero(labels == p) for p in np.unique(labels)}
        self.problems = np.array(sorted(self.by_problem))
        self.neighbours = neighbours or {}
        self.hard_fraction, self.group = hard_fraction, group
        self.queues = {p: [] for p in self.problems}
        self.steps_per_epoch = max(1, len(labels) // (self.P * self.K))

    def _take(self, problem) -> list[int]:
        queue = self.queues[problem]
        if len(queue) < self.K:
            members = self.by_problem[problem].copy()
            self.rng.shuffle(members)
            queue.extend(members.tolist())
        taken, self.queues[problem] = queue[:self.K], queue[self.K:]
        return taken

    def batch(self) -> list[int]:
        chosen: list = []
        if self.neighbours and self.rng.random() < self.hard_fraction:
            while len(chosen) < self.P:
                seed_problem = self.problems[self.rng.integers(len(self.problems))]
                for p in [seed_problem] + list(self.neighbours.get(int(seed_problem), []))[: self.group - 1]:
                    if p not in chosen and len(chosen) < self.P:
                        chosen.append(p)
        else:
            chosen = list(self.rng.choice(self.problems, size=min(self.P, len(self.problems)), replace=False))
        return [i for p in chosen for i in self._take(p)]


@torch.inference_mode()
def embed(encoder: Encoder, texts: list[str], max_length: int, batch_size: int, device, fp16: bool) -> np.ndarray:
    encoder.eval()
    order = np.argsort([len(t) for t in texts])[::-1]
    out = np.zeros((len(texts), encoder.model.config.hidden_size), dtype=np.float16)
    for start in range(0, len(order), batch_size):
        index = order[start:start + batch_size]
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
            vectors = encoder([texts[i] for i in index], max_length, device)
        out[index] = vectors.float().cpu().numpy().astype(np.float16)
    return out


@torch.inference_mode()
def retrieval_metrics(emb: np.ndarray, plan, query_positions: np.ndarray, device, block: int = 64) -> dict:
    """Same definitions as lexstruct.metrics.batch_metrics, computed on the device."""
    gallery = torch.from_numpy(emb[plan.gallery_rows].astype(np.float32)).to(device)
    gallery_problems = torch.from_numpy(plan.gallery_problems.astype(np.int64)).to(device)
    positions = torch.arange(1, gallery.shape[0] + 1, device=device, dtype=torch.float64)
    sums = {key: 0.0 for key in METRIC_KEYS}
    per_query = {key: [] for key in METRIC_KEYS}
    for start in range(0, len(query_positions), block):
        index = query_positions[start:start + block]
        queries = torch.from_numpy(emb[plan.query_rows[index]].astype(np.float32)).to(device)
        scores = queries @ gallery.T
        order = torch.argsort(-scores, dim=1, stable=True)
        problems = torch.from_numpy(plan.query_problems[index].astype(np.int64)).to(device)
        relevant = gallery_problems[order] == problems[:, None]
        counts = torch.from_numpy(plan.relevant_counts[index].astype(np.float64)).to(device)
        cumulative = relevant.cumsum(1)
        values = {}
        for k in KS:
            found = cumulative[:, k - 1].double()
            values[f"precision@{k}"] = found / k
            values[f"recall@{k}"] = found / counts
        first = torch.argmax(relevant.int(), dim=1)
        values["mrr"] = torch.where(relevant.any(1), 1.0 / (first.double() + 1), torch.zeros_like(counts))
        values["map"] = (cumulative.double() / positions * relevant).sum(1) / counts
        for key in METRIC_KEYS:
            per_query[key].append(values[key].cpu().numpy())
    per_query = {k: np.concatenate(v) for k, v in per_query.items()}
    return {"summary": {k: float(v.mean()) for k, v in per_query.items()}, "per_query": per_query}


# ----------------------------------------------------------------------------- main
def run(args) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    fp16 = args.fp16 and device.type == "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    members = json.loads(Path(args.memberships).read_text())
    splits = json.loads(Path(args.splits).read_text())
    split_of = {p: s for s in ("development", "validation", "test") for p in splits[s]}

    eval_kind = args.eval_kind or args.kind
    ids, eval_texts = load_inputs(args.inputs, eval_kind)
    train_text_kinds = args.kind.split(",")
    train_texts = {k: (eval_texts if k == eval_kind else load_inputs(args.inputs, k)[1]) for k in train_text_kinds}

    gallery_ids = members["gallery_ids"]
    if args.smoke_gallery_per_problem:
        keep, seen = [], {}
        for pid in sorted(gallery_ids):
            p = pid.split("/")[0]
            if seen.get(p, 0) < args.smoke_gallery_per_problem:
                keep.append(pid)
                seen[p] = seen.get(p, 0) + 1
        gallery_ids = keep
    row_ids = sorted(members["query_ids"] + gallery_ids)
    position = {pid: i for i, pid in enumerate(ids)}
    rows = np.array([position[pid] for pid in row_ids])
    eval_texts = [eval_texts[i] for i in rows]
    plan = make_plan(row_ids, members["query_ids"], gallery_ids, seed=881)
    query_split = np.array([split_of[q.split("/")[0]] for q in plan.query_ids])
    val_q = np.flatnonzero(query_split == "validation")
    test_q = np.flatnonzero(query_split == "test")
    if args.smoke_queries:
        val_q, test_q = val_q[: args.smoke_queries], test_q[: args.smoke_queries]

    # training programs: every query/corpus program of a development problem
    train_index = np.array([i for i, pid in enumerate(ids) if split_of[pid.split("/")[0]] == "development"])
    problem_codes = {p: c for c, p in enumerate(sorted(splits["development"]))}
    train_labels = np.array([problem_codes[ids[i].split("/")[0]] for i in train_index])
    neighbours = None
    if args.hard_neighbours:
        raw = json.loads(Path(args.hard_neighbours).read_text())
        neighbours = {problem_codes[p]: [problem_codes[q] for q in qs if q in problem_codes]
                      for p, qs in raw.items() if p in problem_codes}

    revision = args.revision or MODEL_REVISIONS.get(args.model)
    checkpointing = args.grad_checkpointing
    if device.type == "cuda" and args.epochs > 0 and not checkpointing:
        total_memory = torch.cuda.get_device_properties(device).total_memory
        if total_memory < 24e9 and args.batch_problems * args.per_problem * args.max_len_train > 64 * 320:
            checkpointing = True  # 16 GB V100: trade ~30% speed for activation memory
            log(f"GPU has {total_memory / 1e9:.0f} GB: enabling gradient checkpointing")
    encoder = Encoder(args.model, revision, args.local_files_only, checkpointing).to(device)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(device=str(device), fp16=fp16, revision=revision, train_programs=int(len(train_index)),
                  gallery=len(gallery_ids), val_queries=int(len(val_q)), test_queries=int(len(test_q)),
                  torch=torch.__version__)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    log(f"device={device} fp16={fp16} train_programs={len(train_index):,} gallery={len(gallery_ids):,}")

    history = []

    def evaluate(tag: str):
        started = time.perf_counter()
        emb = embed(encoder, eval_texts, args.max_len_eval, args.eval_batch, device, fp16)
        val = retrieval_metrics(emb, plan, val_q, device)
        record = {"epoch": tag, "embed_seconds": round(time.perf_counter() - started, 1), **{
            "val_" + k: v for k, v in val["summary"].items()}}
        history.append(record)
        (out / "history.json").write_text(json.dumps(history, indent=1))
        log(f"eval {tag}: val MAP={val['summary']['map']:.4f} P@1={val['summary']['precision@1']:.4f}")
        return emb, val

    if args.skip_initial_eval and args.epochs > 0:
        best_emb, best_tag, best_map = None, None, -1.0
    else:
        best_emb, best_val = evaluate("0")
        best_tag, best_map = "0", best_val["summary"]["map"]
        np.save(out / "embeddings_best.npy", best_emb)

    if args.epochs > 0:
        sampler = ProblemBatchSampler(train_labels, args.batch_problems, args.per_problem, args.seed,
                                      neighbours, args.hard_fraction)
        steps_per_epoch = sampler.steps_per_epoch if not args.max_steps else min(sampler.steps_per_epoch, args.max_steps)
        total = steps_per_epoch * args.epochs
        optimizer = torch.optim.AdamW(encoder.parameters(), lr=args.lr, weight_decay=0.01)
        warmup = max(1, int(args.warmup * total))
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
        scaler = torch.amp.GradScaler("cuda", enabled=fp16)
        step = 0
        for epoch in range(1, args.epochs + 1):
            encoder.train()
            started, running = time.perf_counter(), []
            for _ in range(steps_per_epoch):
                batch = sampler.batch()
                kinds = [train_text_kinds[random.randrange(len(train_text_kinds))] for _ in batch]
                texts = [train_texts[k][train_index[i]] for k, i in zip(kinds, batch)]
                labels = torch.from_numpy(train_labels[batch]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=fp16):
                    emb = encoder(texts, args.max_len_train, device)
                loss = supcon_loss(emb.float(), labels, args.temperature)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
                step += 1
                running.append(float(loss))
                if step % args.log_every == 0:
                    rate = len(running) / (time.perf_counter() - started)
                    log(f"epoch {epoch} step {step}/{total} loss {np.mean(running[-args.log_every:]):.4f} "
                        f"({rate:.2f} steps/s)")
            emb, val = evaluate(str(epoch))
            if val["summary"]["map"] > best_map:
                best_tag, best_map, best_emb = str(epoch), val["summary"]["map"], emb
                np.save(out / "embeddings_best.npy", best_emb)
                if args.save_model:
                    encoder.model.save_pretrained(out / "best_model")
                    encoder.tokenizer.save_pretrained(out / "best_model")

    test = retrieval_metrics(best_emb, plan, test_q, device)
    val = retrieval_metrics(best_emb, plan, val_q, device)
    (out / "program_ids.json").write_text(json.dumps(row_ids))
    result = {"selected_epoch": best_tag, "selection": "validation MAP", "validation": val["summary"],
              "test": test["summary"], "history": history, "gallery": len(gallery_ids)}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    for name, part, positions in (("validation", val, val_q), ("test", test, test_q)):
        with open(out / f"per_query_{name}.csv", "w") as handle:
            handle.write("query_id," + ",".join(METRIC_KEYS) + "\n")
            for j, q in enumerate(positions):
                handle.write(plan.query_ids[q] + "," + ",".join(f"{part['per_query'][k][j]:.6f}" for k in METRIC_KEYS) + "\n")
    log(f"selected epoch {best_tag}: val MAP={val['summary']['map']:.4f}; test MAP={test['summary']['map']:.4f} "
        f"P@1={test['summary']['precision@1']:.4f}")
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--kind", default="canonical", help="training text kind(s), comma separated: canonical,pruned")
    p.add_argument("--eval-kind", default=None, help="text kind used for embedding/evaluation (default: first --kind)")
    p.add_argument("--memberships", type=Path, required=True)
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--model", default="microsoft/codebert-base")
    p.add_argument("--revision", default=None)
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0, help="cap steps per epoch (smoke tests)")
    p.add_argument("--batch-problems", type=int, default=32)
    p.add_argument("--per-problem", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--temperature", type=float, default=0.05)
    p.add_argument("--max-len-train", type=int, default=320)
    p.add_argument("--max-len-eval", type=int, default=512)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--hard-neighbours", type=Path, default=None)
    p.add_argument("--hard-fraction", type=float, default=0.5)
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=881)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--skip-initial-eval", action="store_true",
                   help="do not evaluate the untrained model (saves one corpus embedding pass)")
    p.add_argument("--smoke-gallery-per-problem", type=int, default=0)
    p.add_argument("--smoke-queries", type=int, default=0)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.eval_kind is None:
        args.eval_kind = args.kind.split(",")[0]
    run(args)


if __name__ == "__main__":
    main()
