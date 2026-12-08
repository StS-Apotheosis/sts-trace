"""Train a network of your own: distil the champion network's policy into a small PyTorch model in about 30 minutes on
one GPU, then let the model play new games and report its win rate.

At every decision of the published games the champion's whole policy is recorded (its log-probabilities over the
legal actions), and the replay regenerates exactly what it saw (the observation tables). This guide streams those
(observation, policy) pairs from the replay into a plain PyTorch model, fits the model to the policy, and at the end
lets it play fresh seeds greedily on the engine. It is one file, written to be read and changed.

**On a rented GPU** (an RTX 5090 or any CUDA card, Linux; the defaults take 30 minutes from start to the win rate):

    git clone https://github.com/StS-Apotheosis/sts-trace.git
    cd sts-trace
    uv sync --group train                         # the reader, the engine and PyTorch (CUDA 12.8 wheels on Linux)
    uv run guides/06_train_a_network.py --parts p00,p01,p02,p03,p04,p05,p06,p07,p08,p09
                                                  # the first 100,000 games (about 2.4 GB, downloaded once), 30 minutes,
                                                  # 500 games; --all takes all 5,000,000 (about 117 GB)

It runs on a laptop too (the CPU, or Apple silicon's ``mps``), slowly: ``uv run guides/06_train_a_network.py --minutes
5 --eval-games 20``. Each run writes ``model.pt`` and ``summary.json`` to ``runs/06_<time>/`` (``--out``), and
``uv run guides/06_train_a_network.py --eval-only runs/06_<time>/model.pt`` plays a saved model again.

**What it does**

1. **The data** (`ReplayStream`, a ``torch.utils.data.IterableDataset``): ``--workers`` processes each take chunks of
   ``--chunk-games`` games from the parts, replay them on the engine (`sts_trace.replay`: the observation tables and
   the legal-action mask at every decision), pair every decision with the champion's policy as a dense 256-wide target
   (`Trace.dense`: log-probabilities, -inf where illegal), shuffle the rows and yield batches. Nothing is precomputed:
   one part's tables are about 90 GB, while one worker replays some 15,000 decisions a second. Each worker
   goes through its share of the games in a new order every epoch.
2. **The model** (`Net`; ``--size``, default large: about 4.7M parameters): every observation table is read by entity (the cards, the monsters,
   the powers, the relics, the options, the map, ...). A row's id and enum columns are embedded (one embedding table
   per vocabulary, sized by the engine's schema), its numbers scaled (``sign(x) * log1p(|x|)``) and its bit fields
   split into bits; a small MLP turns each row into a vector, and a masked mean pools an entity's rows into one. The
   pooled vectors and the scalars' row go through an MLP to a state vector. The head scores all 256 actions: an action
   is a slot of the engine's fixed action layout (play hand card h at monster t, use potion s, pick card row r, choose
   option r, end the turn, ...), so its vector is the slot's own embedding plus the vectors of the rows it points at
   (`sts_env.VecEnv.action_layout`), and a small MLP scores it together with the state; illegal actions get -inf.
   Without the pointers a flat head could not tell which card "pick card row 7" is.
3. **Training**: distillation with soft targets: the cross-entropy between the champion's probabilities and the
   model's masked log-softmax (the KL divergence plus a constant), AdamW, on CUDA bf16 autocast and ``torch.compile``,
   a cosine learning rate over the time budget. Every ``--log-every`` seconds it prints the loss, the agreement with
   the champion's choice (at decisions with two or more legal actions) and the throughput: the training's rows per
   second, how much of the time it waited for data, and the replay's rows per second (in all, and each worker's while
   replaying). ``--minutes`` (default 30) is the whole run's
   wall-clock budget: the download, the start, training and the evaluation (whose time is set aside first).
4. **Evaluation**: the model plays ``--eval-games`` runs (default 500), the Ironclad at Ascension 20 from Neow to the
   Heart under the collection's rules (`sts_trace.datasets.ENV_CONFIG`, or the parts' manifest), its most likely legal
   action at every decision, on the engine's vectorized env. The seeds are new: the engine's evaluation seeds of this
   guide's own master seed (`EVAL_MASTER`; the published games use another master), and any seed that occurs in the
   parts read is replaced. It prints the Heart win rate (the headline, with a 95% Wilson interval), the share of runs
   that won Act 1 and that beat Act 3's boss, and the average floor reached.

**Expected numbers** (one rented RTX 5090 with a 48-core CPU, parts ``p00`` to ``p09``, 30 minutes, 500 evaluation games; the
champion it learns from wins about 93.5% greedily):

    --size   parameters   Heart wins (95% interval)   won Act 1   beat Act 3's boss   rows trained
    tiny          55k        0.0% (0.0-0.8%)              15.4%          0.0%             230M
    small        207k        1.8% (0.9-3.4%)              43.4%          4.6%             232M
    medium      1.36M       24.6% (21.0-28.6%)            79.4%         37.2%             232M
    large       4.66M       41.2% (37.0-45.6%)            87.6%         56.0%             196M
    xlarge     12.64M       45.6% (41.3-50.0%)            87.0%         59.6%             159M

So the default (large) wins about 42% of its runs (42.8% over 1,000 games in another run). Size matters up to a few
million parameters and then flattens; fewer CPU cores mean fewer rows in the 30 minutes. Only 30-minute runs were
measured; the loss was still falling at the end, so a longer run (``--minutes 120``) should do better.

**The knobs**: ``--minutes``, ``--eval-games``, ``--workers`` (replay processes; default the machine's cores minus
2, at most 32: past what the GPU takes they only add memory), ``--batch``, ``--lr``, ``--size`` (or its parts: ``--width``, the
rows' and the head's vectors; ``--hidden``, the state MLP; ``--embed``, the ids' embeddings), ``--chunk-games`` (games per replay call: more mixes the batches
better and costs memory, about 10 KB per decision), ``--device``, ``--compile``/``--no-compile``, ``--seed``; the data
options of every guide (``--data PATH``, ``--parts p00,p01``, ``--all``).

**Your own model**: replace `Net`. It takes a dict of the observation tables as tensors, ``[B, ...]`` in the engine's
dtypes and shapes (`TABLES`; the schema is ``sts_env.VecEnv(1).schema()``, ``docs/encoding.pdf`` describes how the
champion reads them), and returns ``[B, 256]`` logits with -inf at the illegal actions (``mask`` 0). The data, the
loss, the training loop and the evaluation stay as they are; for other targets (the champion's value, a recorded
outcome) change `replay_chunk` and `distill_loss`."""

from __future__ import annotations

import argparse
import atexit
import json
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

import sts_env
from sts_env import layout as L
from sts_env import rollout
from sts_trace import Trace, datasets
from sts_trace.replay import replay

# The observation tables the model reads, by entity: tables that describe the same rows are read together (a card's
# ids and numbers in ``cards``, its flags in ``cards_b``, its draw odds in ``cards_draw`` and, for hand rows 0-9, the
# damage it would deal to each monster in ``hand_dmg``). "global" is a single row: the scalars and two small summaries.
# (``hashes``, state hashes for deduplication, is left out.)
ENTITIES = {
    "global": ("scalars", "next_hand", "counts"),
    "cards": ("cards", "cards_b", "cards_draw", "hand_dmg"),
    "monsters": ("monsters",), "powers": ("powers",), "potions": ("potions",), "options": ("options",),
    "relics": ("relics",), "orbs": ("orbs",), "map": ("map",), "paths": ("paths",), "bags": ("bags",),
    "act_deck": ("act_deck",),
}
TABLES = sorted({t for tables in ENTITIES.values() for t in tables} | {"mask"})
# The entities whose rows the actions point at (the action layout's source tables) and the monsters, their targets.
POINTED = ("cards", "potions", "options")
EMB = 16  # every id's and enum's embedding width (the default of --embed)
# The model sizes of ``--size`` as (embed, width, hidden), from about 55k to 12.6M parameters (module docs: their numbers).
SIZES = {"tiny": (3, 12, 48), "small": (8, 32, 128), "medium": (16, 96, 512), "large": (16, 192, 1024),
         "xlarge": (16, 256, 2048)}
# An option row's ``content_id``, ``p1`` and ``p2`` are ids whose vocabulary depends on the row's kind (a relic for a
# boss relic, a potion in a shop, a card in Match and Keep, an event, ...): each is also embedded together with the
# kind, as the id ``kind * OPTION_IDS + value``.
OPTION_KIND_IDS, OPTION_IDS = ("content_id", "p1", "p2"), 512
EVAL_MASTER = 0x6775696465303621  # this guide's evaluation seeds' master seed ("guide06!")
SCHEMA = None  # (the engine's schema, read once per process: `schema`)


def schema() -> sts_env.Schema:
    global SCHEMA
    if SCHEMA is None:
        SCHEMA = sts_env.VecEnv(1, num_threads=1).schema()
    return SCHEMA


def available_cpus() -> int:
    """The CPUs this process may use: its affinity, and a container's CPU quota (``cpu.max``) when one is set."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


# --- 1. The data: replayed decisions paired with the champion's policy -------------------------------------------------

def replay_chunk(tr: Trace, keys: np.ndarray) -> dict[str, np.ndarray]:
    """Games ``keys`` of ``tr`` replayed: every decision's observation tables (`TABLES`) and ``teacher``, the champion's
    log-probabilities ``[R, 256]`` (-inf where illegal), rows in the same order (by game, then decision)."""
    rep = replay(tr, games=keys, tables=TABLES, num_threads=1)
    pol = (tr.policy(complete=None, lazy=True).filter(pl.col("game").is_in(pl.Series(keys).implode()))
           .select("game", "t", "legal_idx", "pi").sort("game", "t").collect())
    if not (np.array_equal(pol["game"].to_numpy(), rep.game) and np.array_equal(pol["t"].to_numpy(), rep.t)):
        raise RuntimeError("the policy rows do not line up with the replayed decisions")
    return {**{name: rep.tables[name] for name in TABLES}, "teacher": Trace.dense(pol, L.ACTION_COUNT)}


def row_layout() -> list[tuple[str, np.dtype, tuple, int, int]]:
    """Where each array of a row sits in a packed row's bytes: ``(name, dtype, shape, start, end)``. A batch travels
    from a worker to the GPU as one ``uint8 [B, bytes]`` array (`pack`, `unpack`): one transfer between processes, one
    pinned copy and one copy to the GPU, instead of one of each per table."""
    s, out, start = schema(), [], 0
    fields = [(t, s[t].dtype, s[t].shape) for t in TABLES] + [("teacher", np.dtype(np.float32), (L.ACTION_COUNT,))]
    for name, dtype, shape in fields:
        end = start + int(np.prod(shape)) * dtype.itemsize
        out.append((name, dtype, shape, start, end))
        start = end
    return out


def pack(part: dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    """Rows ``idx`` of ``part`` as one ``uint8 [len(idx), bytes]`` array (`row_layout`)."""
    return np.concatenate([part[name][idx].reshape(len(idx), -1).view(np.uint8) for name, *_ in row_layout()], axis=1)


def torch_dtype(dtype: np.dtype) -> torch.dtype:
    """The torch dtype of a numpy dtype (``np.int16`` -> ``torch.int16``)."""
    return torch.from_numpy(np.zeros(0, dtype)).dtype


def unpack(rows: torch.Tensor) -> dict[str, torch.Tensor]:
    """`pack`'s inverse, on any device: the tables and ``teacher`` as tensors ``[B, ...]`` in their own dtypes."""
    return {name: rows[:, a:b].contiguous().view(torch_dtype(dtype)).reshape(len(rows), *shape)
            for name, dtype, shape, a, b in row_layout()}


class ReplayStream(IterableDataset):
    """Shuffled batches of replayed decisions, made by the DataLoader's workers (module docs, step 1). Each epoch cuts
    every set's complete games into chunks of ``chunk_games`` in a new order (the same order in every worker); worker
    ``w`` of ``n`` replays chunks ``w, w + n, ...``, shuffles each chunk's rows with what was left of the one before
    and yields full batches. A batch is a dict: ``rows``, the rows packed (`pack`: the tables and ``teacher``), and
    ``stats`` (the worker's id, the rows it has replayed and the seconds it spent replaying)."""

    def __init__(self, sets: list[str], batch: int, chunk_games: int, seed: int):
        self.sets, self.batch, self.chunk_games, self.seed = list(sets), batch, chunk_games, seed

    def chunks(self, keys: list[np.ndarray], epoch: int) -> list[tuple[int, np.ndarray]]:
        rng = np.random.default_rng((self.seed, epoch))
        out = []
        for i, k in enumerate(keys):
            k = rng.permutation(k)
            out += [(i, np.sort(k[j:j + self.chunk_games])) for j in range(0, len(k), self.chunk_games)]
        return [out[j] for j in rng.permutation(len(out))]

    def __iter__(self):
        info = get_worker_info()
        wid, workers = (info.id, info.num_workers) if info is not None else (0, 1)
        rng = np.random.default_rng((self.seed, 1 + wid))
        traces = [Trace(p) for p in self.sets]
        keys = [tr.games.filter(pl.col("complete"))["game"].to_numpy() for tr in traces]
        rows, seconds, carry = 0, 0.0, None
        for epoch in range(1_000_000):
            for i, chunk in self.chunks(keys, epoch)[wid::workers]:
                t0 = time.perf_counter()
                part = replay_chunk(traces[i], chunk)
                seconds += time.perf_counter() - t0
                rows += len(part["mask"])
                if carry is not None:
                    part = {k: np.concatenate([carry[k], v]) for k, v in part.items()}
                order = rng.permutation(len(part["mask"]))
                full = len(order) // self.batch * self.batch
                for j in range(0, full, self.batch):
                    yield {"rows": pack(part, order[j:j + self.batch]),
                           "stats": np.array([wid, rows, seconds], dtype=np.float64)}
                carry = {k: v[order[full:]] for k, v in part.items()}


def worker_exits_at_once(worker_id: int) -> None:
    """Each worker ends with ``os._exit`` as soon as Python starts to exit (the DataLoader's ``worker_init_fn``). A
    worker leaves without waiting for its queue's background thread, which may still be copying its last batch into
    shared memory; on Python 3.13 and earlier the interpreter's shutdown then stops that thread inside PyTorch's C++
    code, and the worker aborts ("terminate called without an active exception"). Exiting at once skips that step.
    (A worker's exit code is then always 0; its errors still reach the main process through the DataLoader's queue.)"""
    atexit.register(os._exit, 0)


def make_loader(stream: ReplayStream, workers: int) -> DataLoader:
    """The DataLoader over ``stream``: ``workers`` processes (none: the main process replays), started fresh ("spawn":
    polars' threads do not survive a fork); no pinned memory (measured, it made the copies to the GPU no faster
    here, and it costs a thread)."""
    if workers == 0:
        return DataLoader(stream, batch_size=None)
    return DataLoader(stream, batch_size=None, num_workers=workers, prefetch_factor=4, worker_init_fn=worker_exits_at_once,
                      multiprocessing_context=multiprocessing.get_context("spawn"))


# --- 2. The model -------------------------------------------------------------------------------------------------------

def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


class EntityReader(nn.Module):
    """One entity's rows (module docs, step 2): each row's columns, from every table of the entity, become one input
    vector (the id and enum columns embedded, the numbers scaled, the bits split), a two-layer MLP makes a vector of
    each row, and the rows present (any column nonzero) are mean-pooled."""

    def __init__(self, tables: tuple[str, ...], width: int, embed: int = EMB):
        super().__init__()
        s = schema()
        self.tables = tables
        self.rows = max(s[t].shape[0] if len(s[t].shape) == 2 else 1 for t in tables)
        self.ids, self.bits, self.kind_ids = [], [], []  # (table, column offset, embedding name / bit count / kind offset)
        n_in = 0
        for t in tables:
            num = []
            for c in s[t].columns:
                if c.kind in ("id", "enum"):
                    self.ids.append((t, c.offset, embedding_name(c)))
                elif c.kind in ("int", "bool"):
                    num.append(c.offset)
                elif c.kind == "bits":
                    self.bits.append((t, c.offset, 8 * s[t].dtype.itemsize))
            self.register_buffer(f"num_{t}", torch.tensor(num, dtype=torch.long), persistent=False)
            n_in += len(num)
            if t == "options":
                self.kind_ids = [(t, s.col(t, "kind"), s.col(t, name)) for name in OPTION_KIND_IDS]
        n_in += embed * (len(self.ids) + len(self.kind_ids)) + sum(n for _, _, n in self.bits)
        self.mlp = nn.Sequential(nn.Linear(n_in, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())

    def forward(self, obs: dict[str, torch.Tensor], emb: nn.ModuleDict) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the rows' vectors ``[B, rows, width]`` and their pooled vector ``[B, width]``."""
        x, feats = {}, []
        for t in self.tables:
            v = obs[t] if obs[t].dim() == 3 else obs[t][:, None, :]  # (a one-row table: [B, C] -> [B, 1, C])
            if v.shape[1] < self.rows:  # (hand_dmg's 10 hand rows, padded to the cards' 96)
                v = torch.cat([v, v.new_zeros(v.shape[0], self.rows - v.shape[1], v.shape[2])], 1)
            x[t] = v
            feats.append(symlog(v[..., getattr(self, f"num_{t}")].float()))
        for t, off, n in self.bits:
            feats.append(((x[t][..., off, None].long() >> torch.arange(n, device=x[t].device)) & 1).float())
        for t, off, name in self.ids:
            feats.append(emb[name](x[t][..., off].long().clamp(0, emb[name].num_embeddings - 1)))
        for t, kind, off in self.kind_ids:
            key = x[t][..., kind].long() * OPTION_IDS + x[t][..., off].long().clamp(0, OPTION_IDS - 1)
            feats.append(emb["option_ids"](key.clamp(0, emb["option_ids"].num_embeddings - 1)))
        h = self.mlp(torch.cat(feats, -1))
        present = torch.stack([(v != 0).any(-1) for v in x.values()]).any(0).unsqueeze(-1).to(h.dtype)
        return h, (h * present).sum(1) / present.sum(1).clamp(min=1)


def embedding_name(c) -> str:
    return f"vocab_{c.vocab}" if c.kind == "id" else f"enum_{c.enum}"


class Net(nn.Module):
    """The model (module docs, step 2): `EntityReader` per entity, an MLP over the pooled vectors to the state, and the
    pointer head over the 256 action slots. ``forward(obs)`` returns ``[B, 256]`` logits, -inf where ``mask`` is 0."""

    def __init__(self, width: int = 192, hidden: int = 1024, embed: int = EMB):
        super().__init__()
        s = schema()
        sizes = {embedding_name(c): c.size for t in TABLES for c in s[t].columns if c.kind in ("id", "enum")}
        sizes["option_ids"] = s.enum_sizes["option_kind"] * OPTION_IDS
        self.emb = nn.ModuleDict({name: nn.Embedding(n, embed) for name, n in sorted(sizes.items())})
        self.readers = nn.ModuleDict({e: EntityReader(tables, width, embed) for e, tables in ENTITIES.items()})
        self.trunk = nn.Sequential(nn.LayerNorm(width * len(ENTITIES)), nn.Linear(width * len(ENTITIES), hidden), nn.ReLU(),
                                   nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, width))
        # The head: an action's vector is its slot's embedding plus the vectors of its source row (a card, a potion, an
        # option) and its target (a monster), each through a linear map; a small MLP scores it plus the state.
        lay = sts_env.VecEnv(1, num_threads=1).action_layout()
        offsets, start = {}, 1  # (row 0 of the gathered table is "no row")
        for e in POINTED:
            offsets[e], start = start, start + self.readers[e].rows
        src = [0 if t == 0 else offsets[L.SRC_TABLES[t]] + r for t, r in zip(lay["src_table"], lay["src_row"])]
        self.register_buffer("src", torch.tensor(src, dtype=torch.long), persistent=False)
        self.register_buffer("tgt", torch.tensor(lay["tgt_row"], dtype=torch.long) + 1, persistent=False)
        self.slot = nn.Embedding(L.ACTION_COUNT, width)
        self.point = nn.ModuleDict({e: nn.Linear(width, width) for e in (*POINTED, "monsters")})
        self.score = nn.Sequential(nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        rows, pooled = {}, []
        for e, reader in self.readers.items():
            rows[e], p = reader(obs, self.emb)
            pooled.append(p)
        state = self.trunk(torch.cat(pooled, -1))  # [B, width]
        none = state.new_zeros(state.shape[0], 1, state.shape[1])
        src = torch.cat([none, *(self.point[e](rows[e]) for e in POINTED)], 1)  # [B, 1 + 96 + 5 + 32, width]
        tgt = torch.cat([none, self.point["monsters"](rows["monsters"])], 1)  # [B, 1 + 6, width]
        actions = self.slot.weight + src[:, self.src] + tgt[:, self.tgt]  # [B, 256, width]
        logits = self.score(actions + state[:, None, :]).squeeze(-1)
        return logits.float().masked_fill(obs["mask"] == 0, float("-inf"))


# --- 3. Training ----------------------------------------------------------------------------------------------------------

def distill_loss(logits: torch.Tensor, teacher: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The soft cross-entropy ``-sum_a p(a) log q(a)`` over the legal actions (``p`` the champion's probabilities, ``q``
    the model's), averaged over the rows; and per row whether the model's choice is one of the champion's most likely
    actions (identical cards in hand tie: either one counts)."""
    legal = (mask != 0) & torch.isfinite(teacher)
    logq = torch.log_softmax(logits, -1)
    loss = -torch.where(legal, teacher.exp() * logq, 0.0).sum(-1).mean()
    picked = teacher.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)
    return loss, picked >= teacher.max(-1).values


def learning_rate(peak: float, step: int, frac: float) -> float:
    """A short warmup (200 steps), then a cosine from ``peak`` down to 5% of it as the time budget runs out (``frac``
    the share of the training time gone)."""
    return peak * min(1.0, (step + 1) / 200) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))


def train(net: Net, sets: list[str], args, device: torch.device, deadline: float, log) -> dict:
    """Trains ``net`` on the replay stream until ``deadline`` (``time.time()``); returns the run's numbers."""
    stream = ReplayStream(sets, args.batch, args.chunk_games, args.seed)
    os.environ["POLARS_MAX_THREADS"] = "1"  # (the workers' parquet reads: one thread each)
    loader = make_loader(stream, args.workers)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    # torch.compile fuses the model's many small operations (about 2.5x faster on a GPU); the evaluation uses ``net``.
    model = torch.compile(net, dynamic=False) if args.compile else net
    t_start = time.time()
    span = max(deadline - t_start, 1.0)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    worker_stats, step, rows, first = {}, 0, 0, None
    win = {"loss": 0.0, "agree": 0.0, "choice": 0, "n": 0, "rows": 0, "wait": 0.0, "t": time.time()}
    last_log, totals = time.time(), {"wait": 0.0}
    it = iter(loader)
    net.train()
    while True:
        t0 = time.time()
        if t0 >= deadline and step > 0:
            break
        batch = next(it)
        waited = time.time() - t0
        if first is None:
            first = time.time() - t_start
            log(f"first batch after {first:.1f} s (the workers' start and their first replay)")
        wid, wrows, wsec = batch["stats"].tolist()
        worker_stats[int(wid)] = (wrows, wsec)
        frac = min((time.time() - t_start) / span, 1.0)
        for g in opt.param_groups:
            g["lr"] = learning_rate(args.lr, step, frac)
        b = unpack(batch["rows"].to(device, non_blocking=True))
        with autocast:
            logits = model(b)
        loss, agree = distill_loss(logits, b["teacher"], b["mask"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        choice = (b["mask"] != 0).sum(-1) > 1
        step += 1
        if step == 1:
            log(f"first step done after {time.time() - t_start:.1f} s{' (the compile included)' if args.compile else ''}")
        rows += len(agree)
        totals["wait"] += waited
        win["wait"] += waited
        win["n"] += 1
        win["rows"] += len(agree)
        win["loss"] += loss.detach()
        win["agree"] += (agree & choice).sum()
        win["choice"] += choice.sum()
        if time.time() - last_log >= args.log_every or time.time() >= deadline:
            now = time.time()
            dt = now - win["t"]
            rep_rows = sum(r for r, _ in worker_stats.values())
            per_worker = np.mean([r / max(s, 1e-9) for r, s in worker_stats.values()])
            log(f"{now - t_start:6.0f} s  step {step:6d}  rows {rows / 1e6:7.2f}M  loss {float(win['loss']) / win['n']:.4f}  "
                f"agreement {float(win['agree']) / max(int(win['choice']), 1):.2%}  lr {opt.param_groups[0]['lr']:.1e}  |  "
                f"train {win['rows'] / dt:,.0f} rows/s, waiting for data {win['wait'] / dt:.0%}  |  "
                f"replay {rep_rows / (now - t_start):,.0f} "
                f"rows/s from {len(worker_stats)} workers ({per_worker:,.0f} each while replaying)")
            win = {"loss": 0.0, "agree": 0.0, "choice": 0, "n": 0, "rows": 0, "wait": 0.0, "t": now}
            last_log = now
    seconds = time.time() - t_start
    del it, loader  # (the workers stop here: the evaluation needs the CPUs)
    return {"steps": step, "rows": rows, "seconds": seconds, "first_batch_seconds": first,
            "train_rows_per_s": rows / seconds, "waiting_for_data": totals["wait"] / seconds,
            "replay_rows": sum(r for r, _ in worker_stats.values()), "workers_seen": len(worker_stats),
            "replay_rows_per_s_per_worker": float(np.mean([r / max(s, 1e-9) for r, s in worker_stats.values()]))
            if worker_stats else None}


# --- 4. Evaluation ----------------------------------------------------------------------------------------------------------

def eval_seeds(n: int, taken: set[int]) -> np.ndarray:
    """``n`` seeds of this guide's own seed set (`EVAL_MASTER`), skipping any in ``taken`` (the parts' games)."""
    out, start = [], 0
    while len(out) < n:
        out += [int(s) for s in sts_env.eval_seeds(EVAL_MASTER, n, start) if int(s) not in taken]
        start += n
    return np.asarray(out[:n], dtype=np.uint64)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson score interval of ``k`` successes in ``n``."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


@torch.no_grad()
def evaluate(net: Net, config: dict, seeds: np.ndarray, device: torch.device, threads: int) -> dict:
    """Plays one run per seed with ``net``'s most likely legal action at every decision, all runs side by side on
    one vectorized env; returns the results (module docs, step 4)."""
    n = len(seeds)
    env = sts_env.VecEnv(n, num_threads=threads, seed=0, config=config)
    s = env.schema()
    for i in range(n):
        env.set_seed_queue(i, seeds[i:i + 1])
    ring = env.alloc_ring(2)  # (two slots: a step reads one and writes the other)
    env.reset(0)
    col = {k: s.col("ep_stats", k) for k in ("heart_killed", "win", "act", "floor", "decisions")}
    stats, steps, t0 = [None] * n, 0, time.time()
    net.eval()
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else torch.autocast("cpu", enabled=False)
    while any(x is None for x in stats):  # (an env whose run ended plays on with seeds of its own: not counted)
        si, so = steps % 2, (steps + 1) % 2
        with autocast:
            logits = net({k: torch.from_numpy(ring[k][si]).to(device) for k in TABLES})
        env.step(logits.argmax(-1).to(torch.int32).cpu().numpy(), so)
        steps += 1
        for i in np.flatnonzero(rollout.done(ring)[so]):
            if stats[i] is None:
                st = ring["ep_stats"][so, i]
                stats[i] = {k: int(st[c]) for k, c in col.items()} | {"truncated": bool(ring["truncated"][so, i])}
    seconds = time.time() - t0
    won = sum(x["heart_killed"] for x in stats)
    lo, hi = wilson(won, n)
    return {"games": n, "heart_wins": won, "win_rate": won / n, "wilson95": [lo, hi],
            "won_act1": sum(x["act"] >= 2 or x["win"] for x in stats) / n,
            "beat_act3_boss": sum(x["act"] >= 4 or x["win"] for x in stats) / n,
            "mean_floor": float(np.mean([x["floor"] for x in stats])), "truncated": sum(x["truncated"] for x in stats),
            "seconds": seconds, "games_per_s": n / seconds, "steps": steps}


def report(ev: dict, log) -> None:
    lo, hi = ev["wilson95"]
    log(f"\n{ev['games']} runs (A20, Neow to the Heart, greedy): Heart wins {ev['heart_wins']} = {ev['win_rate']:.2%} "
        f"(95% interval {lo:.2%} to {hi:.2%}); the champion wins about 93.5%")
    log(f"  won Act 1 {ev['won_act1']:.1%}, beat Act 3's boss {ev['beat_act3_boss']:.1%}, mean floor reached "
        f"{ev['mean_floor']:.1f}, cut by the decision cap {ev['truncated']}")
    log(f"  played in {ev['seconds']:.0f} s ({ev['games_per_s']:.1f} runs/s, {ev['steps']} steps)")


# --- The command line -----------------------------------------------------------------------------------------------------

def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def eval_reserve(games: int) -> float:
    """The seconds set aside for the evaluation of ``games`` runs (and the save) before training stops."""
    return 0.0 if games <= 0 else 10.0 + 0.1 * games


def main(argv: list[str] | None = None) -> int:
    t_start = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    datasets.add_arguments(ap)
    ap.add_argument("--minutes", type=float, default=30.0, help="the whole run's wall-clock budget (default 30)")
    ap.add_argument("--eval-games", type=int, default=500, help="runs played at the end (default 500; 0: none)")
    ap.add_argument("--eval-only", default=None, metavar="CKPT", help="play a saved model.pt and stop (no training)")
    ap.add_argument("--workers", type=int, default=None, help="replay processes (default the cores minus 2, at most 32)")
    ap.add_argument("--batch", type=int, default=4096, help="rows per step (default 4096)")
    ap.add_argument("--lr", type=float, default=2e-3, help="the peak learning rate (default 2e-3)")
    ap.add_argument("--size", choices=list(SIZES), default="large",
                    help="the model's size, from tiny (about 55k parameters) to xlarge (12.6M); default large (4.7M)")
    ap.add_argument("--width", type=int, default=None, help="the rows' and the head's vectors (default: --size's)")
    ap.add_argument("--hidden", type=int, default=None, help="the state MLP's width (default: --size's)")
    ap.add_argument("--embed", type=int, default=None, help="every id's and enum's embedding width (default: --size's)")
    ap.add_argument("--chunk-games", type=int, default=16, help="games per replay call, shuffled together (default 16)")
    ap.add_argument("--log-every", type=float, default=30.0, help="seconds between progress lines (default 30)")
    ap.add_argument("--device", default="auto", help="auto (cuda, else mps, else cpu), or a torch device")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=None,
                    help="torch.compile the model for training (default: on CUDA)")
    ap.add_argument("--seed", type=int, default=0, help="the data order's and the model's seed")
    ap.add_argument("--out", default=None, help="where model.pt and summary.json go (default runs/06_<time>)")
    a = ap.parse_args(argv)
    embed, width, hidden = SIZES[a.size]  # (an explicit --embed, --width or --hidden overrides its part of the size)
    a.embed, a.width, a.hidden = a.embed or embed, a.width or width, a.hidden or hidden
    deadline = t_start + 60 * a.minutes
    cpus = available_cpus()
    workers = a.workers if a.workers is not None else max(1, min(cpus - 2, 32))
    a.workers = workers
    device = pick_device(a.device)
    a.compile = device.type == "cuda" if a.compile is None else a.compile
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    log = lambda msg: print(msg, flush=True)  # noqa: E731
    log(f"device {device}{' (' + torch.cuda.get_device_name(device) + ')' if device.type == 'cuda' else ''}, "
        f"{cpus} CPUs, torch {torch.__version__}")

    if a.eval_only:
        ckpt = torch.load(a.eval_only, map_location="cpu", weights_only=True)
        net = Net(**ckpt["shape"])
        net.load_state_dict(ckpt["model"])
        net.to(device)
        config = ckpt.get("env_config") or datasets.ENV_CONFIG
        ev = evaluate(net, config, eval_seeds(a.eval_games, set()), device, min(cpus, a.eval_games))
        report(ev, log)
        return 0

    sets = datasets.from_args(a)
    manifest = Trace(sets[0]).manifest
    config = manifest.get("env_config") or datasets.ENV_CONFIG
    taken = set(Trace(sets).games["seed"].drop_nulls().to_list())  # (the seeds the evaluation must not meet)
    log(f"{len(sets)} set(s) ({', '.join(Path(p).name for p in sets[:5])}{' ...' if len(sets) > 5 else ''}), "
        f"{len(taken):,} games")

    net = Net(a.width, a.hidden, a.embed).to(device)
    params = sum(p.numel() for p in net.parameters())
    log(f"model: {params / 1e6:.2f}M parameters{', compiled' if a.compile else ''}; {workers} replay workers, "
        f"batches of {a.batch}")
    reserve = eval_reserve(a.eval_games)
    log(f"budget {a.minutes:g} min: training until {max(deadline - reserve - t_start, 0):.0f} s, "
        f"{reserve:.0f} s set aside for {a.eval_games} evaluation runs; started after {time.time() - t_start:.1f} s")
    tr = train(net, sets, a, device, deadline - reserve, log)
    if device.type == "cuda":
        tr["gpu_max_memory_gb"] = torch.cuda.max_memory_allocated(device) / 1e9
    log(f"trained {tr['steps']} steps, {tr['rows'] / 1e6:.2f}M rows in {tr['seconds']:.0f} s "
        f"({tr['train_rows_per_s']:,.0f} rows/s, waiting for data {tr['waiting_for_data']:.0%})"
        + (f"; GPU memory at most {tr['gpu_max_memory_gb']:.1f} GB" if "gpu_max_memory_gb" in tr else ""))

    out = Path(a.out) if a.out else Path(datasets.ROOT).parent / "runs" / f"06_{int(t_start)}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "shape": {"width": a.width, "hidden": a.hidden, "embed": a.embed}, "env_config": config,
                "schema_hash": schema().schema_hash}, out / "model.pt")
    summary = {"args": {k: v for k, v in vars(a).items()}, "device": str(device), "parameters": params,
               "sets": sets, "train": tr}
    if a.eval_games > 0:
        ev = evaluate(net, config, eval_seeds(a.eval_games, taken), device, min(cpus, a.eval_games))
        report(ev, log)
        summary["eval"] = ev
    summary["seconds"] = time.time() - t_start
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    log(f"\nsaved {out / 'model.pt'} and summary.json; the whole run took {summary['seconds'] / 60:.1f} min "
        f"(budget {a.minutes:g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
