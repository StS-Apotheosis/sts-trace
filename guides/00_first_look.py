"""A first look at a trace set: play a few games of Slay the Spire (the Ironclad at Ascension 20, from Neow to the
Heart) with a uniformly random legal action at every decision, record them as a trace set, then read the set back
the way you would read a downloaded one.

    uv run guides/00_first_look.py [--games 3] [--out DIR] [--seed 0]

Without ``--out`` the set goes to a temporary directory that is removed at the end. A random player dies early (Act 1,
usually), so the games are short.

To look at a downloaded set instead, skip the playing: every call below the line "Reading the set" takes the set's
directory (``Trace(DIR)``, ``validate(DIR)``, ``replay(...)``, ``transcript([DIR], ...)``); the other guides read the
published collection (``sts_trace.datasets``) or a set of yours (``--data DIR``)."""

from __future__ import annotations

import argparse
import importlib.metadata
import sys
import tempfile

import numpy as np
import polars as pl

import sts_env
from sts_env import rollout

from sts_trace import Trace, TraceWriter, schema, validate
from sts_trace import narrate as N
from sts_trace import transcript as T
from sts_trace.replay import STATUS_NAMES, replay

# The env config of the recorded games: runs from Neow at Ascension 20 (every other key at the engine's default: the
# conventions in README.md). It goes into the set's manifest, and the replay plays the games again under it.
CONFIG = {"sts": {"episode": "run", "neow_fraction": 1.0, "neow_ascension": [20]}}
MASTER = 0x6669727374  # the seed set's master seed ("first")


def engine_version() -> str | None:
    try:
        return importlib.metadata.version("self-sts-engine")
    except importlib.metadata.PackageNotFoundError:  # (an engine built from source under another name)
        return None


def play_random_games(out: str, games: int = 3, seed: int = 0) -> dict:
    """Plays ``games`` games (one env each, the seeds ``sts_env.eval_seeds(MASTER, games)``) with a uniformly random
    legal action at every decision and writes them to ``out`` as a finalized trace set; returns its manifest. The policy
    recorded is that uniform policy: log(1 / the number of legal actions) at each legal action."""
    env = sts_env.VecEnv(games, num_threads=1, seed=seed, config=CONFIG)
    s = env.schema()
    seeds = np.asarray(sts_env.eval_seeds(MASTER, games), dtype=np.uint64)
    for i in range(games):
        env.set_seed_queue(i, seeds[i:i + 1])
    ring = env.alloc_ring(2)  # (two slots: the step reads one, writes the other)
    env.reset(0)
    manifest = schema.new_manifest(
        {"name": "first_look", "argv": sys.argv[1:]},
        {"commit": None, "version": engine_version(), "schema_hash": s.schema_hash, "static_digest": s.static_digest},
        CONFIG, policy={"mode": "uniform random"}, seeds={"set": "eval_seeds", "master": MASTER, "first": 0, "n": games},
        production_id=f"first_look:{seed}:{games}")
    w = TraceWriter(out, manifest, s)
    rng = np.random.default_rng(seed)
    col = {name: s.col("ep_stats", name) for name in ("outcome", "win", "heart_killed", "act", "floor", "hp", "max_hp")}
    engine_error = s.code("error_code", "ENGINE_ERROR")
    t = np.zeros(games, dtype=np.int64)  # each game's decision index
    live = np.ones(games, dtype=bool)  # (an env whose game ended plays on with other seeds: not recorded)
    for step in range(100_000):
        if not live.any():
            break
        si, so = step % 2, (step + 1) % 2
        mask = ring["mask"][si].astype(bool)
        action = rollout.random_legal_actions(ring["mask"][si], rng).astype(np.int32)
        logp = np.where(mask, np.log(1.0 / np.maximum(mask.sum(1, keepdims=True), 1)), -np.inf).astype(np.float32)
        rows = np.flatnonzero(live)
        w.add_rows(seeds[rows], t[rows], action=action[rows], scalars=ring["scalars"][si][rows], step=step, env=rows,
                   mask=mask[rows], pi=logp[rows], prior=logp[rows])
        env.step(action, so)
        done = rollout.done(ring)[so] & live
        for i in np.flatnonzero(done):
            st = ring["ep_stats"][so, i]
            w.add_game({"game": int(seeds[i]), "seed": int(seeds[i]), "n": int(t[i]) + 1,
                        "terminated": bool(ring["terminated"][so, i]), "truncated": bool(ring["truncated"][so, i]),
                        "engine_error": bool(ring["error_code"][so, i] == engine_error),
                        **{k: bool(st[c]) if k in ("win", "heart_killed") else int(st[c]) for k, c in col.items()}})
        live &= ~done
        t[live] += 1
    else:
        raise RuntimeError("the games did not end")
    return w.close()  # (flushes and finalizes: the sorted files, the row classes, completeness)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--games", type=int, default=3, help="games to play (default 3)")
    ap.add_argument("--out", default=None, help="the set's directory (new or empty; default a temporary one)")
    ap.add_argument("--seed", type=int, default=0, help="the random player's seed")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        out = a.out or f"{tmp}/set"
        print(f"Playing {a.games} random games into {out} ...")
        play_random_games(out, a.games, a.seed)

        # --- Reading the set (a downloaded set reads the same way) -------------------------------------------------
        print(f"\n== The set ({validate(out) or 'valid'}) ==")
        tr = Trace(out)
        m = tr.manifest
        print(f"format {m['format']}, engine {m['engine'].get('version')} (schema {m['engine']['schema_hash']}), "
              f"policy {m['policy'].get('mode')}, counts {m['counts']}")
        print(f"env config {m['env_config']}")
        with pl.Config(tbl_cols=-1, tbl_width_chars=160):
            print(tr.games.select("game", "seed", "n", "outcome", "act", "floor", "hp", "complete"))

        key = int(tr.games["game"][0])
        g = tr.game(key)
        print(f"\n== Game {key}: its first decisions ==")
        print(f"{g['record']['n']} decisions; the action log starts {g['record']['actions'][:12]} ...")
        kinds = dict(enumerate(m["enums"]["decision_kind"]))  # (the codes' names: the manifest's enums)
        with pl.Config(tbl_cols=-1, tbl_width_chars=160):
            print(g["decisions"].select("t", pl.col("kind").replace_strict(kinds, return_dtype=pl.String), "turn", "act",
                                        "floor", "hp", "gold", "legal", "action").head(8))
            print(g["policy"].select("t", "legal_idx", "pi").head(4))

        # The observations are not stored: the replay plays the game again from its seed and actions (checking it
        # reproduces the recorded columns at every decision) and returns the tables asked for.
        rep = replay(tr, games=[key], tables=N.TABLES)
        print(f"\nreplayed: {STATUS_NAMES[int(rep.status[0])]}, {len(rep.t)} decisions")
        actions = g["decisions"]["action"].to_numpy()
        for i in range(min(8, len(rep.t))):
            v = N.View(rep.tables, i)  # (decision i's tables, with readable names: narrate's module docs)
            print(f"  t {int(rep.t[i]):3d}  {v.kind:<13} floor {v.floor:2d}  HP {v.hp:3d}  -> {v.label(int(actions[i]))}")

        print("\n== Its transcript ==")
        text = T.transcript([out], game=key)
        print(text)
        offers = [line.strip(" |") for line in text.splitlines() if "Offered:" in line]
        print("Card rewards (the pick *starred*):" if offers else "No card reward was offered.")
        for line in offers:
            print("  " + line[line.index("Offered:"):].rstrip(" |"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
