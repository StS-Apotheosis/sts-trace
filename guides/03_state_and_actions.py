"""One decision in full: the state the player sees, the state the engine hides, and the actions with the network's
probabilities. Samples a combat decision and a decision out of combat (a map, a card reward or a shop) from the data
and prints each as one line of JSON::

    {"game": ..., "t": ..., "state": {"public": {...}, "nonpublic": {...}}, "actions": [{"index", "label", "p"}, ...]}

    uv run guides/03_state_and_actions.py [--seed 0] [--pretty]
    uv run guides/03_state_and_actions.py --data PATH

``public`` is decoded from the network's own observation of the decision (`sts_trace.describe.public_state`: the run,
the deck or the fight's piles and hand, the monsters and their intents, the relics, the potions, the screen); it holds
no hidden information. ``nonpublic`` is what the engine knows besides (`sts_trace.describe.nonpublic`, whose module docs
list every field and why it counts as hidden): the seed, the state of every random stream, the draw pile's order, the
act's upcoming fights, the relic pools' order, unrevealed rewards and pre-rolled event and chest outcomes. It comes from
the engine's full canonical state at that decision (`sts_trace.describe.canonical_state`: the game replayed to that
point). ``actions`` are the legal actions: the index in the 256-action layout, a readable label and ``p``, the
probability the recorded policy gave it (the set's ``policy.parquet``)."""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import polars as pl

from sts_trace import Trace, datasets
from sts_trace import describe as D
from sts_trace.replay import replay

MACRO_KINDS = ("MAP", "CARD_REWARD", "SHOP")


def show(tr: Trace, game: int, t: int) -> dict:
    """Decision ``t`` of ``game``: its state, public and not, and its actions (module docs)."""
    rec = tr.games.filter(pl.col("game") == game).row(0, named=True)
    want = np.zeros(rec["n"], dtype=bool)
    want[t] = True
    rep = replay(tr, games=[game], rows=want, tables=D.TABLES)
    policy = tr.game(game)["policy"].filter(pl.col("t") == t).row(0, named=True)
    state = D.canonical_state(tr.manifest["env_config"], rec["seed"], rec["actions"], t)
    return {"game": game, "t": t,
            "state": {"public": D.public_state(rep.tables, 0), "nonpublic": D.nonpublic(state, rec["seed"])},
            "actions": D.legal_actions(rep.tables, 0, policy)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    datasets.add_arguments(ap)
    ap.add_argument("--seed", type=int, default=0, help="the sampling's seed (default 0)")
    ap.add_argument("--pretty", action="store_true", help="indented JSON instead of one line each")
    a = ap.parse_args(argv)
    tr = Trace(datasets.from_args(a)[0])  # (the first set)
    kinds = tr.manifest["enums"]["decision_kind"]
    rng = np.random.default_rng(a.seed)
    game = int(rng.choice(tr.games.filter(pl.col("complete"))["game"].to_numpy()))
    dec = tr.game(game, policy=False)["decisions"]
    combat = dec.filter(pl.col("kind") == kinds.index("COMBAT_TURN"))
    macro = dec.filter(pl.col("kind").is_in([kinds.index(k) for k in MACRO_KINDS]) & (pl.col("legal") > 1))
    for rows in (combat, macro):
        if rows.height:
            t = int(rows["t"][int(rng.integers(rows.height))])
            print(json.dumps(show(tr, game, t), indent=1 if a.pretty else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())
