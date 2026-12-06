"""Play your own bot on the engine: a function ``choose(public_state, actions) -> action index`` plays whole runs (the
Ironclad at Ascension 20, from Neow to the Heart) on fixed seeds, under the same rules as the published games, and the
guide reports its win rate, the floors it reached and the fights it died in.

    uv run guides/05_play_your_bot.py [--games 20] [--data PATH]

``public_state`` is the same JSON-ready dict guide 03 prints as "public" (`sts_trace.describe.public_state`: what a
player sees, nothing hidden) and ``actions`` the legal actions ``[{"index", "label"}, ...]``; the bot returns one of the
indexes. The example bot below takes the first card a reward offers, plays the first playable card and ends its turn
when none is left, and otherwise takes the first choice offered: it loses every game, usually in Act 1. Replace
`choose` with your own. For comparison, the champion network of the Apotheosis repository wins about 93.5% of its
games playing greedily (its most likely action at every decision), and the published collections are its games.

The rules (`sts_trace.datasets.ENV_CONFIG`, README.md "The env's conventions") are read from a downloaded collection's
manifest when ``--data`` names one, else taken as the collection's. The seeds are the engine's evaluation seeds
(``sts_env.eval_seeds``), so two bots meet the same runs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter

import numpy as np

import sts_env
from sts_env._native import EnvEpisode
from sts_trace import Trace, datasets
from sts_trace import describe as D

MASTER = 0x626F74  # the seed set's master seed ("bot")


def choose(public: dict, actions: list[dict]) -> int:
    """The example bot (module docs): reads the public state and returns a legal action's index."""
    def first(lo: int, hi: int) -> int | None:
        return next((x["index"] for x in actions if lo <= x["index"] < hi), None)

    if public["decision"] == "CARD_REWARD":  # the first card offered
        pick = first(111, 207)
        if pick is not None:
            return pick
    if public["decision"] == "COMBAT_TURN":  # the first playable card (1-70: PLAY), else end the turn (0)
        play = first(1, 71)
        return play if play is not None else 0
    other = first(111, 256)  # the first choice offered (a card, an option, confirm, skip; never a potion: 71-110)
    return other if other is not None else actions[0]["index"]


def play(config: dict, seed: int, bot=choose) -> dict:
    """One run with ``bot``: its result, the floor reached and the fight it ended in."""
    ep = EnvEpisode(config, seed)
    fight, last = None, None
    while not ep.done:
        obs = ep.observation()
        public = D.public_state(obs, 0)
        if "combat" in public and (last is None or "combat" not in last):
            fight = D.encounter(obs, 0)  # (a fight's first decision: its encounter)
        a = bot(public, D.legal_actions(obs, 0))
        last = public
        ep.step(int(a))
    heart = ep.terminal == "VICTORY" and last["run"]["act"] == 4
    return {"seed": seed, "won": heart, "end": ep.terminal or "TRUNCATED", "act": last["run"]["act"],
            "floor": last["run"]["floor"], "died_in": fight if ep.terminal == "DEATH" and "combat" in last else None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--games", type=int, default=20, help="runs to play (default 20)")
    ap.add_argument("--data", default=None, help="a downloaded set or collection: its manifest's rules (default the "
                                                 "collection's, sts_trace.datasets.ENV_CONFIG)")
    a = ap.parse_args(argv)
    config = Trace(datasets.sets(a.data)[0]).manifest["env_config"] if a.data else datasets.ENV_CONFIG
    seeds = [int(x) for x in sts_env.eval_seeds(MASTER, a.games)]
    results = [play(config, s) for s in seeds]
    won = sum(r["won"] for r in results)
    floors = np.array([r["floor"] for r in results])
    print(f"{len(results)} runs: won {won} ({won / len(results):.1%}; the champion network: about 93.5% greedy)")
    print(f"floors reached: mean {floors.mean():.1f}, median {np.median(floors):.0f}, best {floors.max()}")
    print("ends:", ", ".join(f"{k} {n}" for k, n in Counter(r["end"] for r in results).most_common()))
    print("deaths by encounter:")
    for name, n in Counter(r["died_in"] for r in results if r["died_in"]).most_common():
        print(f"  {name:<24} {n:4d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
