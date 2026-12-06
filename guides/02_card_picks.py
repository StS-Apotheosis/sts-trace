"""Card reward pick rates: for each card, how often it was picked when offered (picked / offered), overall and by act;
skips and Singing Bowl's max HP counted apart.

    uv run guides/02_card_picks.py [--min-offered 30] [--top 25] [--sort rate|offered]
    uv run guides/02_card_picks.py --data PATH       # a trace set, or a folder of sets, on disk

The decisions table says where a card reward was (``kind`` CARD_REWARD) and which action was taken; the cards offered
are not stored, so the replay plays the games again and returns the cards table at those decisions only (``rows=``
a mask over the decisions). `sts_trace.narrate` reads the offer (``View.offer``) and names the pick, as a game's
transcript shows it ("Offered: ..."). A screen visited twice (a potion drunk first, or the reward reopened) counts
once, with its last choice; a card reward never opened is not counted."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

import numpy as np
import polars as pl

from sts_env import layout as L
from sts_trace import Trace, datasets
from sts_trace import narrate as N
from sts_trace.replay import replay

SKIP, BOWL = "(skip)", "(Singing Bowl)"


def offers(path: str) -> list[tuple[int, tuple, str]]:
    """One set's card rewards as ``(act, the cards offered, the choice)``: a card's name, `SKIP` or `BOWL`."""
    tr = Trace(path)
    kinds = tr.manifest["enums"]["decision_kind"]
    dec = tr.decisions(["game", "t", "kind", "act", "floor", "action"])
    want = (dec["kind"] == kinds.index("CARD_REWARD")).to_numpy()
    rep = replay(tr, rows=want, tables=N.TABLES)
    dec = dec.filter(pl.Series(want))
    assert (rep.t == dec["t"].to_numpy()).all()
    last: dict = {}  # (game, floor, offer) -> (act, the choice)
    for i, (game, floor, act, a) in enumerate(dec.select("game", "floor", "act", "action").iter_rows()):
        if L.USE_POTION_BASE <= a < L.SELECT_CARD_BASE:
            continue  # (a potion used at the screen: the screen stays)
        v = N.View(rep.tables, i)
        offer = v.offer("OFFER_REWARD")
        if L.SELECT_CARD_BASE <= a < L.CHOOSE_OPTION_BASE:
            choice = v.card(v.cards[a - L.SELECT_CARD_BASE])
        elif L.CHOOSE_OPTION_BASE <= a < L.CONFIRM and v.option_kind(a - L.CHOOSE_OPTION_BASE) == "SINGING_BOWL":
            choice = BOWL
        else:
            choice = SKIP
        last[(game, floor, offer)] = (act, choice)
    return [(act, offer, choice) for (_, _, offer), (act, choice) in last.items() if offer]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    datasets.add_arguments(ap)
    ap.add_argument("--min-offered", type=int, default=30, help="list cards offered at least this often (default 30)")
    ap.add_argument("--top", type=int, default=25, help="cards to list (default 25)")
    ap.add_argument("--sort", choices=("rate", "offered"), default="rate", help="order of the list (default the pick rate)")
    a = ap.parse_args(argv)
    rewards = [r for p in datasets.from_args(a) for r in offers(p)]
    offered, picked = defaultdict(Counter), defaultdict(Counter)  # card -> act -> count (act 0: every act)
    choices = defaultdict(Counter)  # act -> SKIP / BOWL / a card
    for act, offer, choice in rewards:
        for card in set(offer):
            offered[card][act] += 1
            offered[card][0] += 1
        if choice not in (SKIP, BOWL):
            picked[choice][act] += 1
            picked[choice][0] += 1
        choices[act][SKIP if choice == SKIP else BOWL if choice == BOWL else "card"] += 1
        choices[0][SKIP if choice == SKIP else BOWL if choice == BOWL else "card"] += 1
    acts = sorted(k for k in choices if k)
    print(f"{len(rewards)} card rewards")
    for act in [0, *acts]:
        c = choices[act]
        n = sum(c.values())
        print(f"  {'all acts' if act == 0 else f'Act {act}':<9} {n:7d} rewards: a card {c['card'] / n:6.1%}, skipped {c[SKIP] / n:6.1%}, "
              f"Singing Bowl {c[BOWL] / n:6.1%}")

    rows = [(card, offered[card][0], picked[card][0]) for card in offered if offered[card][0] >= a.min_offered]
    key = (lambda r: (r[2] / r[1], r[1])) if a.sort == "rate" else (lambda r: (r[1], r[2] / r[1]))
    rows.sort(key=key, reverse=True)
    head = f"  {'card':<22} {'offered':>8} {'picked':>7} {'rate':>7}" + "".join(f" {'Act ' + str(x):>7}" for x in acts)
    print(f"\nPick rates (picked / offered; cards offered {a.min_offered}+ times, by {a.sort}, the top {a.top}):\n{head}")
    for card, n, k in rows[:a.top]:
        per_act = "".join(f" {picked[card][x] / offered[card][x]:7.1%}" if offered[card][x] else f" {'-':>7}" for x in acts)
        print(f"  {card:<22} {n:8d} {k:7d} {k / n:7.1%}{per_act}")
    rare = np.mean([offered[c][0] < a.min_offered for c in offered]) if offered else 0.0
    print(f"\n({len(offered)} cards were offered; {rare:.0%} of them fewer than {a.min_offered} times)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
