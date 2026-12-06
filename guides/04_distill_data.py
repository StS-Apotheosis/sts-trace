"""The start of a distillation: the network's inputs and outputs as arrays, and a tiny model fitted to its card picks.

1. **The arrays.** Replays ``--games`` games (default 20) of a set into the network's observation tables at every
   decision (``--rows macro``: the decisions out of combat alone), with the recorded policy, and saves them as one
   ``.npz`` under ``data/distill/``. A replayed decision is about 10 KB of tables and a game about 1,100 decisions, so
   a whole part (10,000 games) is about 120 GB: write it in chunks of games, or keep only the rows and tables you need.
2. **A tiny model.** A multinomial logistic regression, numpy only, fitted to the network's card reward picks over every
   game of the set: each option (an offered card, the skip, Singing Bowl's max HP) gets a score from its features
   crossed with the state's, the softmax over the options is fitted by gradient descent (Adam) on 80% of the games,
   and its accuracy at matching the network's pick on the other 20% is printed beside two baselines, "always the first
   card" and "always skip".

    uv run guides/04_distill_data.py [--games 20] [--rows all|macro] [--steps 200]
    uv run guides/04_distill_data.py --data PATH

**The .npz's arrays** (row ``i`` is decision ``t[i]`` of game ``game[i]``):

- ``game`` uint64, ``t`` int32: the decision; ``action`` int16: the action the network took;
- ``logp`` float32 ``[R, 256]``: the policy's log-probabilities over the 256 actions (``-inf`` where illegal; the
  network's own distribution, greedy play took its most likely action);
- one array per observation table, ``obs_<name>`` ``[R, ...]`` in the engine's dtype (``obs_scalars``, ``obs_mask``,
  ``obs_cards``, ``obs_monsters``, ...): the columns are the engine's schema (``sts_env.VecEnv(1).schema()``, whose
  ``col(table, column)`` gives a column's index; ``docs/encoding.pdf`` describes how the network reads them)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

import sts_env
from sts_env import layout as L
from sts_trace import Trace, datasets
from sts_trace.replay import replay

SKIP_ITEM = 0  # item ids: 0 the skip, 1..C the cards (the card table's ids), C + 1 Singing Bowl


def save_arrays(tr: Trace, games: int, rows: str, out: Path) -> Path:
    """Step 1 (module docs): the first ``games`` complete games of ``tr`` as one .npz."""
    s = sts_env.VecEnv(1, num_threads=1).schema()
    keys = tr.games.filter(pl.col("complete"))["game"].sort().head(games).to_list()
    dec = tr.decisions(["game", "t", "action", "macro"]).filter(pl.col("game").is_in(keys))
    pol = tr.policy().filter(pl.col("game").is_in(keys))
    want = np.ones(dec.height, bool) if rows == "all" else dec["macro"].to_numpy()
    rep = replay(tr, games=keys, rows=want, tables=s.obs_tables)
    dec, pol = dec.filter(pl.Series(want)), pol.filter(pl.Series(want))
    # (the replay's rows, the decisions' and the policy's: the same (game, t) in the same order)
    assert (rep.game == dec["game"].to_numpy()).all() and (rep.t == dec["t"].to_numpy()).all()
    assert (pol["game"].to_numpy() == dec["game"].to_numpy()).all() and (pol["t"].to_numpy() == dec["t"].to_numpy()).all()
    arrays = {"game": rep.game, "t": rep.t.astype(np.int32), "action": dec["action"].to_numpy().astype(np.int16),
              "logp": Trace.dense(pol, L.ACTION_COUNT), **{f"obs_{k}": v for k, v in rep.tables.items()}}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    mb = sum(v.nbytes for v in arrays.values()) / 1e6
    print(f"saved {len(rep.t)} decisions of {len(keys)} games ({mb:.0f} MB of arrays) to {out} "
          f"({out.stat().st_size / 1e6:.0f} MB compressed)")
    return out


def card_rewards(tr: Trace) -> dict:
    """Step 2's data: every card reward of the set where the network chose a card, the skip or the bowl (not a potion),
    as the options' item ids, the state features and the pick."""
    s = sts_env.VecEnv(1, num_threads=1).schema()
    kinds = tr.manifest["enums"]["decision_kind"]
    dec = tr.decisions(["game", "t", "kind", "action"])
    a = dec["action"].to_numpy()
    want = (dec["kind"] == kinds.index("CARD_REWARD")).to_numpy() & ~((a >= L.USE_POTION_BASE) & (a < L.SELECT_CARD_BASE))
    rep = replay(tr, rows=want, tables=("cards", "options"))
    assert (rep.t == dec["t"].to_numpy()[want]).all() and (rep.game == dec["game"].to_numpy()[want]).all()
    act, sc, cards, opts = a[want], rep.tables["scalars"], rep.tables["cards"].astype(np.int64), rep.tables["options"]
    c = lambda t, name: s.col(t, name)  # noqa: E731
    loc, cid, count = cards[..., c("cards", "loc")], cards[..., c("cards", "card_id")], cards[..., c("cards", "count")]
    n_cards = len(sts_env.vocab_names()["card"])
    bowl_item = n_cards + 1
    # The options: the offered cards in screen order (SELECT_CARD row r picks card row r), the skip, the bowl.
    offer = loc == s.code("loc", "OFFER_REWARD")
    order = np.argsort(np.where(offer, cards[..., c("cards", "pos")], 999), axis=1, kind="stable")[:, :5]
    rows = np.take_along_axis(np.where(offer, np.arange(96), -1), order, 1)  # [R, 5] card rows, -1 none
    items = np.where(rows >= 0, np.take_along_axis(cid, np.maximum(rows, 0), 1), -1)
    bowl = (opts[..., c("options", "kind")] == s.code("option_kind", "SINGING_BOWL")).any(1)
    skip_ok = rep.tables["mask"][:, L.SKIP].astype(bool)
    items = np.concatenate([items, np.where(skip_ok, SKIP_ITEM, -1)[:, None], np.where(bowl, bowl_item, -1)[:, None]], 1)
    # The pick's column in items.
    pick = np.full(len(act), -1)
    sel = (act >= L.SELECT_CARD_BASE) & (act < L.CHOOSE_OPTION_BASE)
    pick[sel] = (rows[sel] == (act[sel] - L.SELECT_CARD_BASE)[:, None]).argmax(1)
    pick[act == L.SKIP] = items.shape[1] - 2
    pick[(act >= L.CHOOSE_OPTION_BASE) & (act < L.CONFIRM)] = items.shape[1] - 1  # (the bowl: the one option there)
    # The state: act, HP, deck size, floor, and the deck's mix of card types; per option its copies in the deck.
    deck = (loc == s.code("loc", "DECK")) * np.maximum(count, 1)
    size = np.maximum(deck.sum(1), 1)
    meta_cols = {col.name: col.offset for col in s.static_tables["card_meta"].columns}
    ctype = sts_env.VecEnv(1, num_threads=1).static_tables()["card_meta"][:, meta_cols["type"]]  # (by card id)
    types = [(deck * (ctype[cid] == s.code("card_type", k))).sum(1) / size for k in ("ATTACK", "SKILL", "POWER", "CURSE")]
    at = lambda name: sc[:, s.col("scalars", name)].astype(np.float64)  # noqa: E731
    z = np.stack([np.ones(len(act)), *[(at("act") == k) * 1.0 for k in (1, 2, 3, 4)], at("hp") / np.maximum(at("max_hp"), 1),
                  size / 30, at("floor") / 55, *types], 1)
    copies = (deck[:, None, :] * (cid[:, None, :] == items[..., None])).sum(2)
    ok = pick >= 0
    return {"game": rep.game[ok], "items": items[ok], "copies": np.log1p(copies[ok]), "z": z[ok], "pick": pick[ok],
            "n_items": bowl_item + 1}


def fit(d: dict, train: np.ndarray, steps: int, lr: float = 0.05, l2: float = 1e-4):
    """The logistic regression: option k's score is ``u[item] + U[item] . z + w * copies``, a softmax over the options
    present (item -1: none), Adam on the cross-entropy of the network's pick. Returns the score function."""
    V, D = d["n_items"], d["z"].shape[1]
    params = {"u": np.zeros(V), "U": np.zeros((V, D)), "w": np.zeros(1)}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v2 = {k: np.zeros_like(v) for k, v in params.items()}
    items, z, cop, y = d["items"][train], d["z"][train], d["copies"][train], d["pick"][train]
    present = items >= 0
    it = np.maximum(items, 0)

    def scores(p, items, z, cop):
        it = np.maximum(items, 0)
        s = p["u"][it] + np.einsum("nkd,nd->nk", p["U"][it], z) + p["w"][0] * cop
        return np.where(items >= 0, s, -np.inf)

    for step in range(1, steps + 1):
        s = scores(params, items, z, cop)
        prob = np.exp(s - s.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        g = prob
        g[np.arange(len(y)), y] -= 1  # d(loss)/d(score), averaged below
        g = np.where(present, g, 0) / len(y)
        gU = np.bincount((it[..., None] * D + np.arange(D)).ravel(), (g[..., None] * z[:, None, :]).ravel(), V * D)
        grads = {"u": np.bincount(it.ravel(), g.ravel(), V) + l2 * params["u"],
                 "U": gU.reshape(V, D) + l2 * params["U"], "w": np.array([(g * cop).sum()])}
        for k in params:  # Adam
            m[k] = 0.9 * m[k] + 0.1 * grads[k]
            v2[k] = 0.999 * v2[k] + 0.001 * grads[k] ** 2
            params[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8)
    return lambda d, rows: scores(params, d["items"][rows], d["z"][rows], d["copies"][rows])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    datasets.add_arguments(ap)
    ap.add_argument("--games", type=int, default=20, help="games saved as arrays (default 20)")
    ap.add_argument("--rows", choices=("all", "macro"), default="all", help="the decisions saved (default all)")
    ap.add_argument("--out", default=None, help="the .npz (default data/distill/<set>-<games>.npz)")
    ap.add_argument("--steps", type=int, default=200, help="gradient steps of the fit (default 200)")
    a = ap.parse_args(argv)
    path = datasets.from_args(a)[0]  # (the first set)
    tr = Trace(path)
    t0 = time.time()
    out = Path(a.out or Path(a.root) / "distill" / f"{Path(path).name}-{a.games}{'-macro' if a.rows == 'macro' else ''}.npz")
    save_arrays(tr, a.games, a.rows, out)
    print(f"  ({time.time() - t0:.0f} s)\n")

    t0 = time.time()
    d = card_rewards(tr)
    games = np.unique(d["game"])
    held = np.isin(d["game"], np.random.default_rng(0).choice(games, max(1, len(games) // 5), replace=False))
    print(f"{len(d['pick'])} card rewards in {len(games)} games ({held.sum()} held out); features ready in {time.time() - t0:.0f} s")
    if held.all() or not held.any():
        print("too few games to hold some out: pass more data")
        return 0
    t0 = time.time()
    score = fit(d, ~held, a.steps)
    acc = (score(d, held).argmax(1) == d["pick"][held]).mean()
    first = (d["pick"][held] == 0).mean()
    skip = (d["items"][held][np.arange(held.sum()), d["pick"][held]] == SKIP_ITEM).mean()
    print(f"fitted in {time.time() - t0:.0f} s; held-out accuracy at the network's pick: {acc:.1%}")
    print(f"  baselines: always the first card {first:.1%}, always skip {skip:.1%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
