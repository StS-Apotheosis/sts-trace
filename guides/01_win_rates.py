"""Win rates and where the games are lost: the win rate (a win is the Heart killed), the runs that beat Act 3's boss,
the losses by act, by boss and by encounter, and each encounter's loss rate (deaths / times it was fought).

    uv run guides/01_win_rates.py                    # the first part of the default collection (downloaded once)
    uv run guides/01_win_rates.py --all              # every part (500 parts, about 117 GB)
    uv run guides/01_win_rates.py --data PATH        # a trace set, or a folder of sets, on disk

The outcome of each game is in the games table (``heart_killed``, ``outcome``, the last ``act`` and ``floor``). Which
fights a game met is not stored: the replay (`sts_trace.replay`) plays every game again and returns the monsters at
each fight's first decision (the decisions flagged ``x0``), and `sts_trace.describe.encounter` names the fight by the
engine's encounter list. A game lost in a fight died in its last one."""

from __future__ import annotations

import argparse
import sys
from collections import Counter

import polars as pl

from sts_trace import Trace, datasets
from sts_trace import describe as D
from sts_trace import narrate as N
from sts_trace.replay import replay


def fights(path: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """One set's games (complete ones) and its fights: ``game``, ``t``, ``act``, ``room``, ``encounter``."""
    tr = Trace(path)
    games = tr.games.filter(pl.col("complete"))
    outcome = (tr.manifest.get("enums") or {}).get("outcome") or N.ctx().enums["outcome"]
    last = tr.decisions(["game", "t", "in_combat"], lazy=True).group_by("game").agg(pl.col("in_combat").last()).collect()
    games = games.join(last, on="game", how="left").with_columns(
        pl.col("outcome").map_elements(lambda c: outcome[c], return_dtype=pl.String).alias("outcome_name"))
    rep = replay(tr, rows="x0", tables=("monsters",))  # (every game played again; the rows of each fight's start kept)
    col = N.ctx().col["scalars"]
    rows = [{"game": int(g), "t": int(t), "act": int(rep.tables["scalars"][i][col["act"]]),
             "room": N.enum("room_symbol", rep.tables["scalars"][i][col["room_kind"]]), "encounter": D.encounter(rep.tables, i)}
            for i, (g, t) in enumerate(zip(rep.game, rep.t))]
    return games.select("game", "heart_killed", "win", "act", "floor", "outcome_name", "in_combat"), pl.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    datasets.add_arguments(ap)
    ap.add_argument("--top", type=int, default=20, help="encounters to list (default 20)")
    a = ap.parse_args(argv)
    parts = [fights(p) for p in datasets.from_args(a)]
    games = pl.concat([g for g, _ in parts])
    fs = pl.concat([f for _, f in parts])
    n = games.height
    won = games.filter(pl.col("heart_killed"))
    lost = games.filter(~pl.col("heart_killed"))
    past_act3 = games.filter((pl.col("act") >= 4) | pl.col("win")).height
    keyless = games.filter(pl.col("win") & ~pl.col("heart_killed")).height
    print(f"{n} games: won {won.height} ({won.height / n:.2%}: the Heart killed)")
    print(f"beat Act 3's boss: {past_act3} ({past_act3 / n:.2%}); of them {keyless} without the three keys (a loss here)")

    print(f"\nLosses ({lost.height}) by how they ended:")
    for name, k in Counter(lost["outcome_name"].to_list()).most_common():
        print(f"  {name:<14} {k:6d}  ({k / n:.2%} of the games)")
    print("Losses by act:")
    for act, k in sorted(Counter(lost["act"].to_list()).items()):
        print(f"  Act {act}  {k:6d}  ({k / n:.2%} of the games)")

    # Each game's last fight; a game lost in a fight died there.
    last_fight = fs.group_by("game").agg(pl.all().sort_by("t").last())
    deaths = lost.filter(pl.col("in_combat") & (pl.col("outcome_name") == "DEATH")).select("game").join(last_fight, on="game")
    print("\nDeaths by boss:")
    for name, k in Counter(deaths.filter(pl.col("room") == "BOSS")["encounter"].to_list()).most_common():
        print(f"  {name:<24} {k:6d}")

    met = fs.group_by("encounter", "room").agg(pl.len().alias("met"), pl.col("act").min().alias("act"))
    died = deaths.group_by("encounter", "room").agg(pl.len().alias("deaths"))
    table = met.join(died, on=["encounter", "room"], how="left").fill_null(0).with_columns(
        (pl.col("deaths") / pl.col("met")).alias("loss_rate")).sort(["deaths", "met"], descending=True)
    print(f"\nEncounters by deaths (the top {a.top}; loss rate = deaths / times fought):")
    print(f"  {'encounter':<28} {'room':<8} {'act':>3} {'fought':>8} {'deaths':>7} {'loss rate':>10}")
    for r in table.head(a.top).iter_rows(named=True):
        print(f"  {r['encounter']:<28} {r['room']:<8} {r['act']:>3} {r['met']:>8} {r['deaths']:>7} {r['loss_rate']:>10.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
