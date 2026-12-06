"""Observations from a trace set by replay (`sts_trace.schema`'s module docs; the design's §3-§4): a game is its env
config, seed and recorded actions, so `sts_env.replay_games` plays the games again in Rust, in parallel, and writes each
wanted decision's observation tables into rows the caller owns. The replay is checked against the trace's own
denormalized scalars at every wanted decision, so a replay on another engine commit either reproduces the games or says
where it diverged first::

    rep = replay(Trace(path), tables=("cards", "relics"))      # every complete game, every decision
    rep.tables["cards"][i]                                       # the row of decision (rep.game[i], rep.t[i])
    rep = replay(tr, rows="macro")                              # the macro rows alone (want = decisions.macro)

**Which games replay.** Natural games whose rows run from ``t`` 0 without a gap (a game's record of its first decisions
on), natural **row-subset games** (`schema.row_subset`: the record's ``actions`` is the producer's full log, ``decisions``
long, and its rows any subset of ``t = 0 .. decisions - 1``; the fast greedy generator's games: the whole log is played and the
rows present returned), and **worlds** (derived games: `schema`'s "Game ids"): a world replays as its base's first ``base_t`` actions (the
base's played seed and log from the set's ``bases.parquet``, `Trace.bases`, or from ``bases=`` (a `Trace` of the base
games, or a frame with ``game``, ``seed``, ``actions``) for a set written without one), then its ``edits`` (the machine-
readable ops of `schema.EDIT_OPS` in the record's JSON list, in order; other ops are informational), then
``determinize(det_seed)`` unless the record's ``det_seed`` is null or an op says ``true_world``, then the world's own
``actions`` (``actions[i]`` at ``t = base_t + i``); its rows may be a subset of them (`sts_env.replay_games`' prefix,
edits and det seeds). Skipped, when the selection is implicit (``complete=None`` or ``False``, or a complete world that
lacks what its replay needs) and listed in ``Replay.skipped`` with the reason: a game without a seed (a stopped run's
record-less game), a game whose rows are partial or start later (a record that says its rows are a subset without the
full log among them: `schema.subset_without_log`), a world without its base (or a base whose log ends
before ``base_t``), a world whose ``edits`` are not machine-readable (a set from before 2026-10-21: human-readable
descriptions), a world whose rows fall outside its actions; a game asked for by key that cannot replay raises.

**The verification** (``verify``): a game's status must be OK (every action legal, the episode ending at the last one),
UNFINISHED for a game that is not complete or whose actions end before its decisions did (a partial record; a world
whose log is its rows' actions alone), or ENGINE_ERROR at the last action for a game whose record says the engine cut
it; then the replay's ``scalars`` must equal the trace's denormalized columns (`CHECK`) at every wanted decision, the
columns the trace has (an older producer's set has no ``deck_size``: null columns are not compared) and the engine knows
(``kind`` and ``room`` compared by name, so another engine's codes still compare). The first differing ``(game, t)`` is
reported with every column that differs there."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
import polars as pl

import sts_env

from . import schema as S
from .reader import Trace
from .writer import merge_bases

# The decisions' columns a replay's `scalars` must reproduce (the verification), by trace column; `kind` and `room` are
# enum codes (compared by name), the keys booleans.
CHECK = ("kind", "turn", "act", "floor", "room", "hp", "max_hp", "gold", "deck_size", "potion_slots", "energy", "ruby", "emerald", "sapphire")
ENUM_OF = {"kind": "decision_kind", "room": "room_symbol"}
ALWAYS = ("scalars", "mask")
STATUS_NAMES = ("OK", "ILLEGAL", "ENGINE_ERROR", "ENDED_EARLY", "NO_START", "UNFINISHED", "PREFIX_FAILED", "EDIT_FAILED")


@dataclass
class Replay:
    """A replay's result: ``tables`` (name -> ``[R, ...]``, the env's dtypes), the rows' ``game`` and ``t`` (in the
    trace's order: by game, then t), ``games`` (the games replayed, in order), ``status``/``status_t`` per game
    (`sts_env.replay` codes; `STATUS_NAMES`), ``skipped`` (``(game, reason)`` for the games of an implicit selection
    that cannot replay: module docs; a world's lineage is in the trace's record), ``mismatches`` (``(game, t, column, trace value, replay value)`` at the first
    differing decision; `replay` raises on them unless ``verify`` is False, which also skips the comparison) and
    ``schema_hash`` (the engine's now; the trace's in the manifest)."""

    tables: dict[str, np.ndarray]
    game: np.ndarray
    t: np.ndarray
    games: np.ndarray
    status: np.ndarray
    status_t: np.ndarray
    skipped: list = field(default_factory=list)
    mismatches: list = field(default_factory=list)
    schema_hash: str = ""


def with_scenarios(config: dict, scenarios: str | None) -> dict:
    """``config`` with its ``sts.scenarios`` path replaced (a set made on another machine)."""
    if scenarios is None:
        return config
    cfg = dict(config)
    cfg["sts"] = {**(cfg.get("sts") or {}), "scenarios": scenarios}
    return cfg


def _bases_of(tr: Trace, bases) -> pl.DataFrame:
    """The bases a replay draws on (`schema.BASES`): the sets' own and ``bases`` (a `Trace` of the base games, whose
    natural records give their key, played seed and log, or such a frame), merged (`writer.merge_bases`: a base known
    twice must agree; a `Trace` of two productions that played one seed differently is refused). A natural record whose
    ``actions`` is its kept rows' alone (`schema.subset_without_log`) is no base: its log is not the game from ``t`` 0."""
    frames = [tr.bases.select("game", "seed", "actions")]
    if bases is not None:
        if isinstance(bases, Trace):
            g = bases.games.filter(pl.col("base_game").is_null() & pl.col("seed").is_not_null() & pl.col("actions").is_not_null()
                                   & ~S.subset_without_log())
            frames.append(g.select("game", "seed", "actions"))
            frames.append(bases.bases.select("game", "seed", "actions"))
        else:
            frames.append(pl.DataFrame(bases).select("game", "seed", "actions"))
    return merge_bases(frames)  # (a base known twice must agree: the longest log wins over its prefixes)


def _ops_of(edits: str | None) -> tuple[str | None, bool, str | None]:
    """A world's ``edits`` JSON as ``(the replay's ops as JSON or None, true_world, problem)``: the ops of
    `schema.EDIT_OPS` in order; ``true_world`` when an op says so; a problem for a list that is not machine-readable."""
    if edits is None:
        return None, False, None
    try:
        ops = json.loads(edits)
    except json.JSONDecodeError:
        return None, False, "edits are not JSON"
    if not isinstance(ops, list):
        return None, False, "edits are not a list of ops"
    if any(not isinstance(op, dict) or "op" not in op for op in ops):
        return None, False, "edits are not machine-readable ops (a set from before 2026-10-21)"
    true_world = any(bool(op.get("true_world")) for op in ops)
    todo = [op for op in ops if op["op"] in S.EDIT_OPS]
    return (json.dumps(todo) if todo else None), true_world, None


def _select(tr: Trace, games, complete, worlds: bool = True, bases=None) -> tuple[pl.DataFrame, list]:
    """The games to replay, sorted by key, with the replay's inputs per game (``_seed`` the seed to play, ``_prefix``
    the base's actions to ``base_t``, ``_edits`` the ops JSON, ``_det`` the determinization or null), and the
    ``(game, reason)`` skipped (module docs "Which games replay"). ``worlds`` False skips every derived game."""
    g = tr.games
    explicit = games is not None
    if complete is not None:
        g = g.filter(pl.col("complete") == complete)
    if explicit:
        keys = np.unique(np.asarray(list(games), dtype=np.uint64))
        g = g.filter(pl.col("game").is_in(pl.Series(keys).implode()))
        missing = sorted(set(keys.tolist()) - set(g["game"].to_list()))
        if missing:
            raise KeyError(f"{len(missing)} games asked for are not in the selection (unknown, or not complete under "
                           f"complete={complete}): the first {missing[:5]}")
    derived = pl.col("base_game").is_not_null()
    b = _bases_of(tr, bases).rename({"game": "base_game", "seed": "_bseed", "actions": "_bactions"})
    g = g.join(b, on="base_game", how="left", maintain_order="left")
    ops = [(_ops_of(e) if d else (None, False, None)) for e, d in zip(g["edits"].to_list(), g["base_game"].is_not_null().to_list())]
    g = g.with_columns(
        pl.Series("_edits", [o[0] for o in ops], dtype=pl.String),
        pl.Series("_true_world", [o[1] for o in ops], dtype=pl.Boolean),
        pl.Series("_edits_why", [o[2] for o in ops], dtype=pl.String),
    )
    reasons = (
        pl.when(derived & pl.lit(not worlds)).then(pl.lit("a derived game (a world): not replayed here"))
        .when(pl.col("seed").is_null()).then(pl.lit("no seed (a game without a record)"))
        .when(pl.col("actions").is_null() | (pl.col("actions").list.len() == 0)).then(pl.lit("no actions"))
        .when(derived & pl.col("base_t").is_null()).then(pl.lit("a derived game without base_t"))
        .when(derived & pl.col("_bseed").is_null()).then(pl.lit("no base (bases.parquet lacks it; pass bases=)"))
        .when(derived & (pl.col("_bactions").list.len() < pl.col("base_t"))).then(pl.lit("the base's log ends before base_t"))
        .when(derived & pl.col("_edits_why").is_not_null()).then(pl.col("_edits_why"))
        .otherwise(pl.lit(None))
    )
    g = g.with_columns(reasons.alias("_why"))
    bad = g.filter(pl.col("_why").is_not_null())
    skipped = [(int(a), b) for a, b in zip(bad["game"].to_list(), bad["_why"].to_list())]
    if explicit and skipped:
        raise ValueError(f"{len(skipped)} games asked for cannot replay: the first {skipped[:3]}")
    g = g.filter(pl.col("_why").is_null()).drop("_why", "_edits_why")
    g = g.with_columns(
        pl.when(derived).then(pl.col("_bseed")).otherwise(pl.col("seed")).alias("_seed"),
        pl.when(derived).then(pl.col("_bactions").list.head(pl.col("base_t"))).otherwise(pl.lit([], dtype=pl.List(pl.Int16))).alias("_prefix"),
        pl.when(derived & ~pl.col("_true_world")).then(pl.col("det_seed")).otherwise(pl.lit(None, dtype=pl.UInt64)).alias("_det"),
        pl.when(derived).then(pl.col("base_t")).otherwise(pl.lit(0)).cast(pl.Int64).alias("_base_t"),
    )
    return g.drop("_bseed", "_bactions", "_true_world").sort("game"), skipped


def _decisions_of(tr: Trace, g: pl.DataFrame, columns, complete) -> pl.DataFrame:
    lf = tr.decisions(columns, complete=complete, lazy=True)
    return lf.filter(pl.col("game").is_in(g["game"].implode())).sort(["game", "t"]).collect()


def _outside(g: pl.DataFrame, dec: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``g`` (`_select`'s games) whose rows in ``dec`` cannot replay: none in ``dec``, a natural game's not
    ``t = 0 .. rows - 1`` (``rows`` the record's: a partial start or a gap) or not as many as its actions, a natural
    row-subset game's (`schema.row_subset`: its log is the full one) outside ``0 .. len(actions) - 1``, a world's
    outside ``base_t .. base_t + len(actions) - 1`` (a subset is fine for the last two)."""
    lens_rows = dec.group_by("game", maintain_order=True).agg(pl.len().alias("rows"), pl.col("t").min().alias("t0"), pl.col("t").max().alias("t1"))
    g = g.join(lens_rows, on="game", how="left", maintain_order="left")
    natural = pl.col("base_game").is_null()
    subset = S.row_subset()
    n_acts = pl.col("actions").list.len()
    return g.filter(pl.col("rows").is_null()
                    | (natural & ~subset & ((pl.col("t0") != 0) | (pl.col("t1") != pl.col("rows") - 1) | (n_acts != pl.col("rows"))))
                    | (natural & subset & (pl.col("t0").is_null() | (pl.col("t0") < 0) | (pl.col("t1") >= n_acts)))
                    | (~natural & ((pl.col("t0") < pl.col("_base_t")) | (pl.col("t1") >= pl.col("_base_t") + n_acts))))


def replayable(tr: Trace, complete: bool | None = True, *, worlds: bool = True, bases=None) -> tuple[pl.DataFrame, list]:
    """The games an implicit selection replays (``complete`` as `replay`'s), sorted by key with `_select`'s inputs, and
    the ``(game, reason)`` skipped: `_select`'s skips and the games whose rows fall outside their actions (`_outside`),
    so that `replay` of these games by key raises on none of them (`sts_trace cache` chunks them)."""
    g, skipped = _select(tr, None, complete, worlds, bases)
    bad = _outside(g, _decisions_of(tr, g, ["game", "t"], complete))
    if bad.height:
        skipped = skipped + [(int(x), "rows outside the actions (a partial start, a gap, or past the log)") for x in bad["game"].to_list()]
        g = g.filter(~pl.col("game").is_in(bad["game"].implode()))
    return g, skipped


def replay(tr: Trace, *, games=None, rows="all", tables=(), complete: bool | None = True, verify: bool = True,
           num_threads: int | None = None, config: dict | None = None, scenarios: str | None = None, bases=None,
           worlds: bool = True) -> Replay:
    """Replays the trace's games (``games``: their keys; default every complete one, ``complete=None`` every one that
    can replay, module docs) and returns the wanted decisions' observation tables (``tables`` besides ``scalars`` and
    ``mask``; ``rows``: ``"all"``, a Boolean decisions column such as ``"macro"`` or ``"x0"``, or a bool array over the
    selected games' decisions in the trace's order). ``verify`` as the module docs say; ``config`` replaces the
    manifest's env config and ``scenarios`` its scenarios path (a set made on another machine); ``bases`` the base
    games of a set's worlds when the set holds no ``bases.parquet`` (module docs); ``worlds`` False skips them."""
    from sts_env.replay import ENDED_EARLY as ENDED_EARLY_
    from sts_env.replay import ENGINE_ERROR, NO_START as NO_START_, OK, UNFINISHED, replay_games

    if len(tr.manifests) != 1:
        raise ValueError("replay one set at a time")
    g, skipped = _select(tr, games, complete, worlds, bases)
    cfg = with_scenarios(config if config is not None else tr.manifest["env_config"], scenarios)
    s = sts_env.VecEnv(1, num_threads=1).schema()
    scal_names = {c.name for c in s["scalars"].columns}
    check = [c for c in CHECK if S.SCALARS[c][0] in scal_names]  # (the columns this engine's scalars have)
    cols = ["game", "t", "rows_whole"] + check
    dec = _decisions_of(tr, g, [c for c in cols if c != "rows_whole"], complete)
    # A natural game's rows must be t = 0 .. rows - 1 (a partial start or a gap cannot replay) unless its log is the
    # producer's full one (`schema.row_subset`: its rows anywhere within the log); a world's rows must fall within its
    # actions (t - base_t in 0 .. len(actions) - 1: a subset is fine).
    bad = _outside(g, dec)
    if bad.height:
        if games is not None:
            raise ValueError(f"{bad.height} games asked for have rows outside their actions (a natural game's rows must run from t 0 "
                             f"without a gap, or its actions be the full log of its decisions; a world's within base_t .. base_t + "
                             f"len(actions) - 1): the first {bad['game'].head(3).to_list()}")
        skipped += [(int(x), "rows outside the actions (a partial start, a gap, or past the log)") for x in bad["game"].to_list()]
        g = g.filter(~pl.col("game").is_in(bad["game"].implode()))
        dec = dec.filter(~pl.col("game").is_in(bad["game"].implode()))
    G = g.height
    seeds = g["_seed"].to_numpy().astype(np.uint64)
    lens = g["actions"].list.len().fill_null(0).to_numpy().astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(lens)])
    actions = g["actions"].explode().drop_nulls().to_numpy().astype(np.int32) if lens.sum() else np.zeros(0, np.int32)
    plens = g["_prefix"].list.len().fill_null(0).to_numpy().astype(np.int64)
    poffsets = np.concatenate([[0], np.cumsum(plens)])
    prefix = g["_prefix"].explode().drop_nulls().to_numpy().astype(np.int32) if plens.sum() else np.zeros(0, np.int32)
    any_world = bool((g["base_game"].is_not_null()).any()) if G else False
    edits = g["_edits"].to_list() if any_world else None
    dets = [None if d is None else int(d) for d in g["_det"].to_list()] if any_world else None
    assert len(actions) == offsets[-1]
    # Each decision row's action index (a world's rows start at base_t), and the rows wanted.
    gi = np.searchsorted(g["game"].to_numpy(), dec["game"].to_numpy())
    rel = dec["t"].to_numpy().astype(np.int64) - g["_base_t"].to_numpy()[gi]
    pos = offsets[gi] + rel
    if isinstance(rows, str):
        if rows == "all":
            sel = np.ones(dec.height, bool)
        else:
            col = _decisions_of(tr, g, ["game", "t", rows], complete)[rows]
            if col.dtype != pl.Boolean:
                raise ValueError(f"rows={rows!r}: not a Boolean column ({col.dtype})")
            sel = col.fill_null(False).to_numpy().astype(bool)
    else:
        sel = np.asarray(rows, dtype=bool)
        if len(sel) != dec.height:
            raise ValueError(f"rows: {len(sel)} entries for {dec.height} decisions")
    want = np.zeros(len(actions), dtype=np.uint8)
    want[pos[sel]] = 1
    R = int(sel.sum())
    names = list(dict.fromkeys(list(ALWAYS) + list(tables)))
    out = s.alloc_rows(R, names)
    kw = {}
    if any_world:
        kw = dict(prefix=prefix, prefix_offsets=poffsets, edits=edits, det_seeds=dets)
    res = replay_games(cfg, seeds, actions, offsets, want, out, num_threads=num_threads, **kw)
    rep = Replay(tables=out, game=dec["game"].to_numpy()[sel], t=dec["t"].to_numpy()[sel], games=g["game"].to_numpy(),
                 status=res["status"], status_t=res["t"], skipped=skipped, schema_hash=s.schema_hash)
    if not verify:
        return rep
    complete_g = g["complete"].to_numpy()
    engine_cut = g["engine_error"].fill_null(False).to_numpy()
    # A record's actions may end before its decisions did (a partial record, a world whose log is its rows' actions);
    # a branch world's log holds one more (the branch action before its `decisions`).
    full = (g["decisions"].is_null() | (g["decisions"] <= g["actions"].list.len())).to_numpy()
    ok = ((res["status"] == OK) | ((res["status"] == UNFINISHED) & (~complete_g | ~full))
          | ((res["status"] == ENGINE_ERROR) & engine_cut & (res["t"] == lens - 1)))
    # The rows the replay wrote (a failing game's up to its status t; none past an early end, a failed start, prefix or
    # edit) are compared first, so the earliest divergence is the one reported, before a later status.
    st = res["status"]
    written = np.where(np.isin(st, [ENDED_EARLY_, NO_START_]), res["t"] - 1, np.where(st > UNFINISHED, -1, res["t"])) if len(st) else res["t"]
    valid = (rel[sel] <= written[gi[sel]]) if R else np.zeros(0, bool)
    enums_tr, enums_now = tr.manifest.get("enums") or {}, s.enums
    sc = out["scalars"]
    first: dict[int, list] = {}
    for col in check:
        have_s = dec[col]
        if have_s.null_count() == have_s.len():
            continue  # (a producer without the column: some older sets lack deck_size, potion_slots and energy)
        present = have_s.is_not_null().to_numpy()[sel] & valid
        have = have_s.fill_null(0).to_numpy()[sel]
        got = sc[:, s.col("scalars", S.SCALARS[col][0])].astype(np.int64)
        if S.SCALARS[col][1] == pl.Boolean:
            have, got = have.astype(bool), got != 0
        elif col in ENUM_OF and enums_tr.get(ENUM_OF[col]) and list(enums_tr[ENUM_OF[col]]) != list(enums_now[ENUM_OF[col]]):
            names_tr, names_now = list(enums_tr[ENUM_OF[col]]), list(enums_now[ENUM_OF[col]])
            remap = np.array([names_tr.index(n) if n in names_tr else -1 for n in names_now], dtype=np.int64)
            got = remap[got]  # (the engine's codes as the trace's)
        diff = np.flatnonzero(present & (have != got))
        if len(diff):
            i = int(diff[0])
            first.setdefault(i, []).append((col, have[i].item(), got[i].item()))
    if first:
        i = min(first)
        rep.mismatches = [(int(rep.game[i]), int(rep.t[i]), col, a, b) for col, a, b in first[i]]
        what = ", ".join(f"{col} {a} in the trace, {b} replayed" for col, a, b in first[i])
        raise ValueError(f"the replay differs from the trace at game {int(rep.game[i])} t {int(rep.t[i])}: {what} "
                         f"(engine {s.schema_hash} now, the trace's {tr.manifest['engine'].get('schema_hash')})")
    if not ok.all():
        i = int(np.flatnonzero(~ok)[0])
        name = STATUS_NAMES[int(res["status"][i])] if int(res["status"][i]) < len(STATUS_NAMES) else str(int(res["status"][i]))
        raise ValueError(f"game {int(rep.games[i])}: replay status {name} at t {int(res['t'][i])} "
                         f"(the record: complete {bool(complete_g[i])}, engine_error {bool(engine_cut[i])}, {int(lens[i])} actions"
                         f"{', a world of base ' + str(int(g['base_game'][i])) + ' at base_t ' + str(int(g['_base_t'][i])) if g['base_game'][i] is not None else ''})")
    return rep


def export_lines(tr: Trace, out_path: str, *, games=None, complete: bool | None = True, config: dict | None = None,
                 scenarios: str | None = None) -> dict:
    """Writes the games' export lines (`sts_env.export_episode`: docs/contracts/export_line.md; one line per game,
    two for a game that entered the Act-2 exam) to ``out_path`` (written beside it, then renamed) for the lockstep
    tools (`sts-diff --inputs-file`); returns ``{"games", "lines", "skipped"}`` (the games `export_episode` refuses,
    an engine-cut one among them, listed with the reason, besides the selection's skips). A game's line is its seed and
    its ``actions`` as the log from ``t`` 0: a row-subset game's full log serves (`schema.row_subset`); a record whose
    ``actions`` is its kept rows' alone (`schema.subset_without_log`) is skipped by name (those actions from ``t`` 0 would
    be another game's line, where they are legal at all)."""
    g, skipped = _select(tr, games, complete, worlds=False)  # (an edited episode replays from no export line)
    no_log = g.filter(S.subset_without_log())
    if no_log.height:
        why = "its rows are a subset of its decisions and its actions are those rows' alone (no log from t 0)"
        if games is not None:  # (as `_select` refuses a game asked for by key)
            raise ValueError(f"{no_log.height} games asked for cannot export: the first {[(int(x), why) for x in no_log['game'].head(3).to_list()]}")
        skipped = skipped + [(int(x), why) for x in no_log["game"].to_list()]
        g = g.filter(~S.subset_without_log())
    cfg = with_scenarios(config if config is not None else tr.manifest["env_config"], scenarios)
    n = lines = 0
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        for key, seed, acts in zip(g["game"].to_list(), g["seed"].to_list(), g["actions"].to_list()):
            try:
                text = sts_env.export_episode(cfg, int(seed), [int(a) for a in (acts or [])])
            except ValueError as e:
                skipped.append((int(key), f"export refused: {e}"))
                continue
            f.write(text + "\n")
            n += 1
            lines += text.count("\n") + 1
    os.replace(tmp, out_path)
    return {"games": n, "lines": lines, "skipped": skipped}
