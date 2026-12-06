"""The trace format ``sts-trace/1``: one format for played games (docs/research/2026-10-21-trace-format-design.md; the
decisions in notes/design.md "One trace format for played games"). This module is the schema: the files, their columns
and dtypes, the game id, the row classes and the returns, and the manifest's keys. The writer (`sts_trace.writer`), the
reader (`sts_trace.reader`) and the adapters (`sts_trace.convert`) build on it; numpy and polars only (the Mac runs it).

**A trace set** is a directory:

- ``manifest.json``: the set's identity and provenance (`MANIFEST_KEYS`): ``format``, ``trace_id`` (a uuid4 per set),
  ``production_id`` (shared by the parts of one production, ``p0/``, ``p1/``, ...), ``producer`` (name, argv, commit),
  ``engine`` (commit, ``schema_hash``, ``static_digest``), ``env_config``, ``checkpoint`` (path, sha256, step, args),
  ``policy`` (mode, search settings), ``reward`` (the rewarders' settings: what ``r``, ``rm``, ``G``, ``R`` mean),
  ``seeds`` (the seed set), ``rows`` (the row classes' definition: ``macro_kinds``), ``enums`` (names by code),
  ``counts``, ``files`` and ``finalized``.
- ``games.parquet``: one row per game (`GAMES`): its ``seed`` and ``game`` key, the outcome and completeness, the decision
  log ``actions`` (a list column: a natural game's actions from ``t`` 0; a derived game's from its ``base_t``, so
  ``actions[i]`` is the action at ``t = base_t + i``, the producer's full log when it has one (the decision branches
  tool's, whose rows are a subset) else the recorded rows' actions, which `validate` checks row by row at ``t - base_t``;
  a natural game's log is its rows' actions, checked as such, unless it is a **row-subset game** (`row_subset`,
  "Completeness" below: `sts_train.fastgen`'s games, which keep the MAP rows alone), whose log is the producer's full one
  from ``t`` 0, checked as ``actions[t]`` at each row present)
  and, for a derived game, its lineage (``base_game``, ``base_t``, ``variant``, ``world``, ``det_seed``, ``group``,
  ``spec`` (the producer's specification word, `spec_word`), ``edits``: a JSON list of ops (`EDIT_OPS`: the state
  edits the replay applies, as `sts_train.heart_perturb` writes them since 2026-10-21, plus informational ops such as
  the decision branches tool's ``branch``; a set from before holds human-readable strings there, which no replay reads).
- ``bases.parquet`` (optional, `BASES`): one row per base game of the set's derived games: ``game`` (the base's key, the
  worlds' ``base_game``), ``seed`` (the seed the base played: a ``seed_mismatch`` base's played seed, not its key) and
  ``actions`` (the base's decision log from ``t`` 0, at least to the deepest ``base_t`` of its worlds), so a set's worlds
  replay from the set alone (`sts_trace.replay`: the base to ``base_t``, the edits, the determinization, the world's
  actions); written by the producers that derive games (`TraceWriter.add_base`).
- ``decisions.parquet`` (the compact layout, ``sts-trace/1.1``, 2026-11-06; before it ``decisions-NNNNN.parquet``, whole
  games per file, about 131k rows each, which still reads: "The compact layout" below): one row per decision (`DECISIONS`),
  sorted by ``(game, t)`` once finalized: the scalars denormalized from the observation, the row classes and ``complete``
  written by the producer, the critics, the search's root value, the rewards and the realized returns.
- ``policy.parquet`` (before: ``policy-NNNNN.parquet``, chunked with the decisions): the policy per decision (`POLICY`),
  sparse: ``legal_idx`` (the legal actions, ascending) and ``pi``, ``prior``, ``q`` at them, as list columns; the same row
  order as the decisions. Absent under ``files.policy_in_obs`` (the obs units hold every decision's policy row and are its
  store: `Trace.policy` reads and sorts them); ``prior`` stored only where it differs from ``pi`` ("The compact layout").
- ``search.parquet`` (optional, `SEARCH`; before: ``search-NNNNN.parquet`` chunked with the decisions; the trainer's rollout
  traces, `sts_train.rollout_trace`, since
  2026-10-22): one row per searched root whose per-world values the producer kept, keyed by ``(game, t)`` (a decision of
  the set): ``opt_idx`` the options the search expanded (action indices, ascending; a subset of the decision's
  ``legal_idx``), ``q_k`` their line values per world, ``q_k[i][w]`` option ``opt_idx[i]`` on world ``w`` (the root's K
  worlds, shared by its options: the pairing is the point; NaN where that option's line on that world errored or was not
  played), ``worlds`` the root's world count (every inner list's length) and ``combat`` whether the root is a combat
  root (the combat lines' values, ``q_k`` in V's units) or an out-of-combat one (the macro lines', W's units). The mean
  over the worlds is the policy row's ``q`` at those actions (a combat root's less the trainer's free-kill penalty at the
  actions that pass up a free kill: the search charges it to ``q`` after the lines; the lines' values are raw). Sorted
  by ``(game, t)`` once finalized (a set of before: chunked with the decisions' files, file ``i`` holding the roots of the
  games of ``decisions-i``, a chunk without roots without a file).
- ``obs-NNNNN.parquet`` (optional, a cache): ``game``, ``t`` and one binary column per observation table (the row's bytes
  as the env's ring holds them; `OBS` and the manifest's ``files.obs.tables``); each unit's rows sorted by ``(game, t)``
  under ``files.obs.sorted`` (the compact layout; a set of before: write order, 1,024 games interleaved); with
  ``files.obs.policy`` the sparse policy columns of `POLICY` beside the tables (a training unit then needs no other file:
  `sts_trace.loader`). Observations are regenerated by the replay by default. A cache the replay wrote
  (``python -m sts_trace cache``) also records what it holds: ``files.obs.games`` (``complete`` or ``all``),
  ``games_skipped`` (the games the replay could not play), ``rows`` (``all``, ``macro`` or ``searched``: a Boolean
  decisions column); when they say fewer than every decision the units are a subset (a producer's units hold every row).
  A subset set (`sts_trace.subset`, 2026-11-08) says ``rows`` and ``games`` ``keys``: its units hold the rows of a key list
  alone, copied from a source set's units, its games whole, its lineage in the manifest's ``subset_of``.
- ``hidden.parquet`` (reserved, never written by v1): hidden information for analysis; no loader opens it.

**The compact layout** (``format`` `FORMAT`, ``sts-trace/1.1``, 2026-11-06; the user's decision: compact the dumps, notes/design.md
"The dumps' compression headroom" measured it; `sts_trace.compact` rewrites a set of before, the writers produce it): one
``decisions.parquet``, one ``search.parquet``, the obs units sorted by ``(game, t)`` within each unit (the same membership:
the trainer samples units) at zstd `OBS_LEVEL`, and **the policy once**: under ``files.policy_in_obs`` the units are the
policy's only store (no ``policy.parquet``; `Trace.policy` reads the units' policy columns and sorts them), and ``prior`` is
stored only where some row's ``prior`` differs from its ``pi`` bit for bit (a greedy dump's never does): ``files.obs.prior_shared``
(every unit) and ``files.policy_prior_shared`` (``policy.parquet``) say the column is absent and ``prior`` is ``pi``, and each
such file carries the parquet key-value metadata ``sts_trace.prior = pi`` (`PRIOR_META`; `sts_trace.loader.unit_arrays` reads
it, so a unit needs no manifest) and a sorted unit ``sts_trace.sorted = 1`` (`SORTED_META`). Readers return the same frames
and arrays for both layouts (``prior`` expanded; `validate` checks both). A set of before (``sts-trace/1``) reads
unchanged; **a checkout from before 2026-11-06 refuses a compact set by its format string** (`read_manifest`: "is not a
sts-trace/1 trace set (format 'sts-trace/1.1')") rather than misreading it (its `Trace.policy` would return None, its
`unit_arrays` fail on the missing ``prior``).

Before `sts_trace.writer.finalize` a set's rows sit in ``parts/`` in write order; the reader handles both states.

**Game ids** (`game_id`; the user's decision, 2026-10-21): the seed is a game's identity. A natural game's ``game`` is its
seed as its seed set names it (a ``seed_mismatch`` game, whose env moved on from a start that failed, keeps that key and
records the seed it played in ``seed``). A derived game (a perturbation's world, a second play of a seed) hashes its lineage:
``splitmix64(seed ^ splitmix64(SALT ^ rep ^ variant << 16 ^ world << 32 ^ spec << 48) ^ det_seed)``; its lineage columns
are stored, so the id is recomputable. ``spec`` (`spec_word`, 16 bits; the user's decision, 2026-10-21) names the
producer's specification of how its derived games are made beyond the lineage and the determinization: 0 for a producer
without one (a repeat of a seed, the critic rows), else ``1 + sha256(canonical JSON)[:16 bits] mod 65535`` of the dict the
producer declares (`sts_train.heart_perturb`: the door, the edit menu, the master seed, ``true_worlds``;
`sts_train.decision_branches`: its option-selection and deviation settings and the master seed; the manifest's
``seeds.spec`` holds the dict, ``seeds.spec_word`` the word), so two productions that differ in it never share a key
(before it, two perturbation runs of one checkpoint with the same master seed and other edit menus collided; the sets
written before 2026-10-21 have no ``spec`` column, which reads as 0: their keys stand). ``group`` is the held-out split key:
the base's ``game`` for a world, ``game`` for a natural game. A merge refuses a ``game`` seen twice within one production.

**A derived game's rows** may carry ``since_branch`` (a producer's count of its macro decisions since its branch or
perturbation point; null for natural games; not derivable where a subset of a world's rows is written: the decision
branches tool weighs later rows down by it).

**Row classes** (`row_classes`, `critic_rows`' definitions): ``in_combat`` is ``turn > 0``; ``macro`` is ``turn == 0`` and
a kind of `MACRO_KINDS`; ``x0`` is a combat row whose previous row of its game (``t - 1``, present in the data) was out of
combat, or its game's first row.

**Completeness** (a game's ``complete`` and ``rows_whole``, the writer's `finalize_set`): ``n`` is the producer's count
of the game's recorded decisions (null when it wrote no record: a game left running), ``rows`` the rows present in the
set, ``decisions`` the decisions played when it differs from ``n`` (a perturbation world recorded up to its reward
screen; a fastgen game, whose rows are its MAP rows). ``rows_whole`` is "every decision played has its row": ``n`` known, ``rows == n`` and ``decisions`` null or equal
to ``n``. ``complete`` is "the returns at these rows are whole": a record, terminated, no engine error, ``rows == n``, and
either every decision recorded or an explicit ``R`` at every row (then ``R`` is whole and ``G``, which only the rows
could give, is NaN where they are not whole). The reader's default filters take the complete games.

**A natural game whose rows are a subset** (`row_subset`; 2026-11-10, `sts_train.fastgen`: the MAP rows of a whole game):
its record's ``decisions`` is known and other than ``n`` (the rows kept), and its ``actions`` is the producer's full log
(``len(actions) == decisions``). The rows may then sit anywhere in ``0 .. decisions - 1``: `validate` checks
``actions[t] == action`` at each row present, `sts_trace.replay` plays the whole log and returns the rows present, and
the game is ``complete`` by the rule above (an explicit ``R`` at every row) with ``rows_whole`` false. Every other natural
game keeps the rules of before: its log is its rows' actions and it replays only with rows ``t = 0 .. rows - 1``. A record
that says its rows are a subset but carries no full log (`subset_without_log`: fastgen's ``--actions 0``, where
`finalize_set` fills ``actions`` with the kept rows' actions) validates as such a log and names no game from ``t`` 0: the
replay, the export lines and a ``bases=`` trace leave it out.

**Returns** (`returns`): ``G`` and ``R`` are the sums of ``r`` and ``rm`` from the row to its game's end, summed from the
last row back in float64 (`eval.play_decisions`' order), NaN at the rows of games that are not complete with their rows
whole. A producer that has them (critic_rows: float64 rewards; a perturbation tool's explicit ``R``) passes them and they
are kept as given; `finalize_set` computes the rest from the stored float32 rewards.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid

import numpy as np
import polars as pl

FORMAT = "sts-trace/1.1"   # what the writers write (the compact layout: module docs)
FORMAT_V1 = "sts-trace/1"  # the layout of before (many files, unsorted units, the policy in two places): still read
FORMATS = (FORMAT_V1, FORMAT)
# The compact layout's file names (one file each; a set of before names ``decisions-NNNNN.parquet`` ... in its manifest).
DECISIONS_FILE, POLICY_FILE, SEARCH_FILE = "decisions.parquet", "policy.parquet", "search.parquet"
# The parquet key-value metadata of the compact layout's files (module docs "The compact layout"): a policy-bearing file
# without a ``prior`` column whose ``prior`` is ``pi`` carries ``PRIOR_META: "pi"``; a unit sorted by (game, t) ``SORTED_META: "1"``.
PRIOR_META, SORTED_META = "sts_trace.prior", "sts_trace.sorted"
# The suffix of a file being written by `sts_trace.compact` or the writer's settling (renamed over its target once verified;
# a leftover is removed by the next compaction).
TMP_SUFFIX = ".compact.tmp"
# zstd levels and row groups of the compact layout (measured 2026-11-06 on g3_greedy_2m/p0 on xxxxxx, tests/compact_rowgroup.py;
# notes/design.md "Compact trace sets as built"): the units at 9 (12 gains 2% for 30% more write time) in row groups of 8,192
# rows (3.6% more bytes than one row group a unit, the unit written and read whole ~2x faster: the groups compress and decode in
# parallel; the trainer's 16-thread read the same), the decisions, policy and search files at 9 in row groups of 1,048,576 rows
# (13% smaller than 131,072-row groups; a filter by game reads one group, 16 ms against 8).
OBS_LEVEL = 9
OBS_ROW_GROUP = 1 << 13
FILE_LEVEL = 9
FILE_ROW_GROUP = 1 << 20
# The state-edit ops of a derived game's ``edits`` the replay applies (`sts_env.replay.replay_games`' op list; the
# parameters are theirs), in the order written; any other ``op`` (``branch``) is informational.
EDIT_OPS = ("set_hp", "set_max_hp", "remove_potion", "obtain_potion", "add_card", "remove_card", "upgrade_card",
            "downgrade_card", "clear_potions", "set_next_monsters", "settle")
# The derived game ids' salt ("trace/1 " as bytes, big-endian).
SALT = np.uint64(0x74726163652F3120)
# The macro rows' kinds (= `sts_train.search.MACRO_KINDS`; tests/test_trace.py checks the two agree).
MACRO_KINDS = ("NEOW", "MAP", "EVENT", "MATCH_GAME", "COMBAT_REWARD", "CARD_REWARD", "BOSS_RELIC", "SHOP", "CAMPFIRE",
               "DECK_SELECT", "CHEST")
# The row classes' definition version (the manifest's ``rows.version``).
ROWS_VERSION = 1

# The decisions' columns denormalized from the observation's ``scalars`` table: trace column -> (schema column, dtype).
# ``energy`` is int16: the game caps it at 999 (`EnergyPanel.addEnergy`), not at a turn's few points: a loop that gains
# energy and never ends its turn (2026-10-22, a xxxxxx greedy dump: Dropkick + Finesse with Sundial against the Heart's
# Invincible, 11 of 12,500 games, up to 800 energy) passed the int8 of before, whose strict cast refused the row and
# killed the dump (the values were the game's: no row was ever stored wrapped). Sets written before read beside the new
# ones (polars' relaxed concatenation takes the wider type).
SCALARS: dict[str, tuple[str, pl.DataType]] = {
    "kind": ("decision_kind", pl.Int8), "turn": ("turn", pl.Int16), "act": ("act", pl.Int8), "floor": ("floor", pl.Int16),
    "room": ("room_kind", pl.Int8), "hp": ("hp", pl.Int16), "max_hp": ("max_hp", pl.Int16), "gold": ("gold", pl.Int32),
    "deck_size": ("deck_size", pl.Int16), "potion_slots": ("potion_slots", pl.Int8), "energy": ("energy", pl.Int16),
    "ruby": ("ruby_key", pl.Boolean), "emerald": ("emerald_key", pl.Boolean), "sapphire": ("sapphire_key", pl.Boolean),
}

GAMES: dict[str, pl.DataType] = {
    "game": pl.UInt64, "seed": pl.UInt64, "seed_index": pl.Int32, "rep": pl.Int16,
    "env": pl.Int32, "first_step": pl.Int32, "last_step": pl.Int32,
    "first_row": pl.Int64, "n": pl.Int32, "rows": pl.Int32, "decisions": pl.Int32,
    "outcome": pl.Int8, "win": pl.Boolean, "heart_killed": pl.Boolean,
    "act": pl.Int8, "floor": pl.Int16, "hp": pl.Int16, "max_hp": pl.Int16, "gold": pl.Int32,
    "terminated": pl.Boolean, "truncated": pl.Boolean, "engine_error": pl.Boolean, "capped": pl.Boolean,
    "stalled": pl.Boolean, "complete": pl.Boolean, "rows_whole": pl.Boolean, "seed_mismatch": pl.Boolean, "want_seed": pl.UInt64,
    "actions": pl.List(pl.Int16), "encounter": pl.Int16,
    "base_game": pl.UInt64, "base_t": pl.Int32, "variant": pl.Int16, "world": pl.Int16, "det_seed": pl.UInt64,
    "spec": pl.UInt16, "group": pl.UInt64, "edits": pl.String,
}
# The bases of a set's derived games (``bases.parquet``; module docs).
BASES: dict[str, pl.DataType] = {"game": pl.UInt64, "seed": pl.UInt64, "actions": pl.List(pl.Int16)}
# A game record must carry these (the writer fills `first_row`, `n`, `complete`, `actions` and `group` at finalize).
GAMES_REQUIRED = ("game", "seed", "outcome", "terminated", "truncated", "engine_error")

# ``update`` and ``explored`` (2026-10-22) are a rollout trace's (`sts_train.rollout_trace`): the trainer's update the row
# was played in (1-based; its global step is the manifest's ``policy.global_step_start + (update - 1) * global_batch``)
# and whether the row's action came from the exploration draw (``ppo.py --explore-eps`` / ``--explore-spec``: the rows the
# loss rule treats as explored, whether or not the draw re-picked the policy's sample); null in every other producer's set.
DECISIONS: dict[str, pl.DataType] = {
    "game": pl.UInt64, "t": pl.Int32, "step": pl.Int32, "env": pl.Int16, "update": pl.Int32,
    **{k: dt for k, (_, dt) in SCALARS.items()},
    "action": pl.Int16, "legal": pl.Int16, "since_branch": pl.Int16, "explored": pl.Boolean,
    "in_combat": pl.Boolean, "macro": pl.Boolean, "x0": pl.Boolean, "complete": pl.Boolean, "searched": pl.Boolean,
    "value": pl.Float32, "V": pl.Float32, "W": pl.Float32, "v_root": pl.Float32, "Wc": pl.Float32,
    "r": pl.Float32, "rm": pl.Float32, "G": pl.Float32, "R": pl.Float32, "Gc": pl.Float32,
}
DECISIONS_REQUIRED = ("game", "t", "kind", "turn", "act", "floor", "action", "in_combat", "macro", "x0", "complete")
# The per-decision numbers a producer may pass (`TraceWriter.add_rows`'s ``values``).
VALUES = ("value", "V", "W", "v_root", "Wc", "r", "rm", "G", "R", "Gc", "searched")

POLICY: dict[str, pl.DataType] = {
    "game": pl.UInt64, "t": pl.Int32, "legal_idx": pl.List(pl.Int16), "pi": pl.List(pl.Float32),
    "prior": pl.List(pl.Float32), "q": pl.List(pl.Float32),
}

# The search's per-world values per root (module docs; ``search-NNNNN.parquet``).
SEARCH: dict[str, pl.DataType] = {
    "game": pl.UInt64, "t": pl.Int32, "opt_idx": pl.List(pl.Int16), "q_k": pl.List(pl.List(pl.Float32)),
    "worlds": pl.Int16, "combat": pl.Boolean,
}

OBS_KEYS: dict[str, pl.DataType] = {"game": pl.UInt64, "t": pl.Int32}

MANIFEST_KEYS = ("format", "trace_id", "production_id", "created", "finalized", "producer", "engine", "env_config",
                 "checkpoint", "policy", "reward", "seeds", "rows", "enums", "counts", "files", "notes")


def splitmix64(x: np.ndarray | int) -> np.ndarray:
    """SplitMix64's finalizer of ``x`` (uint64, vectorized; `sts_env.splitmix64`'s and `distill_train.splitmix64`'s)."""
    with np.errstate(over="ignore"):
        z = np.asarray(x, dtype=np.uint64) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def spec_word(spec) -> int:
    """The 16-bit ``spec`` of a producer's derived games (module docs "Game ids"): 0 for ``None``, else ``1 + h mod
    65535`` with ``h`` the first 16 bits (big-endian) of sha256 of ``spec``'s canonical JSON (sorted keys, no spaces)."""
    if spec is None:
        return 0
    h = hashlib.sha256(canonical_json(spec).encode()).digest()
    return 1 + int.from_bytes(h[:2], "big") % 65535


def canonical_json(spec) -> str:
    """The canonical JSON `spec_word` hashes (sorted keys, no spaces, ASCII; numpy scalars as numbers)."""
    return json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_json_default)


def game_id(seed, rep=0, variant=0, world=0, det_seed=0, derived=None, spec=0) -> np.ndarray:
    """The ``game`` key of each game (uint64; module docs "Game ids"): the seed itself for a natural game, the lineage's
    hash for a derived one. ``derived`` (bool, broadcast): which games are derived; default: those with a non-zero ``rep``,
    ``variant``, ``world``, ``det_seed`` or ``spec`` (a world played on the true hidden state at variant 0, world 0 of a
    producer without a spec must say so). ``spec`` the producer's `spec_word` (0 without one)."""
    seed = np.asarray(seed, dtype=np.uint64)
    rep, variant, world, spec = (np.asarray(v, dtype=np.uint64) for v in (rep, variant, world, spec))
    det = np.asarray(det_seed, dtype=np.uint64)
    if derived is None:
        derived = (rep != 0) | (variant != 0) | (world != 0) | (det != 0) | (spec != 0)
    derived = np.broadcast_to(np.asarray(derived, dtype=bool), seed.shape)
    lineage = rep | (variant << np.uint64(16)) | (world << np.uint64(32)) | (spec << np.uint64(48))
    hashed = splitmix64(seed ^ splitmix64(SALT ^ lineage) ^ det)
    return np.where(derived, hashed, seed).astype(np.uint64)


def _rows_a_subset() -> pl.Expr:
    """Over `GAMES`' columns: the natural games whose record says its rows are a subset of its decisions (null where the
    record does not know ``n`` or ``decisions``)."""
    return pl.col("base_game").is_null() & pl.col("decisions").is_not_null() & (pl.col("decisions") != pl.col("n"))


def row_subset() -> pl.Expr:
    """Over `GAMES`' columns: the **row-subset games** (module docs "A natural game whose rows are a subset"): natural,
    ``decisions`` known and other than ``n``, ``actions`` the producer's full log (as long as ``decisions``). False where
    a column it reads is null (a game without a record)."""
    return (_rows_a_subset() & (pl.col("actions").list.len() == pl.col("decisions"))).fill_null(False)


def subset_without_log() -> pl.Expr:
    """Over `GAMES`' columns: the natural games whose record says its rows are a subset of its decisions and whose
    ``actions`` is not the full log (the kept rows' actions, or none): no game from ``t`` 0 can be read from it."""
    return (_rows_a_subset() & (pl.col("actions").list.len().fill_null(0) != pl.col("decisions"))).fill_null(False)


def macro_codes(enum: list[str], macro_kinds=MACRO_KINDS) -> np.ndarray:
    """The decision-kind codes of ``macro_kinds`` in the schema's ``decision_kind`` enum (as `eval.macro_kind_codes`)."""
    return np.asarray([enum.index(k) for k in macro_kinds if k in enum], dtype=np.int64)


def row_classes(game: np.ndarray, t: np.ndarray, turn: np.ndarray, kind: np.ndarray, codes: np.ndarray):
    """``(in_combat, macro, x0)`` per row (module docs "Row classes"; rows in any order: ``x0`` looks the previous decision
    of the row's game up by ``(game, t - 1)``, so a row whose predecessor is not in the data counts as its game's first)."""
    turn = np.asarray(turn)
    in_combat = turn > 0
    macro = ~in_combat & np.isin(np.asarray(kind), codes)
    order = np.lexsort((t, game))
    g, tt, cb = np.asarray(game)[order], np.asarray(t)[order], in_combat[order]
    prev_out = np.ones(len(order), dtype=bool)
    same = (g[1:] == g[:-1]) & (tt[1:] == tt[:-1] + 1)
    prev_out[1:] = ~same | ~cb[:-1]
    x0 = np.zeros(len(order), dtype=bool)
    x0[order] = cb & prev_out
    return in_combat, macro, x0


def returns(game: np.ndarray, t: np.ndarray, reward: np.ndarray, complete: np.ndarray) -> np.ndarray:
    """The return from each row to its game's end (float64; module docs "Returns"): the rewards summed from the game's last
    row back, as `eval.play_decisions` sums them; NaN where ``complete`` is False. Rows in any order."""
    out = np.full(len(reward), np.nan, dtype=np.float64)
    order = np.lexsort((t, game))
    g = np.asarray(game)[order]
    cuts = np.flatnonzero(g[1:] != g[:-1]) + 1
    rw = np.asarray(reward, dtype=np.float64)
    comp = np.asarray(complete, dtype=bool)
    for part in np.split(order, cuts):
        if len(part) and comp[part[0]]:
            out[part] = np.cumsum(rw[part][::-1])[::-1]
    return out


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def new_manifest(producer: dict, engine: dict, env_config: dict, *, checkpoint: dict | None = None, policy: dict | None = None,
                 reward: dict | None = None, seeds: dict | None = None, enums: dict | None = None, production_id: str | None = None,
                 macro_kinds=MACRO_KINDS, notes: dict | None = None) -> dict:
    """A fresh manifest (the keys of `MANIFEST_KEYS`; ``files`` and ``counts`` are filled by the writer)."""
    tid = str(uuid.uuid4())
    return {
        "format": FORMAT, "trace_id": tid, "production_id": production_id or tid, "created": utc_now(), "finalized": False,
        "producer": producer, "engine": engine, "env_config": env_config, "checkpoint": checkpoint, "policy": policy,
        "reward": reward, "seeds": seeds, "rows": {"version": ROWS_VERSION, "macro_kinds": list(macro_kinds)},
        "enums": enums or {}, "counts": {}, "files": {}, "notes": notes or {},
    }


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    return str(o)


def write_manifest(out: str, manifest: dict) -> None:
    tmp = os.path.join(out, "manifest.json.tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1, default=_json_default)
    os.replace(tmp, os.path.join(out, "manifest.json"))


def read_manifest(path: str) -> dict:
    """The set's manifest (`FORMATS`: the compact layout and the layout of before both read; anything else refused)."""
    with open(os.path.join(path, "manifest.json")) as f:
        m = json.load(f)
    if m.get("format") not in FORMATS:
        raise ValueError(f"{path} is not a {FORMAT_V1} trace set (format {m.get('format')!r}; this checkout reads {list(FORMATS)})")
    return m


def file_marks(path: str) -> dict[str, str]:
    """A parquet file's marks (`PRIOR_META`, `SORTED_META`: its key-value metadata under ``sts_trace.``; empty for a file of
    before): its footer alone is read (polars' own ``ARROW:schema`` entry left out)."""
    try:
        return {k: v for k, v in pl.read_parquet_metadata(path).items() if k.startswith("sts_trace.")}
    except Exception:  # noqa: BLE001  (a file without a footer dict: nothing marked)
        return {}


def prior_is_pi(df: pl.DataFrame) -> bool:
    """Whether every row's ``prior`` equals its ``pi`` bit for bit (both float32 lists at ``legal_idx``; null lists and the
    lists' lengths compared too): the compact layout then stores ``pi`` alone (module docs "The compact layout")."""
    if "prior" not in df.columns or "pi" not in df.columns:
        return False
    a, b = df["pi"], df["prior"]
    if a.len() == 0:
        return True
    if not a.is_null().equals(b.is_null()) or not a.list.len().fill_null(-1).equals(b.list.len().fill_null(-1)):
        return False
    ea, eb = a.explode(), b.explode()
    if not ea.is_null().equals(eb.is_null()):
        return False
    va = ea.fill_null(0.0).cast(pl.Float32).to_numpy().view(np.uint32)
    vb = eb.fill_null(0.0).cast(pl.Float32).to_numpy().view(np.uint32)
    return bool(np.array_equal(va, vb))


def cast_frame(df: pl.DataFrame, columns: dict[str, pl.DataType], order: bool = True) -> pl.DataFrame:
    """``df`` with every column of ``columns`` it has cast to its dtype, in `columns`' order first (extra columns after,
    unchanged): the writer's normalization."""
    known = [c for c in columns if c in df.columns]
    extra = [c for c in df.columns if c not in columns]
    df = df.with_columns([pl.col(c).cast(columns[c]) for c in known])
    return df.select(known + extra) if order else df
