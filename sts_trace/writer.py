"""The trace writer: `TraceWriter` takes a producer's rows as they are played (per-step column arrays, as
`sts_train.distill_dump`'s shards take them) and its game records as games end, writes them to ``parts/`` in write
order on a worker thread, and `finalize_set` turns the parts into the sorted, whole-game files the reader expects
(`sts_trace.schema`'s module docs). Numpy and polars only.

Typical use (a producer's loop)::

    w = TraceWriter(out, schema.new_manifest(producer, engine, env_config, ...), env.schema(), obs_tables=("scalars", "cards"))
    for each step:
        w.add_rows(game_ids[live], t[live], scalars=ring["scalars"][si][live], action=a[live], step=step, env=live,
                   values={"value": v, "W": w_, "r": r, "rm": rm}, mask=ring["mask"][si][live], pi=pi, prior=prior,
                   obs={t: ring[t][si][live] for t in w.obs_tables})
    for each game that ends:
        w.add_game({"game": gid, "seed": seed, "outcome": ..., "terminated": ..., "truncated": ..., "engine_error": ..., "n": k, ...})
    manifest = w.close()        # flushes, writes games, finalizes (sorts, computes the classes, completeness and returns)

What the producer passes and what the writer derives:

- ``add_rows``: ``game`` (uint64, the keys of `schema.game_id`), ``t``, and either ``scalars`` (the observation's
  ``scalars`` rows, ``[n, 64]``, from which the denormalized columns of `schema.SCALARS` are read) or ``columns`` (those
  columns given directly, an adapter's case); ``action``; optionally ``step`` and ``env`` (scalars or arrays), ``mask``
  (``legal`` is its count), ``values`` (a dict of `schema.VALUES`: the critics, rewards, returns and ``searched``), the
  policy (``pi`` and ``prior`` as dense ``[n, A]`` log-probabilities with ``mask``; ``q`` likewise; stored sparse at the
  legal actions, built at the call so no dense array is buffered) and ``obs`` (the observation tables of
  ``obs_tables``, ``[n, ...]`` as the ring holds them). The columns may differ between calls (a value a producer has
  only at some rows): a column absent from a call is null at its rows.
- ``add_game``: a record with `schema.GAMES_REQUIRED` and any other `schema.GAMES` column; ``n``, the producer's count of
  the game's recorded decisions, is what makes a game complete (a record without it, like a game without a record, is
  never complete: ``rows`` says how many rows it has); ``actions`` when the producer has them, else `finalize_set` takes the
  rows'. A ``game`` recorded twice is refused. The records go to ``parts/games-NNNNN.parquet`` with each flush, so a
  producer that dies after a flush keeps the games it had recorded (`finalize_set` on what is there).
- `finalize_set` (also ``close(finalize=True)``): sorts the rows by ``(game, t)`` (a duplicate ``(game, t)`` is
  refused), computes ``in_combat``/``macro``/``x0``, fills each game's ``first_row``, ``rows``, ``actions`` (the recorded
  rows' actions, in order), ``group`` (the base game's key, else the game's key) and ``rows_whole`` (every decision played has
  its row: ``n`` known, ``rows == n`` and ``decisions`` null or equal to ``n``), joins ``complete`` (`schema`'s rule: a
  record, terminated, no engine error, every row written, and either every decision recorded or an explicit ``R`` at
  every row), computes ``G`` from ``r`` and ``R`` from ``rm`` at the rows where the producer gave none (NaN unless the game is
  complete with its rows whole; float32 rewards: a producer with float64 rewards passes its own), writes the compact layout
  (`schema`'s module docs "The compact layout"): one ``decisions.parquet`` (row groups of `schema.FILE_ROW_GROUP`), one
  ``search.parquet``, ``policy.parquet`` only when the obs units do not hold every decision's policy row (else
  ``files.policy_in_obs``: the units are the policy's store), ``prior`` stored only where it differs from ``pi`` somewhere,
  ``games.parquet`` and ``bases.parquet`` (the bases of the set's derived games, `add_base`: one row per base, the parts'
  repeats merged, a base recorded with two different logs refused), moves the ``obs`` parts up (each unit sorted by
  ``(game, t)`` with its marks, `write_unit`: the parts of a writer of before are rewritten so; the units' ``prior``
  columns made to agree), updates the manifest and removes ``parts/``. A rerun after a crash picks up where it was.
- ``add_base``: a derived game's base (`schema.BASES`: the base's key, the seed it played and its decision log from
  ``t`` 0, at least to the deepest ``base_t`` the producer branches at; the full log when it has it), once per base (a
  repeat with the same log is ignored, another log refused); written with the flushes as ``parts/bases-NNNNN.parquet``.
- ``add_search``: the search's per-world values at the roots of a batch (`schema.SEARCH`; `search_frame` builds the
  rows from flat arrays: one row per root, its options' action indices and their ``[options, worlds]`` values), keyed
  by ``(game, t)`` of decisions the producer adds too; written with the flushes as ``parts/search-NNNNN.parquet`` and
  chunked with the decisions at finalize (``search-NNNNN.parquet`` beside ``decisions-NNNNN.parquet``).
- ``set_running``: the games running at this flush (records without an end: ``game``, ``seed`` and what else the
  producer knows, no ``n``), rewritten as ``parts/running.parquet`` with every flush, so a producer killed mid-game (a
  trainer stopped by a signal) leaves its running games' seeds and envs behind: `finalize_set` records them (as
  incomplete games) where no record arrived. A producer that closes cleanly needs no more than its last call.
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

from . import schema as S

PARTS = "parts"
RUNNING = "running.parquet"  # (under parts/: the games running at the last flush, `TraceWriter.set_running`)


def _with_all(df: pl.DataFrame, columns: dict[str, pl.DataType]) -> pl.DataFrame:
    """``df`` with every column of ``columns`` (missing ones null), cast, in order; extra columns after."""
    missing = [pl.lit(None, dtype=dt).alias(c) for c, dt in columns.items() if c not in df.columns]
    if missing:
        df = df.with_columns(missing)
    return S.cast_frame(df, columns)


def _empty(columns: dict[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame({c: pl.Series(c, [], dtype=dt) for c, dt in columns.items()})


def policy_frame(game: np.ndarray, t: np.ndarray, mask: np.ndarray, pi: np.ndarray, prior: np.ndarray,
                 q: np.ndarray | None = None) -> pl.DataFrame:
    """The sparse policy rows (`schema.POLICY`) of dense ``[n, A]`` log-probabilities: ``legal_idx`` the mask's true
    columns, ascending, and ``pi``, ``prior`` (and ``q``) at them as float32 lists."""
    n = len(game)
    m = np.asarray(mask).astype(bool)
    rows, cols = np.nonzero(m)
    flat = {"row": rows.astype(np.int64), "legal_idx": cols.astype(np.int16),
            "pi": np.asarray(pi, dtype=np.float32)[rows, cols], "prior": np.asarray(prior, dtype=np.float32)[rows, cols]}
    aggs = [pl.col("legal_idx"), pl.col("pi"), pl.col("prior")]
    if q is not None:
        flat["q"] = np.asarray(q, dtype=np.float32)[rows, cols]
        aggs.append(pl.col("q"))
    agg = pl.DataFrame(flat).group_by("row", maintain_order=True).agg(aggs)
    keys = pl.DataFrame({"row": np.arange(n, dtype=np.int64), "game": np.asarray(game, dtype=np.uint64),
                         "t": np.asarray(t, dtype=np.int32)})
    df = keys.join(agg, on="row", how="left", maintain_order="left").drop("row")
    return _with_all(df, {k: v for k, v in S.POLICY.items() if q is not None or k != "q"})


def search_frame(game: np.ndarray, t: np.ndarray, root: np.ndarray, opt_idx: np.ndarray, q_k: np.ndarray, worlds: np.ndarray,
                 combat: np.ndarray | bool = False) -> pl.DataFrame:
    """The search rows (`schema.SEARCH`) of ``R`` roots given flat: ``game``, ``t``, ``worlds`` and ``combat`` per root
    (``[R]``; ``combat`` a bool or ``[R]``), and per option ``root`` (its root's index in ``0..R``), ``opt_idx`` (its
    action) and ``q_k`` (``[P, W_max]`` float32: its value on each of its root's worlds, the columns past the root's
    ``worlds`` ignored; NaN where a line was not played). Options in any order: each root's are sorted by action."""
    R = len(game)
    root = np.asarray(root, dtype=np.int64)
    q = np.ascontiguousarray(np.asarray(q_k, dtype=np.float32))
    if q.ndim != 2 or q.shape[0] != len(root) or len(opt_idx) != len(root):
        raise ValueError(f"search_frame: {len(root)} options, opt_idx {len(opt_idx)}, q_k {q.shape}")
    worlds = np.asarray(worlds, dtype=np.int64)
    if R == 0:
        return _empty(S.SEARCH)
    if (worlds < 1).any() or (worlds > q.shape[1]).any():
        raise ValueError(f"search_frame: worlds must be in 1..{q.shape[1]}")
    if (np.bincount(root, minlength=R) == 0).any():
        raise ValueError("search_frame: a root without options")
    order = np.lexsort((np.asarray(opt_idx), root))
    opts = pl.DataFrame({"root": root[order], "opt_idx": np.asarray(opt_idx, dtype=np.int16)[order],
                         "q_k": pl.Series(q[order], dtype=pl.Array(pl.Float32, q.shape[1])).arr.to_list()})
    opts = opts.join(pl.DataFrame({"root": np.arange(R, dtype=np.int64), "worlds": worlds}), on="root", how="left")
    opts = opts.with_columns(pl.col("q_k").list.head(pl.col("worlds")))
    agg = opts.group_by("root", maintain_order=True).agg(pl.col("opt_idx"), pl.col("q_k"))
    roots = pl.DataFrame({"root": np.arange(R, dtype=np.int64), "game": np.asarray(game, dtype=np.uint64),
                          "t": np.asarray(t, dtype=np.int32), "worlds": worlds.astype(np.int16),
                          "combat": np.broadcast_to(np.asarray(combat, dtype=bool), (R,))})
    return _with_all(roots.join(agg, on="root", how="left", maintain_order="left").drop("root"), S.SEARCH)


def expand_prior(lf: pl.LazyFrame) -> pl.LazyFrame:
    """``lf`` (a scan of policy-bearing files whose ``prior`` is ``pi``: the compact layout's shared prior) with ``prior``
    added as a copy of ``pi``, placed after it as the files of before had it."""
    cols = lf.collect_schema().names()
    if "prior" in cols or "pi" not in cols:
        return lf
    at = cols.index("pi") + 1
    return lf.with_columns(pl.col("pi").alias("prior")).select(cols[:at] + ["prior"] + cols[at:])


def scan_policy_bearing(path: str) -> pl.LazyFrame:
    """A scan of one obs unit or policy file with ``prior`` expanded from ``pi`` where the file's metadata says so
    (`schema.PRIOR_META`): what the file answers for, as a file of before held it."""
    lf = pl.scan_parquet(path)
    return expand_prior(lf) if S.file_marks(path).get(S.PRIOR_META) == "pi" else lf


def write_unit(df: pl.DataFrame, path: str, *, level: int = S.OBS_LEVEL, row_group_size: int | None = S.OBS_ROW_GROUP,
               verify: bool = False) -> dict:
    """A compact-layout obs unit (`schema`'s "The compact layout"): ``df`` (an `obs_frame`, any row order) sorted by
    ``(game, t)``, its ``prior`` column dropped where it equals ``pi`` on every row (`schema.prior_is_pi`), written to
    ``path`` at zstd ``level`` in row groups of `schema.OBS_ROW_GROUP` with the marks `schema.SORTED_META` (and
    `schema.PRIOR_META`); with ``verify`` read back (``prior`` expanded) and compared to the sorted frame, the file removed
    and a ValueError raised on a difference. Returns ``{"rows", "prior_shared"}``."""
    want = df.sort(["game", "t"], maintain_order=True)
    marks = {S.SORTED_META: "1"}
    shared = S.prior_is_pi(want)
    df = want.drop("prior") if shared else want
    if shared:
        marks[S.PRIOR_META] = "pi"
    df.write_parquet(path, compression="zstd", compression_level=level, row_group_size=row_group_size, metadata=marks)
    if verify and not scan_policy_bearing(path).collect().equals(want):
        os.remove(path)
        raise ValueError(f"{path}: the unit read back differs from the frame written (removed)")
    return {"rows": df.height, "prior_shared": shared}


def write_policy_file(pol: pl.DataFrame, path: str, *, level: int = S.FILE_LEVEL, row_group_size: int = S.FILE_ROW_GROUP) -> bool:
    """``policy.parquet`` of the compact layout: ``pol`` (sorted, `schema.POLICY`) with ``prior`` dropped where it is ``pi``
    on every row (the mark `schema.PRIOR_META`); returns whether it was."""
    shared = S.prior_is_pi(pol)
    marks = {S.PRIOR_META: "pi"} if shared else {}
    (pol.drop("prior") if shared else pol).write_parquet(path, compression="zstd", compression_level=level, row_group_size=row_group_size,
                                                        metadata=marks)
    return shared


def unit_rows(path: str) -> int:
    """The rows of a parquet file, from its footer."""
    return int(pl.scan_parquet(path).select(pl.len()).collect().item())


def obs_frame(game: np.ndarray, t: np.ndarray, obs: dict[str, np.ndarray], policy: pl.DataFrame | None = None, *,
              copy: bool = True) -> pl.DataFrame:
    """The observation rows as binary blobs (`schema`'s ``obs`` file): each table's row bytes as the ring holds them;
    ``policy`` (a `policy_frame` of the same rows) adds its sparse columns beside them. A table's column is built from its
    contiguous buffer (a fixed-size array of bytes cast to a list, then to binary: no Python object per row; the same
    frame as one of ``bytes(row)`` objects, which a table over 4 GiB keeps too), and polars takes a numpy buffer without
    copying it, so by default each table is copied first (the frame owns its tables' bytes, as a frame of ``bytes``
    objects did: a producer's ring is written again). ``copy`` False lets the tables' columns alias the caller's arrays
    (no copy at all: the caller must not write them while the frame lives; `sts_trace.cache`'s replayed rows). The keys
    are apart from ``copy``, as they always were: ``game`` and ``t`` alias the caller's arrays where those are already
    contiguous uint64 and int32 (anything else is converted or copied on the way in), so a caller that rewrites its key
    arrays passes copies. Measured 2026-11-13 on xxxxxx, 7,626 rows of 13 tables (8.4 KB a row): 83 ms as ``bytes``
    objects, 23 ms with the copy, 4 ms aliased. A table at zero rows is refused as before (numpy cannot infer its width)."""
    n = len(game)
    cols = {"game": np.asarray(game, dtype=np.uint64), "t": np.asarray(t, dtype=np.int32)}
    for name, arr in obs.items():
        a = np.asarray(arr)
        if a.shape[0] != n:
            raise ValueError(f"obs table {name}: {a.shape[0]} rows, not {n}")
        a = np.array(a, order="C") if copy else np.ascontiguousarray(a)
        b = a.reshape(n, -1).view(np.uint8)
        cols[name] = pl.Series(name, b).cast(pl.List(pl.UInt8)).cast(pl.Binary)  # (Array(UInt8, width) -> List -> Binary)
    df = pl.DataFrame(cols)
    if policy is not None:
        if policy.height != n:
            raise ValueError(f"policy: {policy.height} rows, not {n}")
        df = pl.concat([df, policy.drop(["game", "t"])], how="horizontal")
    return df


class TraceWriter:
    """Writes a trace set (module docs). ``out`` must be new or empty; ``manifest`` a `schema.new_manifest`;
    ``env_schema`` the env's `sts_env.Schema` (its enums go to the manifest, its ``scalars`` columns are read);
    ``obs_tables`` the observation tables ``add_rows`` records (none by default: the replay regenerates them), with the
    sparse policy columns beside them under ``obs_policy`` (the default: a training unit in one file, `sts_trace.loader`);
    ``rows_per_part`` the parts' size in rows and ``obs_bytes_per_part`` the bound on a part's buffered observation
    bytes (the obs rows are big: a part flushes at either bound); ``level`` zstd's."""

    def __init__(self, out: str, manifest: dict, env_schema, *, obs_tables=(), obs_policy: bool = True, rows_per_part: int = 1 << 20,
                 obs_bytes_per_part: int = 1 << 29, level: int = 3):
        if os.path.isdir(out) and [f for f in os.listdir(out) if f not in ("meta.json", "meta.json.tmp")]:
            raise FileExistsError(f"{out} is not empty")  # (a producer's own meta.json written first is fine)
        os.makedirs(os.path.join(out, PARTS), exist_ok=True)
        self.out, self.level = out, level
        self.rows_per_part, self.obs_bytes_per_part = rows_per_part, obs_bytes_per_part
        self.schema = env_schema
        names = {c.name for c in env_schema["scalars"].columns}
        self.scal = {k: (env_schema.col("scalars", col), dt) for k, (col, dt) in S.SCALARS.items() if col in names}
        self.obs_tables = tuple(obs_tables)
        self.obs_row_bytes = 0
        for tab in self.obs_tables:
            if tab not in env_schema.obs_tables:
                raise ValueError(f"obs table {tab!r} is not an observation table of the schema")
            self.obs_row_bytes += int(np.dtype(env_schema[tab].dtype).itemsize * np.prod(env_schema[tab].shape))
        self.manifest = manifest
        enums = manifest.setdefault("enums", {})
        for e in ("decision_kind", "outcome", "room_symbol"):
            enums.setdefault(e, list(env_schema.enums[e]))
        manifest.setdefault("rows", {"version": S.ROWS_VERSION, "macro_kinds": list(S.MACRO_KINDS)})
        manifest["files"] = {}
        self.obs_policy = bool(obs_policy)
        if self.obs_tables:
            manifest["files"]["obs"] = {"tables": {t: {"dtype": str(env_schema[t].dtype), "shape": list(env_schema[t].shape)}
                                                   for t in self.obs_tables}, "sorted": False, "paths": [], "policy": False}
        self._dec: list[pl.DataFrame] = []
        self._pol: list[pl.DataFrame] = []
        self._obs: list[pl.DataFrame] = []
        self._search: list[pl.DataFrame] = []
        self._running: list[dict] | None = None
        self._rows = self._obs_bytes = 0
        self.rows = 0
        self.games: list[dict] = []   # the records since the last flush (a part per flush: a crashed producer keeps them)
        self.games_total = 0
        self._seen: set[int] = set()
        self.bases: list[dict] = []   # the bases since the last flush
        self._bases_seen: dict[int, tuple] = {}
        self.parts = {"decisions": 0, "policy": 0, "obs": 0, "games": 0, "bases": 0, "search": 0}
        self._pool = ThreadPoolExecutor(2)
        self._pending: list = []
        self.has_policy: bool | None = None
        self.closed = False
        S.write_manifest(out, manifest)

    # ---- rows and games
    def add_rows(self, game, t, *, action, scalars=None, columns: dict[str, np.ndarray] | None = None, step=None, env=None,
                 values: dict[str, np.ndarray] | None = None, mask=None, pi=None, prior=None, q=None,
                 obs: dict[str, np.ndarray] | None = None) -> None:
        """One batch of decisions (module docs). ``scalars`` ``[n, 64]`` or ``columns`` (trace columns by name) give the
        denormalized columns; ``step``/``env`` a scalar or ``[n]``; ``values`` the numbers of `schema.VALUES`."""
        game = np.asarray(game, dtype=np.uint64)
        n = len(game)
        cols: dict[str, np.ndarray] = {"game": game, "t": np.asarray(t, dtype=np.int32)}
        if scalars is not None:
            sc = np.asarray(scalars)
            if sc.shape[0] != n:
                raise ValueError(f"scalars: {sc.shape[0]} rows, not {n}")
            for k, (c, dt) in self.scal.items():
                v = sc[:, c]
                cols[k] = (v != 0) if dt == pl.Boolean else v
        if columns:
            for k, v in columns.items():
                if k not in S.DECISIONS or k in ("game", "t"):
                    raise ValueError(f"columns: {k!r} is not a decisions column")
                cols[k] = np.asarray(v)
        for k in ("kind", "turn", "act", "floor"):
            if k not in cols:
                raise ValueError(f"add_rows needs {k} (scalars or columns)")
        cols["action"] = np.asarray(action, dtype=np.int16)
        if step is not None:
            cols["step"] = np.broadcast_to(np.asarray(step, dtype=np.int32), (n,))
        if env is not None:
            cols["env"] = np.broadcast_to(np.asarray(env, dtype=np.int16), (n,))
        if mask is not None:
            cols["legal"] = np.asarray(mask).astype(bool).sum(1).astype(np.int16)
        for k, v in (values or {}).items():
            if k not in S.VALUES:
                raise ValueError(f"values: {k!r} is not one of {S.VALUES}")
            cols[k] = np.asarray(v)
        for k, v in cols.items():
            if v.shape[0] != n:
                raise ValueError(f"column {k}: {v.shape[0]} rows, not {n}")
        if (pi is None) != (prior is None):
            raise ValueError("pi and prior come together")
        if pi is not None:
            if mask is None:
                raise ValueError("the policy needs the mask")
            if self.has_policy is False:
                raise ValueError("earlier rows had no policy")
            self.has_policy = True
        elif self.has_policy:
            raise ValueError("earlier rows had a policy")
        else:
            self.has_policy = False
        if self.obs_tables and (obs is None or any(tab not in obs for tab in self.obs_tables)):
            raise ValueError(f"obs needs the tables {self.obs_tables}")
        # (every check done: the batch's frames)
        self._dec.append(S.cast_frame(pl.DataFrame({k: pl.Series(k, v) for k, v in cols.items()}), S.DECISIONS))
        pf = policy_frame(game, cols["t"], mask, pi, prior, q) if pi is not None else None
        if pf is not None:
            self._pol.append(pf)
        if self.obs_tables:
            with_pol = pf if self.obs_policy else None
            self._obs.append(obs_frame(game, cols["t"], {tab: obs[tab] for tab in self.obs_tables}, with_pol))
            if with_pol is not None and not self.manifest["files"]["obs"]["policy"]:
                self.manifest["files"]["obs"]["policy"] = True
                S.write_manifest(self.out, self.manifest)  # (on disk at once: a producer killed later leaves a set a trainer can take)
            self._obs_bytes += n * self.obs_row_bytes
        self._rows += n
        self.rows += n
        if self._rows >= self.rows_per_part or (self.obs_tables and self._obs_bytes >= self.obs_bytes_per_part):
            self.flush()

    def add_game(self, record: dict) -> None:
        """A game's record (`schema.GAMES`; `schema.GAMES_REQUIRED` needed; a ``game`` recorded before is refused)."""
        missing = [k for k in S.GAMES_REQUIRED if k not in record]
        if missing:
            raise ValueError(f"game record lacks {missing}")
        bad = [k for k in record if k not in S.GAMES]
        if bad:
            raise ValueError(f"game record: unknown columns {bad}")
        g = int(record["game"])
        if g in self._seen:
            raise ValueError(f"game {g} recorded twice")
        self._seen.add(g)
        self.games.append(dict(record))

    def add_search(self, frame: pl.DataFrame) -> None:
        """The search's per-world values at a batch's roots (module docs; a `search_frame`), keyed by ``(game, t)`` of
        decisions this writer gets too (checked at finalize)."""
        if frame.height:
            self._search.append(_with_all(frame, S.SEARCH).select(list(S.SEARCH)))

    def set_running(self, records: list[dict]) -> None:
        """The games running now (module docs): partial records (`schema.GAMES_REQUIRED` filled in here: outcome 0, no
        end flags) written as ``parts/running.parquet`` with the next flush, replacing the file of the flush before."""
        out = []
        for r in records:
            bad = [k for k in r if k not in S.GAMES]
            if bad:
                raise ValueError(f"running record: unknown columns {bad}")
            out.append({"outcome": 0, "terminated": False, "truncated": False, "engine_error": False, **r})
        self._running = out

    def add_base(self, game: int, seed: int, actions) -> None:
        """A derived game's base (module docs; `schema.BASES`): its key ``game`` (the worlds' ``base_game``), the seed it
        played and its decision log from ``t`` 0. A repeat with the same log, or a prefix of the known one, is ignored; a
        longer log the known one is a prefix of replaces it (`merge_bases` keeps the longest at finalize); another log,
        or another seed, is refused."""
        g = int(game)
        acts = tuple(int(a) for a in np.asarray(actions).reshape(-1).tolist())
        seen = self._bases_seen.get(g)
        if seen is not None:
            sd, known = seen
            n = min(len(known), len(acts))
            if sd != int(seed) or known[:n] != acts[:n]:
                raise ValueError(f"base {g} recorded twice with different seeds or actions")
            if len(acts) <= len(known):
                return
        self._bases_seen[g] = (int(seed), acts)
        self.bases.append({"game": g, "seed": int(seed), "actions": list(acts)})

    # ---- parts
    def flush(self) -> None:
        """The buffered rows as a unit (``parts/decisions-NNNNN``, ``policy-``, ``obs-``) and the records since the last
        flush as ``parts/games-NNNNN.parquet`` (so a producer that dies keeps the games it recorded), on the worker."""
        games, bases, running = self.games, self.bases, self._running
        self.games, self.bases, self._running = [], [], None
        if not self._rows and not games and not bases and not self._search and running is None:
            return
        dec, pol, obs, search = self._dec, self._pol, self._obs, self._search
        self._dec, self._pol, self._obs, self._search, self._rows, self._obs_bytes = [], [], [], [], 0, 0
        idx = self.parts["decisions"]
        if dec:
            self.parts["decisions"] += 1
        if pol:
            self.parts["policy"] += 1
        if obs:
            self.parts["obs"] += 1
        gidx = self.parts["games"]
        if games:
            self.parts["games"] += 1
            self.games_total += len(games)
        bidx = self.parts["bases"]
        if bases:
            self.parts["bases"] += 1
        sidx = self.parts["search"]
        if search:
            self.parts["search"] += 1
        while len(self._pending) >= 2:
            self._pending.pop(0).result()
        self._pending.append(self._pool.submit(self._write_part, idx, dec, pol, obs, gidx, games, bidx, bases, sidx, search, running))

    def _write_part(self, idx: int, dec: list, pol: list, obs: list, gidx: int, games: list, bidx: int = 0, bases: list = (),
                    sidx: int = 0, search: list = (), running: list | None = None) -> None:
        # Every file is written as a temporary first, then all are renamed in one pass, the decisions first: a producer
        # killed mid-flush (a trainer stopped by a signal) leaves at most a decisions part without its policy, which
        # `assemble` leaves out, or rows whose obs, search rows, records or running snapshot are the flush before's.
        written: list[tuple[str, str]] = []

        def write(df: pl.DataFrame, kind: str, i: int | None) -> None:
            path = os.path.join(self.out, PARTS, f"{kind}-{i:05d}.parquet" if i is not None else kind)
            df.write_parquet(path + ".tmp", compression="zstd", compression_level=self.level)
            written.append((path + ".tmp", path))

        if dec:
            write(pl.concat(dec, how="diagonal_relaxed"), "decisions", idx)
        if pol:
            write(pl.concat(pol, how="diagonal_relaxed"), "policy", idx)
        if obs:  # (a unit in its final form: sorted, prior once, zstd 9; finalize moves it up as it is)
            path = os.path.join(self.out, PARTS, f"obs-{idx:05d}.parquet")
            write_unit(pl.concat(obs, how="diagonal_relaxed"), path + ".tmp")
            written.append((path + ".tmp", path))
        if search:
            write(pl.concat(search, how="diagonal_relaxed"), "search", sidx)
        if games:
            write(_with_all(records_frame(games), S.GAMES), "games", gidx)
        if bases:
            write(bases_frame(list(bases)), "bases", bidx)
        if running is not None:
            write(_with_all(records_frame(running), S.GAMES), RUNNING, None)
        for tmp, path in written:
            os.replace(tmp, path)

    def close(self, finalize: bool = True) -> dict:
        """Flushes, waits for the writes, writes the game records and the manifest; with ``finalize`` (the default)
        runs `finalize_set` and returns its manifest. A second call after a successful one returns the manifest."""
        if self.closed:
            return self.manifest
        self.flush()
        for f in self._pending:
            f.result()
        self._pending = []
        self._pool.shutdown()
        self.manifest["counts"] = {"games_recorded": self.games_total, "decisions": self.rows}
        self.manifest["files"]["parts"] = dict(self.parts)
        S.write_manifest(self.out, self.manifest)
        self.closed = True
        return finalize_set(self.out) if finalize else self.manifest


def bases_frame(bases: list[dict]) -> pl.DataFrame:
    """The bases as a frame with `schema.BASES`' dtypes."""
    if not bases:
        return _empty(S.BASES)
    return pl.DataFrame({c: pl.Series(c, [b.get(c) for b in bases], dtype=S.BASES[c]) for c in S.BASES})


def merge_bases(frames: list[pl.DataFrame]) -> pl.DataFrame:
    """The parts' (or the sets') bases as one frame: the repeats of a base merged, and of logs of different lengths the
    longest kept when the others are its prefixes (one producer writes the log to ``base_t``, another the full log); a
    base with two logs that disagree (or two seeds) refused: a producer's part written twice, or two productions' bases
    of one key (`Trace.bases` across sets, `sts_trace.replay`'s ``bases=``)."""
    frames = [f for f in frames if f.height]
    if not frames:
        return _empty(S.BASES)
    b = _with_all(pl.concat(frames, how="diagonal_relaxed"), S.BASES).select(list(S.BASES)).unique(maintain_order=True)
    if b["game"].n_unique() == b.height:
        return b.sort("game")
    out = []
    for (game,), grp in b.group_by("game", maintain_order=True):
        rows = grp.sort(pl.col("actions").list.len(), descending=True, maintain_order=True).to_dicts()
        top = rows[0]
        for r in rows[1:]:
            if r["seed"] != top["seed"] or list(top["actions"][:len(r["actions"])]) != list(r["actions"]):
                raise ValueError(f"base {game} recorded with different seeds or actions")
        out.append(top)
    return bases_frame(out).sort("game")


def records_frame(records: list[dict]) -> pl.DataFrame:
    """The game records as a frame with `schema.GAMES`' dtypes (column by column, so uint64 keys above 2^63 and lists
    are typed, never inferred)."""
    if not records:
        return _empty(S.GAMES)
    present = [c for c in S.GAMES if any(c in r for r in records)]
    return pl.DataFrame({c: pl.Series(c, [r.get(c) for r in records], dtype=S.GAMES[c]) for c in present})


# ---- finalize
def assemble(out: str, manifest: dict) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame | None, pl.DataFrame, pl.DataFrame | None]:
    """The sorted decisions, the completed game records, the sorted policy (None without one), the bases and the sorted
    search rows (None without any) of a set's ``parts/`` (module docs: `finalize_set`'s computations, in memory; the
    reader uses it on a set not yet finalized)."""
    parts = os.path.join(out, PARTS)
    dfiles = sorted(glob.glob(os.path.join(parts, "decisions-*.parquet")))
    pfiles = sorted(glob.glob(os.path.join(parts, "policy-*.parquet")))
    gfiles = sorted(glob.glob(os.path.join(parts, "games-*.parquet")))
    bfiles = sorted(glob.glob(os.path.join(parts, "bases-*.parquet")))
    sfiles = sorted(glob.glob(os.path.join(parts, "search-*.parquet")))
    if pfiles:  # a decisions part without its policy part: a producer killed between the two renames (`_write_part`)
        have = {os.path.basename(p) for p in pfiles}
        orphans = [d for d in dfiles if os.path.basename(d).replace("decisions-", "policy-") not in have]
        for d in orphans:
            print(f"{out}: {os.path.basename(d)} has no policy part (the producer died mid-flush): its rows are left out", file=sys.stderr)
        dfiles = [d for d in dfiles if d not in orphans]
    bases = merge_bases([pl.read_parquet(p) for p in bfiles])
    if os.path.exists(os.path.join(parts, "games.parquet")):  # (a set written before the records went out per flush)
        gfiles.append(os.path.join(parts, "games.parquet"))
    dec = pl.concat([pl.read_parquet(p) for p in dfiles], how="diagonal_relaxed") if dfiles else _empty(S.DECISIONS)
    dec = _with_all(dec, S.DECISIONS).sort(["game", "t"], maintain_order=True)
    g_np, t_np = dec["game"].to_numpy(), dec["t"].to_numpy()
    dup = np.flatnonzero((g_np[1:] == g_np[:-1]) & (t_np[1:] == t_np[:-1]))
    if len(dup):
        raise ValueError(f"{out}: {len(dup)} duplicate (game, t) rows, the first at game {g_np[dup[0]]} t {t_np[dup[0]]}")
    enum = manifest["enums"]["decision_kind"]
    codes = S.macro_codes(enum, manifest["rows"]["macro_kinds"])
    ic, ma, x0 = S.row_classes(g_np, t_np, dec["turn"].to_numpy(), dec["kind"].to_numpy(), codes)
    dec = dec.with_columns(pl.Series("in_combat", ic), pl.Series("macro", ma), pl.Series("x0", x0))
    stats = dec.group_by("game", maintain_order=True).agg(
        pl.len().cast(pl.Int32).alias("n_rows"), pl.col("action").alias("actions_rows"),
        pl.col("R").is_not_null().all().alias("R_given"))
    stats = stats.with_columns((pl.col("n_rows").cast(pl.Int64).cum_sum() - pl.col("n_rows")).alias("first_row"))
    games = _with_all(pl.concat([pl.read_parquet(p) for p in gfiles], how="diagonal_relaxed") if gfiles else _empty(S.GAMES), S.GAMES)
    if games["game"].n_unique() != games.height:
        raise ValueError(f"{out}: a game is recorded twice")
    rfile = os.path.join(parts, RUNNING)
    if os.path.exists(rfile):  # the games running at the producer's last flush (`TraceWriter.set_running`): records without an end
        running = _with_all(pl.read_parquet(rfile), S.GAMES).join(games.select("game"), on="game", how="anti")
        if running.height:
            games = pl.concat([games, running], how="diagonal_relaxed")
    g = games.drop(["first_row", "rows_whole", "rows"]).join(stats, on="game", how="full", coalesce=True)
    g = g.with_columns(
        pl.col("outcome").is_not_null().alias("has_record"), pl.col("n_rows").fill_null(0).alias("rows"), pl.col("R_given").fill_null(False),
        pl.col("terminated").fill_null(False), pl.col("truncated").fill_null(False), pl.col("engine_error").fill_null(False),
        pl.col("outcome").fill_null(0), pl.col("rep").fill_null(0),
    )
    g = g.with_columns(
        pl.coalesce(pl.col("actions"), pl.col("actions_rows")).alias("actions"),
        # (a natural game's key, not its played seed; a repeat of a seed, rep > 0, splits with its seed's natural game)
        pl.coalesce(pl.col("group"), pl.col("base_game"), pl.when(pl.col("rep") > 0).then(pl.col("seed")), pl.col("game")).alias("group"),
    )
    known = pl.col("n").is_not_null() & (pl.col("rows") == pl.col("n"))
    whole = known & (pl.col("decisions").is_null() | (pl.col("decisions") == pl.col("n")))
    g = g.with_columns(
        whole.alias("rows_whole"),
        (pl.col("has_record") & pl.col("terminated") & ~pl.col("engine_error") & known
         & (pl.col("decisions").is_null() | (pl.col("decisions") == pl.col("n")) | pl.col("R_given"))).alias("complete"),
    )
    g = _with_all(g.drop(["n_rows", "actions_rows", "has_record", "R_given"]).sort("game"), S.GAMES)
    dec = dec.drop("complete").join(g.select("game", "complete", "rows_whole"), on="game", how="left",
                                    maintain_order="left", validate="m:1")
    assert (dec["game"].to_numpy() == g_np).all()
    whole_rows = (dec["complete"] & dec["rows_whole"]).to_numpy()
    for col, src in (("G", "r"), ("R", "rm")):
        computed = pl.Series(col, S.returns(g_np, t_np, dec[src].fill_null(np.nan).to_numpy().astype(np.float64), whole_rows).astype(np.float32))
        dec = dec.with_columns(pl.when(pl.col(col).is_null()).then(computed).otherwise(pl.col(col)).alias(col))
    dec = _with_all(dec.drop("rows_whole"), S.DECISIONS)
    pol = None
    if pfiles:
        pol = _with_all(pl.concat([pl.read_parquet(p) for p in pfiles], how="diagonal_relaxed").sort(["game", "t"], maintain_order=True), S.POLICY)
        if pol.height != dec.height or not (pol["game"].to_numpy() == g_np).all() or not (pol["t"].to_numpy() == t_np).all():
            raise ValueError(f"{out}: the policy rows do not match the decisions")
    search = None
    if sfiles:
        search = _with_all(pl.concat([pl.read_parquet(p) for p in sfiles], how="diagonal_relaxed"), S.SEARCH)
        search = search.sort(["game", "t"], maintain_order=True)
        sg, st = search["game"].to_numpy(), search["t"].to_numpy()
        if len(sg) and ((sg[1:] == sg[:-1]) & (st[1:] == st[:-1])).any():
            raise ValueError(f"{out}: a (game, t) has two search rows")
        orphan = search.select("game", "t").join(dec.select("game", "t"), on=["game", "t"], how="anti").height
        if orphan:
            raise ValueError(f"{out}: {orphan} search rows have no decision")
    return dec, g, pol, bases, search


def _chunks(game: np.ndarray, chunk_rows: int) -> list[tuple[int, int]]:
    """``(start, end)`` row ranges of whole games, about ``chunk_rows`` each (a game never splits)."""
    n = len(game)
    if n == 0:
        return []
    starts = np.flatnonzero(np.r_[True, game[1:] != game[:-1]])
    cid = starts // chunk_rows
    bounds = starts[np.r_[True, cid[1:] != cid[:-1]]]
    ends = np.r_[bounds[1:], n]
    return [(int(a), int(b)) for a, b in zip(bounds, ends)]


def settle_units(out: str, paths: list[str], *, workers: int = 8) -> dict:
    """The obs units ``paths`` (names under ``out``) brought to the compact layout's one form (`schema`'s "The compact
    layout"): a unit without the sorted mark (a writer of before, or a cache written before) is rewritten through
    `write_unit` (sorted, ``prior`` dropped where it is ``pi``), then the units' ``prior`` columns are made to agree: where
    some unit keeps ``prior`` and others dropped it (a lookahead dump's unit without a searched row), the latter get it back
    (``prior = pi``), so a scan of the units sees one schema. Each rewrite goes to a temporary name and replaces its unit.
    Returns ``{"policy": whether the units hold the policy, "prior_shared": whether no unit has a prior column,
    "rewritten": count}``."""
    from concurrent.futures import ThreadPoolExecutor

    full = [os.path.join(out, p) for p in paths]
    if not full:
        return {"policy": False, "prior_shared": False, "rewritten": 0}

    def settle(p: str) -> tuple[bool, bool, bool]:
        marks = S.file_marks(p)
        cols = pl.read_parquet_schema(p)
        rewritten = False
        if S.SORTED_META not in marks:  # (a unit of before: sorted, prior once, verified, then swapped in: `write_unit`)
            write_unit(pl.read_parquet(p), p + S.TMP_SUFFIX, verify=True)
            os.replace(p + S.TMP_SUFFIX, p)
            marks = S.file_marks(p)
            rewritten = True
        return "legal_idx" in cols, S.PRIOR_META in marks or ("prior" not in cols and "pi" not in cols), rewritten

    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(settle, full))
    policy = all(g[0] for g in got)
    shared = [g[1] for g in got]
    rewritten = sum(g[2] for g in got)
    if policy and any(shared) and not all(shared):  # (the minority without prior gets it back: one schema across the units)

        def restore(p: str) -> None:
            df = expand_prior(scan_policy_bearing(p)).collect()  # (prior = pi, after pi; the unit stays sorted)
            tmp = p + S.TMP_SUFFIX
            df.write_parquet(tmp, compression="zstd", compression_level=S.OBS_LEVEL, row_group_size=S.OBS_ROW_GROUP, metadata={S.SORTED_META: "1"})
            if not pl.read_parquet(tmp).equals(df):
                os.remove(tmp)
                raise ValueError(f"{p}: the unit read back differs from the frame written (prior restored; not replaced)")
            os.replace(tmp, p)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(restore, [p for p, s in zip(full, shared) if s]))
        rewritten += sum(shared)
        shared = [False] * len(full)
    return {"policy": policy, "prior_shared": policy and all(shared), "rewritten": rewritten}


def units_hold_policy(out: str, paths: list[str], dec: pl.DataFrame) -> bool:
    """Whether the obs units ``paths`` hold exactly the decisions ``dec``'s keys, each once, with the policy columns: the
    units are then the policy's store (``files.policy_in_obs``, `schema`'s "The compact layout")."""
    if not paths:
        return False
    if any("legal_idx" not in pl.read_parquet_schema(os.path.join(out, p)) for p in paths):
        return False
    keys = pl.concat([pl.read_parquet(os.path.join(out, p), columns=["game", "t"]) for p in paths]).sort(["game", "t"])
    return keys.height == dec.height and keys.equals(dec.select("game", "t"))


def finalize_set(out: str, *, level: int = S.FILE_LEVEL, workers: int = 8) -> dict:
    """Finalizes a set written by `TraceWriter` (module docs): the compact layout's files, ``games.parquet``, the
    manifest (``finalized`` True, ``format`` `schema.FORMAT`, ``counts``, ``files``); ``parts/`` removed. Idempotent on a
    finalized set. ``level`` zstd's for the decisions, policy, search, games and bases files."""
    m = S.read_manifest(out)
    if m.get("finalized"):
        return m
    parts = os.path.join(out, PARTS)
    # The obs parts first (a rerun after a crash finds them wherever they are).
    for p in sorted(glob.glob(os.path.join(parts, "obs-*.parquet"))):
        os.replace(p, os.path.join(out, os.path.basename(p)))
    dec, games, pol, bases, search = assemble(out, m)
    for p in (glob.glob(os.path.join(out, "decisions-*.parquet")) + glob.glob(os.path.join(out, "policy-*.parquet"))
              + glob.glob(os.path.join(out, "search-*.parquet")) + [os.path.join(out, f) for f in (S.DECISIONS_FILE, S.POLICY_FILE, S.SEARCH_FILE)]):
        if os.path.exists(p):
            os.remove(p)  # (a crashed finalize's files)
    files: dict = {"decisions": [{"path": S.DECISIONS_FILE, "rows": dec.height}], "games": "games.parquet"}
    if bases.height:
        bases.write_parquet(os.path.join(out, "bases.parquet"), compression="zstd", compression_level=level)
        files["bases"] = "bases.parquet"
    dec.write_parquet(os.path.join(out, S.DECISIONS_FILE), compression="zstd", compression_level=level, row_group_size=S.FILE_ROW_GROUP)
    if search is not None:
        search.write_parquet(os.path.join(out, S.SEARCH_FILE), compression="zstd", compression_level=level, row_group_size=S.FILE_ROW_GROUP)
        files["search"] = [{"path": S.SEARCH_FILE, "rows": search.height}]
    games.write_parquet(os.path.join(out, "games.parquet"), compression="zstd", compression_level=level)
    obs = m.get("files", {}).get("obs")
    unit_paths = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(out, "obs-*.parquet")))]
    if obs is not None:
        obs["paths"] = unit_paths
        settled = settle_units(out, unit_paths, workers=workers)
        obs["sorted"] = True
        obs["level"] = S.OBS_LEVEL
        if obs["paths"]:  # (the flag off the units themselves: a writer killed before it wrote the manifest)
            obs["policy"] = settled["policy"]
        obs["prior_shared"] = settled["prior_shared"]
        files["obs"] = obs
    if pol is not None:
        if obs is not None and obs.get("policy") and units_hold_policy(out, unit_paths, dec):
            files["policy_in_obs"] = True  # (the units are the policy's store: no policy file)
        else:
            files["policy"] = [{"path": S.POLICY_FILE, "rows": pol.height}]
            files["policy_prior_shared"] = write_policy_file(pol, os.path.join(out, S.POLICY_FILE), level=level)
    files["decisions_columns"] = {c: str(dt) for c, dt in zip(dec.columns, dec.dtypes)}
    m["files"] = files
    m["format"] = S.FORMAT
    m["counts"] = {"games": games.height, "complete": int(games["complete"].sum()), "rows_whole": int(games["rows_whole"].sum()),
                   "engine_errors": int(games["engine_error"].sum()), "truncated": int(games["truncated"].sum()),
                   "decisions": dec.height, "rows_complete": int(dec["complete"].sum()),
                   **({"search_roots": search.height} if search is not None else {})}
    m["finalized"] = True
    m["finished"] = S.utc_now()
    S.write_manifest(out, m)
    shutil.rmtree(parts, ignore_errors=True)
    return m
