"""The trace reader: `Trace` opens one set or several (the parts of a production, or sets to compare), returns polars
frames (lazy or eager) and numpy views, fetches one game, and checks what a merge must check (`sts_trace.schema`'s
module docs). `validate` checks a set against the format. Numpy and polars only (the Mac runs it)::

    tr = Trace("runs/traces/refit_ry/p0")               # or Trace(["p0", "p1", ...])
    tr.games                                            # a DataFrame: one row per game (+ ``trace``: the set's index)
    d = tr.decisions(["game", "t", "floor", "W", "R"])   # the complete games' rows, eager
    g = tr.game(tr.games["game"][0])                     # {"record", "decisions", "policy"}
    dense = Trace.dense(tr.policy(), A)                  # the sparse policy as [n, A] log-probabilities (-inf elsewhere)
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np
import polars as pl

from . import schema as S
from .writer import PARTS, _empty, _with_all, assemble, expand_prior, merge_bases, scan_policy_bearing


def _get(m: dict, path: str):
    for k in path.split("."):
        m = (m or {}).get(k)
    return m


def files(path: str, kind: str, manifest: dict | None = None) -> list[str]:
    """The absolute paths of a finalized set's ``kind`` files (``decisions``, ``policy``, ``search``, ``obs``) as its
    manifest names them: one file each in the compact layout, ``NNNNN`` chunks in a set of before (`schema`'s module docs).
    Readers outside the library take their files from here, never from a glob (a glob of ``decisions-*`` finds nothing in
    a compact set). ``policy`` is empty under ``files.policy_in_obs`` (`Trace.policy` reads the units then)."""
    m = S.read_manifest(path) if manifest is None else manifest
    f = m.get("files") or {}
    if kind == "obs":
        return [os.path.join(path, x) for x in (f.get("obs") or {}).get("paths", [])]
    return [os.path.join(path, x["path"]) for x in f.get(kind, [])]


expand_prior, scan_policy_bearing = expand_prior, scan_policy_bearing  # (the writer's: re-exported for the readers of this module)


class Trace:
    """One trace set or several (module docs). ``paths``: a directory or a list; each must be a `schema.FORMAT` set.
    The sets must agree on ``engine.schema_hash``, ``checkpoint.sha256`` and ``reward`` where both know them (the
    merge of one checkpoint's parts; ``strict=False`` checks the schema hash alone: a read across checkpoints, say for
    a paired comparison by ``game``); a ``game`` seen twice within one ``production_id`` is refused. A set not yet
    finalized is assembled in memory (`writer.assemble`)."""

    STRICT_KEYS = ("engine.schema_hash", "checkpoint.sha256", "reward")

    def __init__(self, paths, *, strict: bool = True):
        self.paths = [str(paths)] if isinstance(paths, (str, os.PathLike)) else [str(p) for p in paths]
        if not self.paths:
            raise ValueError("no trace set")
        self.manifests = [S.read_manifest(p) for p in self.paths]
        self.manifest = self.manifests[0]
        self._mem: dict[int, tuple] = {}
        self._games: pl.DataFrame | None = None
        self._check_agree(strict)
        self._check_duplicates()

    # ---- checks
    def _check_agree(self, strict: bool) -> None:
        for key in self.STRICT_KEYS if strict else self.STRICT_KEYS[:1]:
            vals = {json.dumps(_get(m, key), sort_keys=True) for m in self.manifests if _get(m, key) is not None}
            if len(vals) > 1:
                raise ValueError(f"the sets disagree on {key}: {sorted(vals)} (strict=False reads across checkpoints)")

    def _check_duplicates(self) -> None:
        g = self.games
        if g.height == 0:
            return
        prod = pl.Series("production", [m.get("production_id") or m["trace_id"] for m in self.manifests])
        d = g.with_columns(prod.gather(g["trace"].cast(pl.Int64)).alias("production"))
        dup = d.group_by(["production", "game"]).len().filter(pl.col("len") > 1)
        if dup.height:
            ex = dup.head(5).to_dicts()
            raise ValueError(f"{dup.height} games appear twice within a production (merging the same games?): {ex}")

    # ---- files and frames
    def _files(self, i: int, kind: str) -> list[str]:
        m, p = self.manifests[i], self.paths[i]
        if kind == "obs":
            named = [os.path.join(p, x) for x in (m.get("files", {}).get("obs") or {}).get("paths", [])]
            return named or sorted(glob.glob(os.path.join(p, PARTS, "obs-*.parquet")) + glob.glob(os.path.join(p, "obs-*.parquet")))
        return [os.path.join(p, x["path"]) for x in m.get("files", {}).get(kind, [])]

    def _assembled(self, i: int) -> tuple:
        if i not in self._mem:
            self._mem[i] = assemble(self.paths[i], self.manifests[i])
        return self._mem[i]

    def _scan(self, i: int, kind: str) -> pl.LazyFrame | None:
        """A finalized set's ``kind`` rows as a scan of its files (None without any): the obs units with ``prior`` expanded
        under ``files.obs.prior_shared``; the policy from ``policy.parquet`` (``prior`` expanded under
        ``files.policy_prior_shared``) or, under ``files.policy_in_obs``, from the units' policy columns sorted by
        ``(game, t)`` (`schema`'s "The compact layout")."""
        f = self.manifests[i].get("files") or {}
        if kind == "policy" and not f.get("policy") and f.get("policy_in_obs"):
            units = self._files(i, "obs")
            if not units:
                return None
            lfs = [scan_policy_bearing(u) for u in units]
            lf = pl.concat([x.select([c for c in S.POLICY if c in x.collect_schema().names()]) for x in lfs], how="diagonal_relaxed")
            if "q" not in lf.collect_schema().names():  # (a greedy dump's units carry no q: null, as the policy file of before held it)
                lf = lf.with_columns(pl.lit(None, dtype=S.POLICY["q"]).alias("q"))
            return lf.select(list(S.POLICY)).sort(["game", "t"])
        paths = self._files(i, kind)
        if not paths:
            return None
        if kind in ("obs", "policy"):  # (each file says whether its prior is pi: the units of a running producer may differ)
            return pl.concat([scan_policy_bearing(p) for p in paths], how="diagonal_relaxed")
        return pl.scan_parquet(paths)

    def _lazy(self, kind: str) -> pl.LazyFrame | None:
        frames = []
        for i, m in enumerate(self.manifests):
            if kind == "obs" or m.get("finalized"):
                lf = self._scan(i, kind)
                if lf is None:
                    continue
            else:
                dec, games, pol, _, search = self._assembled(i)
                src = {"decisions": dec, "games": games, "policy": pol, "search": search}.get(kind)
                if src is None:
                    continue
                lf = src.lazy()
            frames.append(lf.with_columns(pl.lit(i).cast(pl.Int16).alias("trace")))
        if not frames:
            return None
        return pl.concat(frames, how="diagonal_relaxed")

    @property
    def games(self) -> pl.DataFrame:
        """One row per game over the sets (`schema.GAMES` plus ``trace``; a column a set was written before, such as
        ``spec``, is null there), eager and cached."""
        if self._games is None:
            frames = []
            for i, m in enumerate(self.manifests):
                if m.get("finalized"):
                    g = pl.read_parquet(os.path.join(self.paths[i], m["files"]["games"]))
                else:
                    g = self._assembled(i)[1]
                frames.append(_with_all(g, S.GAMES).with_columns(pl.lit(i).cast(pl.Int16).alias("trace")))
            self._games = pl.concat(frames, how="diagonal_relaxed")
        return self._games

    @property
    def bases(self) -> pl.DataFrame:
        """The bases of the sets' derived games (`schema.BASES`; ``bases.parquet``, or the parts' of a set not yet
        finalized), the sets' repeats of a base merged (one production's parts share their bases); empty without any."""
        frames = []
        for i, m in enumerate(self.manifests):
            if m.get("finalized"):
                f = m.get("files", {}).get("bases")
                if f:
                    frames.append(pl.read_parquet(os.path.join(self.paths[i], f)))
            else:
                frames.append(self._assembled(i)[3])
        return merge_bases(frames)

    def _complete_filter(self, lf: pl.LazyFrame, complete: bool | None, has_column: bool) -> pl.LazyFrame:
        if complete is None:
            return lf
        if has_column:
            return lf.filter(pl.col("complete") == complete)
        keys = self.games.filter(pl.col("complete") == complete).select("trace", "game").lazy()
        return lf.join(keys, on=["trace", "game"], how="semi", maintain_order="left")

    def decisions(self, columns=None, *, complete: bool | None = True, lazy: bool = False):
        """The decisions (`schema.DECISIONS` plus ``trace``): the complete games' rows by default; ``complete=False``
        the other games' rows; ``None`` every row. ``columns`` a subset (``game`` and ``t`` always included)."""
        lf = self._lazy("decisions")
        if lf is None:
            lf = _empty(S.DECISIONS).with_columns(pl.lit(0).cast(pl.Int16).alias("trace")).lazy()
        lf = self._complete_filter(lf, complete, True)
        if columns is not None:
            lf = lf.select(list(dict.fromkeys(["game", "t"] + list(columns))))
        return lf if lazy else lf.collect()

    def policy(self, *, complete: bool | None = True, lazy: bool = False):
        """The sparse policy rows (`schema.POLICY` plus ``trace``) of the same games as `decisions` with the same
        ``complete`` (so the two zip row for row); None when the sets hold no policy. The same frame whichever layout
        holds it (`schema`'s "The compact layout": ``policy.parquet``, or the units' policy columns sorted; ``prior``
        expanded from ``pi`` where a file stores it once)."""
        lf = self._lazy("policy")
        if lf is None:
            return None
        lf = self._complete_filter(lf, complete, False)
        return lf if lazy else lf.collect()

    def obs(self, *, lazy: bool = False):
        """The observation cache rows (``game``, ``t``, one binary column per table, the policy columns beside them under
        ``files.obs.policy``, ``prior`` expanded where a unit stores it once; every row, each unit sorted by ``(game, t)``
        under ``files.obs.sorted``, else in write order), None without one."""
        lf = self._lazy("obs")
        if lf is None:
            return None
        return lf if lazy else lf.collect()

    def search(self, *, complete: bool | None = True, lazy: bool = False):
        """The search's per-world values per root (`schema.SEARCH` plus ``trace``; the roots of the games `decisions`
        takes under the same ``complete``; sorted by ``(game, t)`` once finalized), None when the sets hold none.
        `search_arrays` gives a row's ``[options, worlds]`` array."""
        lf = self._lazy("search")
        if lf is None:
            return None
        lf = self._complete_filter(lf, complete, False)
        return lf if lazy else lf.collect()

    @staticmethod
    def search_arrays(search: pl.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per row of a `search` frame: ``(opt_idx, q_k)``, the options' action indices (int16 ``[n]``) and their
        per-world values (float32 ``[n, worlds]``; NaN where a line was not played), world ``w`` the same world across
        the row's options (the pairing a reader differences by)."""
        out = []
        for opts, q in zip(search["opt_idx"].to_list(), search["q_k"].to_list()):
            out.append((np.asarray(opts, dtype=np.int16), np.asarray(q, dtype=np.float32).reshape(len(opts), -1)))
        return out

    def game(self, game: int, *, policy: bool = True) -> dict:
        """One game: ``record`` (its games row as a dict), ``decisions`` (its rows, in time order) and ``policy`` (its
        sparse policy rows, or None)."""
        key = pl.lit(int(game), dtype=pl.UInt64)
        rec = self.games.filter(pl.col("game") == key)
        if rec.height == 0:
            raise KeyError(f"game {game} is not in the trace")
        if rec.height > 1:
            raise KeyError(f"game {game} is in {rec.height} sets: open one set")
        lf = self._lazy("decisions")
        dec = lf.filter(pl.col("game") == key).sort("t").collect() if lf is not None else _empty(S.DECISIONS)
        pol = None
        if policy:
            lp = self._lazy("policy")
            pol = lp.filter(pl.col("game") == key).sort("t").collect() if lp is not None else None
        return {"record": rec.to_dicts()[0], "decisions": dec, "policy": pol}

    # ---- helpers
    @staticmethod
    def dense(policy: pl.DataFrame, n_actions: int, column: str = "pi") -> np.ndarray:
        """``[n, A]`` float32 log-probabilities of a sparse policy frame's ``column``: its values at ``legal_idx``, -inf
        elsewhere (a NaN stays NaN; a null list, a row without a legal action, is all -inf)."""
        n = policy.height
        out = np.full((n, n_actions), -np.inf, dtype=np.float32)
        if n == 0:
            return out
        idx = policy["legal_idx"]
        lens = idx.list.len().fill_null(0).to_numpy().astype(np.int64)
        rows = np.repeat(np.arange(n), lens)
        cols = idx.explode().drop_nulls().to_numpy().astype(np.int64)
        vals = policy[column].explode().drop_nulls().to_numpy().astype(np.float32)
        if len(cols) != len(rows) or len(vals) != len(rows):
            raise ValueError("the policy's lists are ragged against legal_idx")
        out[rows, cols] = vals
        return out

    def obs_arrays(self, obs: pl.DataFrame, tables=None) -> dict[str, np.ndarray]:
        """The observation cache's binary columns of ``obs`` as numpy arrays ``[n, ...]`` in the env's dtypes and shapes
        (the manifest's ``files.obs.tables``; the sets share a schema)."""
        meta = next(((m.get("files", {}).get("obs") or {}).get("tables") for m in self.manifests
                     if (m.get("files", {}).get("obs") or {}).get("tables")), {}) or {}
        from .loader import table_array

        out = {}
        for name in tables or [c for c in obs.columns if c in meta]:
            spec = meta[name]
            out[name] = table_array(obs[name], spec["dtype"], spec["shape"])  # (a writer that strips trailing zeros is padded back)
        return out


def compact_problems(path: str, m: dict, has_policy: bool) -> list[str]:
    """`validate`'s checks of the compact layout's claims (`schema`'s "The compact layout"; empty for a set of before that
    claims none): a sorted unit is sorted and marked, ``files.obs.prior_shared`` matches the units' columns and marks (every
    unit the same), ``files.policy_in_obs`` names units with the policy and no policy file, ``files.policy_prior_shared``
    matches the policy file."""
    out: list[str] = []
    f = m.get("files") or {}
    obs = f.get("obs") or {}
    units = files(path, "obs", m)
    if units and obs.get("sorted"):
        for u in units:
            k = pl.read_parquet(u, columns=["game", "t"])
            g, t = k["game"].to_numpy(), k["t"].to_numpy()
            if not (np.lexsort((t, g)) == np.arange(len(g))).all():
                out.append(f"{os.path.basename(u)} is not sorted by (game, t) (files.obs.sorted)")
                break
    if units and obs.get("policy"):
        has_prior = [("prior" in pl.read_parquet_schema(u)) for u in units]
        marked = [S.file_marks(u).get(S.PRIOR_META) == "pi" for u in units]
        if obs.get("prior_shared"):
            if any(has_prior) or not all(marked):
                out.append("files.obs.prior_shared, but a unit holds a prior column or lacks the prior mark")
        elif "prior_shared" in obs and not all(has_prior):
            out.append("a unit lacks its prior column (files.obs.prior_shared false)")
        # (a manifest without the key claims nothing: a set mid-compaction may hold marked units under the manifest of before)
    if f.get("policy_in_obs"):
        if f.get("policy") or not has_policy:
            out.append("files.policy_in_obs beside a policy file, or without units holding the policy")
        if not (units and obs.get("policy")):
            out.append("files.policy_in_obs, but the units hold no policy")
    for p in files(path, "policy", m):
        shared = S.file_marks(p).get(S.PRIOR_META) == "pi"
        if bool(f.get("policy_prior_shared")) != shared or shared == ("prior" in pl.read_parquet_schema(p)):
            out.append(f"{os.path.basename(p)}: its prior column and mark disagree with files.policy_prior_shared")
    return out


def validate(path: str) -> list[str]:
    """The problems of a set against the format (empty: valid): the manifest's keys and format, the files, the sort and
    unique ``(game, t)``, whole-game files, ``games``' ``first_row``/``n``/``actions``/``complete``/``rows_whole``
    against the rows (``actions``: a natural game's log is its rows' actions; a derived game's and a natural row-subset
    game's, `schema.row_subset`, hold each row's action at ``t - base_t``, ``base_t`` 0 for the natural one) and the
    decisions' ``complete`` against the games', the id rule (`schema.game_id`, the ``spec``
    column included), the row classes recomputed, ``G`` NaN at incomplete games, the policy's rows, lists and the action's
    legality, duplicate games, the obs keys, the bases (unique, each log reaching its worlds' ``base_t``), the compact
    layout's claims (`compact_problems`)."""
    problems: list[str] = []
    try:
        m = S.read_manifest(path)
    except (OSError, ValueError) as e:
        return [str(e)]
    for k in S.MANIFEST_KEYS:
        if k not in m:
            problems.append(f"manifest lacks {k!r}")
    if not m.get("finalized"):
        problems.append("not finalized (parts/ in write order; sts_trace finalize)")
        return problems
    files = m.get("files", {})
    for kind in ("decisions", "policy", "search"):
        for f in files.get(kind, []):
            if not os.path.exists(os.path.join(path, f["path"])):
                problems.append(f"missing {f['path']}")
    if not os.path.exists(os.path.join(path, files.get("games", "games.parquet"))):
        problems.append("missing games.parquet")
    if files.get("bases") and not os.path.exists(os.path.join(path, files["bases"])):
        problems.append(f"missing {files['bases']}")
    if problems:
        return problems
    try:
        tr = Trace(path)
    except ValueError as e:
        return [str(e)]
    games = tr.games
    dec = tr.decisions(complete=None)
    for c in S.DECISIONS_REQUIRED:
        if c not in dec.columns:
            problems.append(f"decisions lack {c!r}")
    for c in S.GAMES_REQUIRED + ("n", "rows", "first_row", "complete", "rows_whole", "actions", "group"):
        if c not in games.columns:
            problems.append(f"games lack {c!r}")
    if problems:
        return problems
    g, t = dec["game"].to_numpy(), dec["t"].to_numpy()
    order = np.lexsort((t, g))
    if not (order == np.arange(len(order))).all():
        problems.append("decisions are not sorted by (game, t)")
    dup = int(((g[1:] == g[:-1]) & (t[1:] == t[:-1])).sum())
    if dup:
        problems.append(f"{dup} duplicate (game, t) rows")
    seen: set = set()
    for f in files["decisions"]:
        gs = set(pl.read_parquet(os.path.join(path, f["path"]), columns=["game"])["game"].unique().to_list())
        if seen & gs:
            problems.append(f"{f['path']} shares games with an earlier file")
        seen |= gs
    if games["game"].n_unique() != games.height:
        problems.append("duplicate games in games.parquet")
    # the id rule
    gk = games["game"].to_numpy()
    natural = games["base_game"].is_null().to_numpy() & (games["rep"].fill_null(0).to_numpy() == 0)
    seed = games["seed"].to_numpy()
    if games["seed"].null_count():
        problems.append(f"{games['seed'].null_count()} games without a seed")
    else:
        mismatch = games["seed_mismatch"].fill_null(False).to_numpy()
        want = np.where(mismatch, games["want_seed"].fill_null(0).to_numpy().astype(np.uint64), seed)
        bad_nat = natural & (gk != want)  # (a seed_mismatch game's key is the seed its set named: schema's "Game ids")
        if bad_nat.any():
            problems.append(f"{int(bad_nat.sum())} natural games whose game is not their seed")
        if (~natural).any():
            d = games.filter(~pl.Series(natural))
            want = S.game_id(d["seed"].to_numpy(), d["rep"].fill_null(0).to_numpy(), d["variant"].fill_null(0).to_numpy(),
                             d["world"].fill_null(0).to_numpy(), d["det_seed"].fill_null(0).to_numpy(), derived=True,
                             spec=d["spec"].fill_null(0).to_numpy())
            bad = int((want != d["game"].to_numpy()).sum())
            if bad:
                problems.append(f"{bad} derived games whose game is not the hash of their lineage")
    # the bases
    try:
        bases = tr.bases
    except ValueError as e:
        problems.append(str(e))
        bases = None
    if bases is not None and bases.height:
        if bases["game"].n_unique() != bases.height:
            problems.append("duplicate bases in bases.parquet")
        deep = games.filter(pl.col("base_game").is_not_null()).group_by("base_game").agg(pl.col("base_t").max().alias("deep"))
        short = bases.join(deep, left_on="game", right_on="base_game", how="inner").filter(
            pl.col("actions").list.len() < pl.col("deep"))
        if short.height:
            problems.append(f"{short.height} bases whose log ends before their worlds' base_t, the first {short['game'].head(3).to_list()}")
    # first_row / n / actions / complete / rows_whole against the rows
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]]) if len(g) else np.zeros(0, dtype=np.int64)
    counts = np.diff(np.r_[starts, len(g)])
    by = dict(zip(g[starts].tolist(), zip(starts.tolist(), counts.tolist())))
    actions = dec["action"].to_numpy()
    dec_complete = dec["complete"].to_numpy()
    r_given = dec["R"].is_not_null().to_numpy() if "R" in dec.columns else np.zeros(len(g), bool)
    G = dec["G"].to_numpy() if "G" in dec.columns else None
    t_all = t
    for rec in games.select("game", "first_row", "n", "rows", "complete", "rows_whole", "terminated", "engine_error", "decisions", "actions",
                            "base_t", S.row_subset().alias("subset")).to_dicts():
        fr, n = by.get(rec["game"], (None, 0))
        if rec["first_row"] != fr:
            problems.append(f"game {rec['game']}: first_row {rec['first_row']} but its rows start at {fr}")
        if rec["rows"] != n:
            problems.append(f"game {rec['game']}: rows {rec['rows']} but {n} rows are present")
        known = fr is not None and rec["n"] is not None and n == rec["n"]
        whole = known and (rec["decisions"] is None or rec["decisions"] == rec["n"])
        if bool(rec["rows_whole"]) != bool(whole):
            problems.append(f"game {rec['game']}: rows_whole {rec['rows_whole']} but the rows say {whole}")
        explicit = fr is not None and bool(r_given[fr:fr + n].all())
        want = (known and rec["terminated"] and not rec["engine_error"]
                and (rec["decisions"] is None or rec["decisions"] == rec["n"] or explicit))
        if bool(rec["complete"]) != bool(want):
            problems.append(f"game {rec['game']}: complete {rec['complete']} but the rows say {want}")
        if fr is not None:
            acts = None if rec["actions"] is None else list(rec["actions"])
            if rec["base_t"] is None and not rec["subset"]:  # a natural game: the log is its rows' actions
                ok_acts = acts is not None and acts == actions[fr:fr + n].tolist()
            else:  # a derived game: the log from base_t, its rows a subset (actions[t - base_t] at each row present); a
                # natural row-subset game (`schema.row_subset`): the producer's full log from t 0, likewise
                off = t_all[fr:fr + n] - (rec["base_t"] or 0)
                ok_acts = (acts is not None and off.min() >= 0 and off.max() < len(acts)
                           and all(acts[int(o)] == int(a) for o, a in zip(off, actions[fr:fr + n])))
            if not ok_acts:
                problems.append(f"game {rec['game']}: actions differ from its rows' actions")
            if not (dec_complete[fr:fr + n] == bool(rec["complete"])).all():
                problems.append(f"game {rec['game']}: decisions.complete differs from the game's")
            if G is not None and not (rec["complete"] and whole) and np.isfinite(G[fr:fr + n]).any():
                problems.append(f"game {rec['game']}: a finite G on a game whose returns are not whole")
        if len(problems) > 20:
            problems.append("...")
            break
    codes = S.macro_codes(m["enums"]["decision_kind"], m["rows"]["macro_kinds"])
    ic, ma, x0 = S.row_classes(g, t, dec["turn"].to_numpy(), dec["kind"].to_numpy(), codes)
    for name, v in (("in_combat", ic), ("macro", ma), ("x0", x0)):
        if not (dec[name].to_numpy() == v).all():
            problems.append(f"{name} disagrees with its definition on {int((dec[name].to_numpy() != v).sum())} rows")
    pol = tr.policy(complete=None)
    if pol is not None:
        if pol.height != dec.height or not (pol["game"].to_numpy() == g).all() or not (pol["t"].to_numpy() == t).all():
            problems.append("policy rows do not match the decisions")
        else:
            lens = pol["legal_idx"].list.len().fill_null(0).to_numpy()
            if "legal" in dec.columns and dec["legal"].null_count() < dec.height:
                legal = dec["legal"].fill_null(-1).to_numpy()
                if not ((lens == legal) | (legal < 0)).all():
                    problems.append("legal_idx lengths disagree with legal")
            if not (pol["legal_idx"].list.sort() == pol["legal_idx"]).fill_null(True).all():
                problems.append("legal_idx not ascending")
            if not pol["legal_idx"].list.contains(dec["action"]).fill_null(False).all():
                problems.append("an action taken is not among its legal_idx")
    obs = tr.obs(lazy=True)
    if obs is not None:
        keys = obs.select("game", "t").collect()
        missing = keys.join(dec.select("game", "t"), on=["game", "t"], how="anti").height
        if missing:
            problems.append(f"{missing} obs rows have no decision")
    problems += compact_problems(path, m, pol is not None)
    search = tr.search(complete=None)
    if search is not None and search.height:
        sg, st = search["game"].to_numpy(), search["t"].to_numpy()
        if not (np.lexsort((st, sg)) == np.arange(len(sg))).all():
            problems.append("search rows are not sorted by (game, t)")
        if ((sg[1:] == sg[:-1]) & (st[1:] == st[:-1])).any():
            problems.append("a (game, t) has two search rows")
        # each root's row of the decisions (and policy), by (game, t)
        joined = search.join(pl.DataFrame({"game": g, "t": t, "row": np.arange(len(g), dtype=np.int64)}), on=["game", "t"], how="left")
        if joined["row"].null_count():
            problems.append(f"{joined['row'].null_count()} search rows have no decision")
        else:
            seen: set = set()
            for f in files.get("search", []):
                gs = set(pl.read_parquet(os.path.join(path, f["path"]), columns=["game"])["game"].unique().to_list())
                if seen & gs:
                    problems.append(f"{f['path']} shares games with an earlier file")
                seen |= gs
            n_opt = joined["opt_idx"].list.len().fill_null(0).to_numpy()
            if (n_opt == 0).any():
                problems.append(f"{int((n_opt == 0).sum())} search rows without options")
            if not (joined["opt_idx"].list.sort() == joined["opt_idx"]).fill_null(True).all():
                problems.append("opt_idx not ascending")
            inner = joined.select(pl.col("q_k").list.eval(pl.element().list.len()).alias("lens"), pl.col("worlds"), pl.col("q_k").list.len().alias("n"))
            if not (inner["n"].to_numpy() == n_opt).all():
                problems.append("q_k lists do not match opt_idx")
            if not inner.select((pl.col("lens").list.min() == pl.col("worlds")) & (pl.col("lens").list.max() == pl.col("worlds")))[
                    "lens"].fill_null(True).all():
                problems.append("a q_k inner list's length is not the root's worlds")
            if pol is not None:
                legal = pol["legal_idx"].gather(joined["row"])
                outside = 0
                for lg, op in zip(legal.to_list(), joined["opt_idx"].to_list()):
                    if not set(op) <= set(lg or ()):
                        outside += 1
                if outside:
                    problems.append(f"{outside} search rows with an option outside the decision's legal_idx")
    return problems
