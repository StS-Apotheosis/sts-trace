"""Training units from a trace set's obs files (`sts_trace.schema`'s module docs: ``obs-NNNNN.parquet`` with the tables'
bytes and, under ``files.obs.policy``, the sparse policy): what a trainer's streaming reader needs, torch-free, so the
same code serves `sts_train.distill_train` and a test on the Mac. A unit is one obs file; `unit_keys` gives its rows'
``(game, t)`` (to place them in a set's decisions, sorted by game and t), `unit_arrays` the tables and the dense policy
of a subset of its rows; `unit_columns` the columns a unit answers for (a compact unit without a ``prior`` column whose
parquet metadata says ``prior`` is ``pi``, `schema.PRIOR_META`, answers for ``prior`` with ``pi``'s values: the file
alone says so, no manifest needed)::

    keys = unit_keys(path)                                           # game uint64 [n], t int32 [n]
    arrays = unit_arrays(path, ("scalars", "mask", "cards", "pi", "prior"), rows, spec, A)
    arrays["cards"]            # [len(rows), 96, 15] int16 as the ring holds it; "pi" [len(rows), A] float16, -inf elsewhere
"""

from __future__ import annotations

import numpy as np
import polars as pl

from . import schema as S

POLICY_NAMES = ("pi", "prior", "q")


def unit_keys(path: str) -> tuple[np.ndarray, np.ndarray]:
    """The rows' ``game`` and ``t`` of the obs file ``path``, in its order."""
    df = pl.read_parquet(path, columns=["game", "t"])
    return df["game"].to_numpy().astype(np.uint64), df["t"].to_numpy().astype(np.int32)


def unit_columns(path: str) -> frozenset[str]:
    """The columns the obs file ``path`` answers for: its own, plus ``prior`` when its metadata says ``prior`` is ``pi``
    (`schema.PRIOR_META`; the compact layout's shared prior)."""
    cols = set(pl.read_parquet_schema(path))
    if "prior" not in cols and "pi" in cols and S.file_marks(path).get(S.PRIOR_META) == "pi":
        cols.add("prior")
    return frozenset(cols)


def table_array(column: pl.Series, dtype: str, shape, rows: np.ndarray | None = None) -> np.ndarray:
    """A binary column's rows (all, or ``rows``) as ``[n, *shape]`` of ``dtype`` (a short row is zero-padded). Rows of
    the full width take polars' native path (the binary column cast to a list of bytes, then to a fixed-size array, then
    to numpy: ~4.7x the Python bytes path's speed on a 100k-row unit, measured 2026-10-21 on the Mac: 0.03 against
    0.14 s for 2,880-byte rows); a column with a short row falls back to the bytes path."""
    dt = np.dtype(dtype)
    width = int(np.prod(shape)) * dt.itemsize
    col = column if rows is None else column.gather(pl.Series(np.asarray(rows, dtype=np.int64)))
    n = col.len()
    if n == 0:
        return np.zeros((0, *shape), dtype=dt)
    lst = col.cast(pl.List(pl.UInt8))
    lens = lst.list.len()
    if lens.null_count() == 0 and (lens == width).all():
        buf = np.ascontiguousarray(lst.list.to_array(width).to_numpy())
    else:
        buf = np.zeros((n, width), dtype=np.uint8)
        for i, b in enumerate(col.to_list()):
            if b:
                buf[i, :len(b)] = np.frombuffer(b, dtype=np.uint8)
    return buf.view(dt).reshape((n, *shape))


def dense_policy(df: pl.DataFrame, column: str, n_actions: int, dtype=np.float16) -> np.ndarray:
    """``[n, A]`` log-probabilities (or q) of the sparse ``column`` at ``legal_idx``, -inf elsewhere (NaN stays NaN)."""
    n = df.height
    out = np.full((n, n_actions), -np.inf, dtype=dtype)
    if n == 0:
        return out
    idx = df["legal_idx"]
    lens = idx.list.len().fill_null(0).to_numpy().astype(np.int64)
    rows = np.repeat(np.arange(n), lens)
    cols = idx.explode().drop_nulls().to_numpy().astype(np.int64)
    vals = df[column].explode().drop_nulls().to_numpy()
    if len(cols) != len(rows) or len(vals) != len(rows):
        raise ValueError(f"{column}: ragged against legal_idx")
    out[rows, cols] = vals.astype(dtype)
    return out


def unit_arrays(path: str, names, rows: np.ndarray | None, tables: dict, n_actions: int) -> dict[str, np.ndarray]:
    """``names`` (observation tables and `POLICY_NAMES`) of the obs file ``path``'s rows ``rows`` (local indices; None:
    every row), the tables as ``[n, *shape]`` arrays of their dtypes (``tables``: the manifest's ``files.obs.tables``) and
    the policy columns dense ``[n, A]`` float16 (`dense_policy`; as the dump shards held them)."""
    names = list(names)
    want_tabs = [k for k in names if k not in POLICY_NAMES]
    want_pol = [k for k in names if k in POLICY_NAMES]
    have = set(pl.read_parquet_schema(path))
    # The compact layout's shared prior (`schema.PRIOR_META`): ``prior`` read from ``pi``; any other missing column refused.
    alias = {}
    if "prior" in want_pol and "prior" not in have:
        if "pi" in have and S.file_marks(path).get(S.PRIOR_META) == "pi":
            alias["prior"] = "pi"
        else:
            raise ValueError(f"{path} lacks the column 'prior' (and does not mark prior as pi: not a compact unit)")
    missing = [k for k in want_tabs + want_pol if k not in have and k not in alias]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}")
    cols = list(dict.fromkeys(want_tabs + (["legal_idx"] + [alias.get(k, k) for k in want_pol] if want_pol else [])))
    df = pl.read_parquet(path, columns=cols)
    if rows is not None:
        df = df[np.asarray(rows, dtype=np.int64)]
    out = {}
    for k in want_tabs:
        spec = tables[k]
        out[k] = table_array(df[k], spec["dtype"], spec["shape"])
    for k in want_pol:
        src = alias.get(k, k)
        out[k] = out[src].copy() if src in out else dense_policy(df, src, n_actions)
    return out
