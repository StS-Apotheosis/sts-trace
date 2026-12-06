"""The trace command line's reading commands (`python -m sts_trace` ``info``, ``validate``, ``game``, ``sql`` and
``transcript``; the command line's module docs list their arguments), registered by `add_read_commands`. They read a set
and never write one. This module imports nothing but the format's own `schema` and `reader` (`transcript` lazily, as the
command runs), numpy, polars and the standard library, so a reader alone carries it."""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

import polars as pl

from . import schema
from .reader import Trace, validate


def cmd_info(a) -> int:
    for d in a.dirs:
        m = schema.read_manifest(d)
        ck = m.get("checkpoint") or {}
        print(f"{d}: {m['format']} trace {m['trace_id'][:8]} of production {m.get('production_id')}; finalized {m.get('finalized')}")
        print(f"  producer {(m.get('producer') or {}).get('name')}; engine {str((m.get('engine') or {}).get('commit'))[:12]} "
              f"schema {(m.get('engine') or {}).get('schema_hash')}; checkpoint {ck.get('path')} step {ck.get('global_step')}; "
              f"policy {(m.get('policy') or {}).get('mode')}")
        print(f"  counts {json.dumps(m.get('counts'))}")
        files = m.get("files") or {}
        for kind in ("decisions", "policy", "search"):
            if kind in files:
                print(f"  {kind}: {len(files[kind])} files, {sum(f['rows'] for f in files[kind])} rows")
        if files.get("policy_in_obs"):
            print("  policy: in the obs units (no policy file)")
        if "obs" in files:
            o = files["obs"]
            print(f"  obs: {len(o.get('paths', []))} files, tables {list(o.get('tables', {}))}; sorted {o.get('sorted')}, policy {o.get('policy')}, "
                  f"prior once {o.get('prior_shared')}")
    return 0


def cmd_validate(a) -> int:
    rc = 0
    for d in a.dirs:
        problems = validate(d)
        print(f"{d}: {'ok' if not problems else str(len(problems)) + ' problems'}")
        for p in problems:
            print("  " + p)
        rc |= int(bool(problems))
    return rc


def cmd_game(a) -> int:
    tr = Trace(a.dir)
    g = tr.game(int(a.game), policy=a.policy)
    rec = dict(g["record"])
    acts = rec.pop("actions", None)
    print(json.dumps(rec, default=str))
    print(f"actions ({len(acts or [])}): {acts}")
    with pl.Config(tbl_rows=a.rows, tbl_cols=-1, tbl_width_chars=200):
        print(g["decisions"])
        if g["policy"] is not None:
            print(g["policy"])
    return 0


def sql_views(d: str) -> list[str]:
    """duckdb statements creating the views ``games``, ``decisions``, ``policy`` and ``obs`` over the set ``d`` (a set
    not yet finalized: its ``parts/`` in write order, without the finalize's columns). A finalized set's files come from
    its manifest (both layouts); a file that stores ``prior`` once (`schema.PRIOR_META`) shows ``pi`` as ``prior`` too, and
    under ``files.policy_in_obs`` the ``policy`` view reads the units' policy columns."""
    from .reader import files

    m = schema.read_manifest(d)
    q = lambda p: "'" + p.replace("'", "''") + "'"  # noqa: E731
    lst = lambda ps: "[" + ", ".join(q(p) for p in ps) + "]"  # noqa: E731
    if not m.get("finalized"):
        base = os.path.join(d, "parts")
        out = [f"create view games as select * from read_parquet({q(os.path.join(base, 'games-*.parquet'))})"]
        for kind in ("decisions", "policy", "search", "obs"):
            if glob.glob(os.path.join(base, kind + "-*.parquet")):
                out.append(f"create view {kind} as select * from read_parquet({q(os.path.join(base, kind + '-*.parquet'))}, union_by_name = true)")
        return out
    out = [f"create view games as select * from read_parquet({q(os.path.join(d, (m.get('files') or {}).get('games', 'games.parquet')))})"]

    def policy_cols(paths: list[str], prefix: str = "") -> str:
        cols = [c for c in pl.read_parquet_schema(paths[0])]
        shared = schema.file_marks(paths[0]).get(schema.PRIOR_META) == "pi"
        sel = []
        for c in cols:
            sel.append(prefix + c)
            if c == "pi" and shared and "prior" not in cols:
                sel.append("pi as prior")
        return ", ".join(sel)

    dec = files(d, "decisions", m)
    if dec:
        out.append(f"create view decisions as select * from read_parquet({lst(dec)})")
    pol, units = files(d, "policy", m), files(d, "obs", m)
    if pol:
        out.append(f"create view policy as select {policy_cols(pol)} from read_parquet({lst(pol)})")
    elif (m.get("files") or {}).get("policy_in_obs") and units:
        want = [c for c in schema.POLICY if c in pl.read_parquet_schema(units[0])]
        sel = ", ".join(want) + (", pi as prior" if "prior" not in want else "") + (", null::float[] as q" if "q" not in want else "")
        out.append(f"create view policy as select {sel} from read_parquet({lst(units)}, union_by_name = true)")
    srch = files(d, "search", m)
    if srch:
        out.append(f"create view search as select * from read_parquet({lst(srch)})")
    if units:
        out.append(f"create view obs as select {policy_cols(units)} from read_parquet({lst(units)}, union_by_name = true)")
    return out


def cmd_sql(a) -> int:
    exe = shutil.which("duckdb")
    if exe is None:
        print("duckdb is not on PATH (the CLI: https://duckdb.org/docs/installation)", file=sys.stderr)
        return 2
    stmts = sql_views(a.dir) + [a.query]
    return subprocess.run([exe, "-c", "; ".join(stmts)]).returncode


def cmd_transcript(a) -> int:
    from . import transcript as T

    try:
        text = T.transcript(a.dirs, game=a.game, seed=a.seed, acts=T.parse_acts(a.acts), floors=T.parse_floors(a.floors),
                            scenarios=a.scenarios, title=a.title, width=a.width, values=a.values)
    except (LookupError, ValueError) as e:
        print(f"transcript: {e}", file=sys.stderr)
        return 2
    sys.stdout.write(text)
    return 0


def add_read_commands(sub) -> None:
    """Registers ``info``, ``validate``, ``game``, ``sql`` and ``transcript`` on ``sub`` (an argparse subparsers object)."""
    s = sub.add_parser("info"); s.add_argument("dirs", nargs="+"); s.set_defaults(f=cmd_info)
    s = sub.add_parser("validate"); s.add_argument("dirs", nargs="+"); s.set_defaults(f=cmd_validate)
    s = sub.add_parser("game"); s.add_argument("dir"); s.add_argument("game"); s.add_argument("--policy", action="store_true")
    s.add_argument("--rows", type=int, default=40); s.set_defaults(f=cmd_game)
    s = sub.add_parser("sql"); s.add_argument("dir"); s.add_argument("query"); s.set_defaults(f=cmd_sql)
    s = sub.add_parser("transcript", help="one game as a floor-by-floor table (transcript.py's module docs)")
    s.add_argument("dirs", nargs="+", help="trace sets (a production's parts) or directories of them")
    who = s.add_mutually_exclusive_group(required=True)
    who.add_argument("--game", type=int, help="the game's key"); who.add_argument("--seed", type=int, help="the natural game of this seed")
    s.add_argument("--acts", default=None, help="the acts shown, e.g. 2 or 2,3 (default all)")
    s.add_argument("--floors", default=None, help="the floors shown, e.g. 17-33 (inclusive; default all)")
    s.add_argument("--scenarios", default=None, help="the scenarios file on this machine (default: the manifest's, where it exists)")
    s.add_argument("--title", default=None, help="a line above the table"); s.add_argument("--width", type=int, default=160)
    s.add_argument("--values", action="store_true", help="a column W: the critic's value at each floor's first decision out of combat")
    s.set_defaults(f=cmd_transcript)
