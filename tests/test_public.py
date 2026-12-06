"""The package against the installed engine: a few random games played and written as a set (guide 00's
`play_random_games`), read back, validated, replayed exactly (and a changed action caught), and the command line run
on the set. Seconds on a laptop."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import sts_trace
from sts_trace import Trace, schema, validate
from sts_trace.__main__ import main as cli
from sts_trace.cli_read import sql_views
from sts_trace.replay import STATUS_NAMES, replay

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("schema", "reader", "writer", "loader", "replay", "narrate", "transcript", "cli_read", "_summary", "__main__",
           "datasets", "describe")


def example():
    spec = importlib.util.spec_from_file_location("first_look", ROOT / "guides" / "00_first_look.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def a_set(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("trace") / "set")
    example().play_random_games(out, games=3, seed=1)
    return out


def test_every_module_imports():
    for name in MODULES:
        importlib.import_module(f"sts_trace.{name}")
    assert all(hasattr(sts_trace, name) for name in sts_trace.__all__)


def test_the_set_reads_back(a_set):
    tr = Trace(a_set)
    g = tr.games
    assert g.height == 3 and g["complete"].all()
    assert tr.manifest["format"] == schema.FORMAT and tr.manifest["finalized"]
    dec, pol = tr.decisions(), tr.policy()
    assert dec.height == int(g["n"].sum()) == pol.height
    assert (dec["t"] == pol["t"]).all() and (dec["game"] == pol["game"]).all()
    # The policy: the legal actions, the action taken among them, log-probabilities summing to 1 (the uniform player's).
    assert (pol["legal_idx"].list.len() == dec["legal"].cast(pl.UInt32)).all()
    taken = [int(a) in set(idx) for a, idx in zip(dec["action"].to_list(), pol["legal_idx"].to_list())]
    assert all(taken)
    mass = np.array([np.exp(np.asarray(p, dtype=np.float64)).sum() for p in pol["pi"].to_list()])
    assert np.allclose(mass, 1.0, atol=1e-5)
    # The action log of each game is its decisions' actions in order.
    for rec in g.iter_rows(named=True):
        d = dec.filter(pl.col("game") == rec["game"]).sort("t")
        assert d["action"].to_list() == rec["actions"]


def test_validate_and_replay(a_set):
    assert validate(a_set) == []
    tr = Trace(a_set)
    rep = replay(tr, tables=("cards",))
    assert [STATUS_NAMES[int(s)] for s in rep.status] == ["OK"] * 3
    assert len(rep.t) == tr.decisions().height and rep.tables["cards"].shape[0] == len(rep.t)


def test_a_changed_action_is_caught(a_set, tmp_path):
    out = tmp_path / "changed"
    shutil.copytree(a_set, out)
    tr = Trace(str(out))
    dec, pol = tr.decisions(), tr.policy()
    # The first decision with another legal action: the log says that one instead.
    i = next(i for i, idx in enumerate(pol["legal_idx"].to_list()) if len(idx) > 1)
    other = next(a for a in pol["legal_idx"][i] if a != dec["action"][i])
    key, t = dec["game"][i], int(dec["t"][i])
    games = pl.read_parquet(out / "games.parquet")
    games = games.with_columns(pl.when(pl.col("game") == key)
                               .then(pl.col("actions").list.eval(pl.when(pl.int_range(pl.len()) == t)
                                                                 .then(pl.lit(other, pl.Int16)).otherwise(pl.element())))
                               .otherwise(pl.col("actions")).alias("actions"))
    games.write_parquet(out / "games.parquet")
    assert any("action" in p for p in validate(str(out)))
    with pytest.raises(ValueError, match=f"game {key}"):
        replay(Trace(str(out)), games=[int(key)])


def test_command_line(a_set, capsys):
    key = int(Trace(a_set).games["game"][0])
    assert cli(["info", a_set]) == 0
    assert "finalized True" in capsys.readouterr().out
    assert cli(["validate", a_set]) == 0
    assert "ok" in capsys.readouterr().out
    assert cli(["game", a_set, str(key), "--policy", "--rows", "5"]) == 0
    text = capsys.readouterr().out
    assert f'"game": {key}' in text and "legal_idx" in text
    assert cli(["transcript", a_set, "--game", str(key)]) == 0
    text = capsys.readouterr().out
    assert "A20" in text and "Floor" in text and ("Died" in text or "Victory" in text)


def test_sql(a_set):
    if shutil.which("duckdb") is None:
        pytest.skip("duckdb is not on PATH")
    stmts = sql_views(a_set) + ["select count(distinct game) as games from decisions"]
    res = subprocess.run(["duckdb", "-csv", "-c", "; ".join(stmts)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip().splitlines() == ["games", "3"]


def test_the_example_runs(tmp_path, capsys):
    assert example().main(["--games", "2", "--out", str(tmp_path / "set")]) == 0
    text = capsys.readouterr().out
    assert "== The set (valid) ==" in text and "replayed: OK" in text and "== Its transcript ==" in text
