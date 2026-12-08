"""The starter guides (``guides/``) on a small local set: 20 games of a random legal player (guide 00's
`play_random_games`), each guide's ``main`` run with ``--data`` and its output checked; guide 05 plays its own two
games; guide 06 (it needs torch, ``uv sync --group train``, and is skipped without it) trains for a few seconds on the
CPU, plays four runs, and plays its saved model again. The download path is checked with a fake downloader
(`sts_trace.datasets.fetch`'s patterns and skips), and `sts_trace.describe`'s split: the encounter names, the hidden
fields on hand-made canonical states, and the public state unchanged when the hidden state is resampled. Under a minute
on a laptop."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from sts_trace import Trace, datasets

ROOT = Path(__file__).resolve().parents[1]
GUIDES = sorted(p.name for p in (ROOT / "guides").glob("[0-9][0-9]_*.py"))


def guide(name: str):
    path = next((ROOT / "guides").glob(f"{name}_*.py"))
    spec = importlib.util.spec_from_file_location(f"guide_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def a_set(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("guides") / "set")
    guide("00").play_random_games(out, games=20, seed=2)
    return out


def has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


def test_every_guide_has_a_main_and_its_docs():
    assert [g[:2] for g in GUIDES] == ["00", "01", "02", "03", "04", "05", "06"]
    for name in GUIDES:
        if name.startswith("06") and not has_torch():  # (it imports torch: its docs and main read without importing)
            tree = ast.parse((ROOT / "guides" / name).read_text())
            assert "uv run guides/" + name in ast.get_docstring(tree), name
            assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body), name
            continue
        mod = guide(name[:2])
        assert callable(mod.main) and "uv run guides/" + name in mod.__doc__, name


def test_win_rates(a_set, capsys):
    assert guide("01").main(["--data", a_set]) == 0
    out = capsys.readouterr().out
    assert "20 games: won 0 (0.00%" in out and "Losses by act:" in out and "Encounters by deaths" in out
    assert "loss rate" in out and "Act 1" in out


def test_card_picks(a_set, capsys):
    assert guide("02").main(["--data", a_set, "--min-offered", "1"]) == 0
    out = capsys.readouterr().out
    assert "card rewards" in out and "skipped" in out and "Pick rates" in out


def test_state_and_actions(a_set, capsys):
    assert guide("03").main(["--data", a_set, "--seed", "1"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.strip()]
    assert len(lines) == 2
    combat, macro = lines
    for d in lines:
        assert set(d["state"]) == {"public", "nonpublic"}
        p = sum(x["p"] for x in d["actions"])
        assert abs(p - 1) < 1e-3 and all(x["label"] for x in d["actions"])
        hidden = d["state"]["nonpublic"]
        assert set(hidden["rng"]) >= {"cardRng", "shuffleRng", "monsterRng", "aiRng"} and hidden["seed"] > 0
    pub, hidden = combat["state"]["public"], combat["state"]["nonpublic"]
    assert pub["decision"] == "COMBAT_TURN" and pub["combat"]["monsters"] and pub["combat"]["hand"]
    # The hidden draw order is an order of the public draw pile's cards.
    assert sorted(hidden["draw_order"]) == pub["combat"]["draw_pile"]
    assert macro["state"]["public"]["decision"] in ("MAP", "CARD_REWARD", "SHOP") and macro["state"]["nonpublic"]["draw_order"] is None
    assert "deck" in macro["state"]["public"] and "combat" not in macro["state"]["public"]


def test_distill_data(a_set, tmp_path, capsys):
    out = tmp_path / "d.npz"
    assert guide("04").main(["--data", a_set, "--games", "2", "--out", str(out), "--steps", "20"]) == 0
    text = capsys.readouterr().out
    assert "card rewards in" in text and ("held-out accuracy" in text or "too few games" in text)
    z = np.load(out)
    n = len(z["t"])
    assert n > 0 and z["logp"].shape == (n, 256) and z["obs_cards"].shape[0] == n and z["obs_mask"].shape == (n, 256)
    legal = z["obs_mask"].astype(bool)
    assert np.isneginf(z["logp"][~legal]).all() and np.allclose(np.exp(z["logp"]).sum(1), 1, atol=1e-4)
    assert legal[np.arange(n), z["action"]].all()


def test_play_your_bot(capsys):
    assert guide("05").main(["--games", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 runs: won" in out and "floors reached" in out and "deaths by encounter" in out


def test_train_a_network(a_set, tmp_path, capsys, monkeypatch):
    pytest.importorskip("torch")
    # (imported by its name from guides/, so that the DataLoader's spawned workers import it the same way)
    monkeypatch.syspath_prepend(str(ROOT / "guides"))
    mod = importlib.import_module("06_train_a_network")
    out = tmp_path / "run"
    assert mod.main(["--data", a_set, "--minutes", "0.3", "--eval-games", "4", "--workers", "1", "--device", "cpu",
                     "--batch", "256", "--log-every", "3", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "device cpu" in text and "M parameters" in text and "first batch after" in text and "agreement" in text
    assert "4 runs (A20, Neow to the Heart, greedy): Heart wins" in text and "won Act 1" in text
    summary = json.loads((out / "summary.json").read_text())
    assert summary["train"]["steps"] >= 1 and summary["train"]["replay_rows"] > 0 and 1e6 < summary["parameters"] < 5e6
    ev = summary["eval"]
    assert ev["games"] == 4 and 0 <= ev["win_rate"] <= ev["beat_act3_boss"] <= ev["won_act1"] <= 1 and ev["mean_floor"] >= 1
    lo, hi = ev["wilson95"]
    assert 0 <= lo <= ev["win_rate"] <= hi <= 1
    # The seeds are this guide's own, none of the set's.
    seeds = mod.eval_seeds(4, set(Trace(a_set).games["seed"].to_list()))
    assert not set(seeds.tolist()) & set(Trace(a_set).games["seed"].to_list())
    # The saved model plays again.
    assert mod.main(["--eval-only", str(out / "model.pt"), "--eval-games", "2", "--device", "cpu"]) == 0
    assert "2 runs (A20, Neow to the Heart, greedy)" in capsys.readouterr().out
    sys.modules.pop("06_train_a_network", None)


def test_fetch_downloads_only_missing_parts(tmp_path, a_set):
    calls = []

    def fake_download(repo_id, repo_type, allow_patterns, local_dir):
        calls.append((repo_id, repo_type, allow_patterns, local_dir))
        for pattern in allow_patterns:  # (as the hub would: each part's folder)
            shutil.copytree(a_set, Path(local_dir) / pattern.split("/")[0], dirs_exist_ok=True)

    repo = "someone/Collection-1"

    def lister(repo_id, repo_type):  # (the repository's parts: asked only when the parts on disk do not settle the names)
        return [f"{p}/manifest.json" for p in ("p00", "p01", "p02")]

    dirs = datasets.fetch(("p00", "p01"), repo, tmp_path, download=fake_download, lister=lister)
    assert dirs == [tmp_path / "Collection-1" / "p00", tmp_path / "Collection-1" / "p01"]
    assert calls == [(repo, "dataset", ["p00/*", "p01/*"], str(tmp_path / "Collection-1"))]
    assert all(datasets.complete(d) for d in dirs)
    def no_lister(repo_id, repo_type):
        raise AssertionError("the repository was listed")

    datasets.fetch(("p00", "p01"), repo, tmp_path, download=fake_download, lister=no_lister)  # (both there: no download, no listing)
    assert datasets.fetch([], repo, tmp_path, download=fake_download, lister=no_lister) == []
    (tmp_path / "Collection-1" / "p01" / "policy.parquet").unlink()  # (a part left half-downloaded)
    datasets.fetch(("p00", "p01", "p02"), repo, tmp_path, download=fake_download, lister=lister)
    assert calls[1:] == [(repo, "dataset", ["p01/*", "p02/*"], str(tmp_path / "Collection-1"))]
    assert Trace(str(dirs[1])).games.height == 20  # (the resumed part reads whole)
    assert datasets.sets(tmp_path / "Collection-1") == [str(tmp_path / "Collection-1" / p) for p in ("p00", "p01", "p02")]


def test_fetch_all_lists_the_parts_and_refuses_a_failed_download(tmp_path):
    files = ["README.md", "p000/manifest.json", "p000/games.parquet", "p001/manifest.json", "p001/x/manifest.json"]
    assert datasets.list_parts("someone/C", lister=lambda repo, repo_type: files) == ["p000", "p001"]
    with pytest.raises(RuntimeError, match="incomplete after the download"):
        datasets.fetch("p000", "someone/C", tmp_path, download=lambda **kw: None, lister=lambda repo, repo_type: files)
    with pytest.raises(ValueError, match="no part 'p07': someone/C holds 2 part"):
        datasets.fetch("p07", "someone/C", tmp_path, download=lambda **kw: None, lister=lambda repo, repo_type: files)


def test_parts_are_named_by_folder_number_and_range():
    """`resolve_parts`: a folder's name, its number in any spelling, ranges with both ends, lists and ``all``; the order
    asked, each part once; a range and ``all`` by the parts' numbers, across the folders' widths."""
    have = ["p00", "p01", "p02", "p09", "p10", "p11", "p100", "p101"]

    def R(spec):
        return datasets.resolve_parts(spec, have)

    assert datasets.part_order(reversed(have)) == have
    # (text order, but for the numbers of one prefix: other names stay where a plain sort puts them)
    assert datasets.part_order(["p10", "x", "p9", "a", "p007", "p07"]) == ["a", "p07", "p007", "p9", "p10", "x"]
    assert datasets.part_order(["train", "test", "val", "aa", "b"]) == ["aa", "b", "test", "train", "val"]
    assert datasets.part_order(["set_b_2", "set_a_10", "set_b_1", "set_a_2"]) == ["set_a_2", "set_a_10", "set_b_1", "set_b_2"]
    assert datasets.part_order(["2026-12-01_x", "2026-11-30_yy"]) == ["2026-11-30_yy", "2026-12-01_x"]
    assert [datasets.part_number(n) for n in ("p07", "p120", "7", "p", "p1_2", "train")] == [7, 120, 7, None, None, None]
    assert R("p00") == R("p0") == R("p000") == R("0") == ["p00"] and R("100") == ["p100"]
    assert R("p00-p02") == R("0-2") == R("p0 - p2") == ["p00", "p01", "p02"]
    assert R("p09-p11") == ["p09", "p10", "p11"]  # (across the widths)
    assert R("p100,p00-p01,p00") == ["p100", "p00", "p01"]
    assert R(["p01", "p10-p11"]) == ["p01", "p10", "p11"] and R(("p00", "p01")) == ["p00", "p01"]
    assert R("all") == have and R("p11,all") == ["p11", *[n for n in have if n != "p11"]]
    assert R([0, 1]) == ["p00", "p01"] and R(("p00", "p00", "0")) == ["p00"] and R("p00-1") == ["p00", "p01"]
    assert R("") == R(",") == R([]) == []
    for bad, why in (("p03", "no part 'p03'"), ("p02-p09", "the range 'p02-p09': no part numbered 3"), ("p02-p00", "backwards"),
                     ("q01", "no part 'q01'"), ("pp", "no part 'pp'"), ("p00-q02", "two kinds of part"), ("p00--p02", "no part")):
        with pytest.raises(ValueError, match=why):
            R(bad)
    with pytest.raises(TypeError):
        R(b"p00")
    with pytest.raises(ValueError, match="share the number 7"):
        datasets.resolve_parts("7", ["p07", "p007"])
    assert datasets.resolve_parts("p07", ["p07", "p007"]) == ["p07"]  # (the folder itself)


def test_fetch_names_parts_on_disk_without_the_repository(tmp_path, a_set, monkeypatch):
    """A range is downloaded once; then a range, a number and another spelling of parts on disk open without a listing;
    ``all`` asks the repository and comes in the numbers' order, as `sets` does; the guides' ``--parts`` and ``--all``."""
    import argparse

    repo, names = "someone/Collection-2", ("p00", "p01", "p02", "p10", "p100")
    listed, calls = [], []

    def lister(repo_id, repo_type):
        listed.append(repo_id)
        return [f"{p}/manifest.json" for p in names]

    def fake_download(repo_id, repo_type, allow_patterns, local_dir):
        calls.append(allow_patterns)
        for pattern in allow_patterns:
            shutil.copytree(a_set, Path(local_dir) / pattern.split("/")[0], dirs_exist_ok=True)

    def no_lister(repo_id, repo_type):
        raise AssertionError("the repository was listed")

    dirs = datasets.fetch("p00-p02", repo, tmp_path, download=fake_download, lister=lister)
    assert [d.name for d in dirs] == ["p00", "p01", "p02"] and calls == [["p00/*", "p01/*", "p02/*"]] and len(listed) == 1
    dirs = datasets.fetch("p0-p2,1", repo, tmp_path, download=fake_download, lister=no_lister)
    assert [d.name for d in dirs] == ["p00", "p01", "p02"] and len(calls) == 1
    dirs = datasets.fetch("all", repo, tmp_path, download=fake_download, lister=lister)
    assert [d.name for d in dirs] == list(names) and calls[-1] == ["p10/*", "p100/*"]
    assert datasets.sets(tmp_path / "Collection-2") == [str(tmp_path / "Collection-2" / p) for p in names]
    assert datasets.open("10", repo, tmp_path, lister=no_lister).games.height == 20  # (one part: the fake parts hold the same games)
    with pytest.raises(ValueError, match="no part 'p03': someone/Collection-2 holds 5 part"):
        datasets.fetch("p03", repo, tmp_path, download=fake_download, lister=lister)
    ap = argparse.ArgumentParser()
    datasets.add_arguments(ap)
    monkeypatch.setattr(datasets, "list_parts", lambda repo, lister=None: list(names))
    got = datasets.from_args(ap.parse_args(["--repo", repo, "--root", str(tmp_path), "--parts", "p01-p02,p100"]))
    assert [Path(g).name for g in got] == ["p01", "p02", "p100"]
    for flags in (["--all"], ["--parts", "all"]):
        got = datasets.from_args(ap.parse_args(["--repo", repo, "--root", str(tmp_path), *flags]))
        assert [Path(g).name for g in got] == list(names)


# --- sts_trace.describe: the split's guards ---------------------------------------------------------------------------

def mid(name: str) -> int:
    import sts_env
    return dict(sts_env.vocab_names())["monster"].index(name) + 1


def test_encounter_names_break_ties_by_the_room():
    from sts_trace import describe as D
    repto, dagger, laga = mid("Reptomancer"), mid("Dagger"), mid("Lagavulin")
    for ids in ((repto, dagger, dagger), (repto, dagger), (repto,)):
        assert D.encounter_of(tuple(sorted(ids)), "ELITE") == "Reptomancer"
    assert D.encounter_of((laga,), "ELITE") == "Lagavulin"
    assert D.encounter_of((laga,), "EVENT") == "Lagavulin Event"
    assert D.encounter_of((mid("FuzzyLouseNormal"), mid("FuzzyLouseNormal")), "MONSTER") == "2 Louse"


def state(**over) -> dict:
    """A small hand-made canonical state (the keys `describe.nonpublic` reads)."""
    s = {"run": {"act": 1, "ascension": 20, "floor": 1, "boss_key": "Hexaghost",
                 "boss_list": ["Hexaghost", "Slime Boss", "The Guardian"], "monster_list": [], "elite_monster_list": [],
                 "relic_pools": {}},
         "room": {"class": "rooms.MonsterRoom", "phase": "COMBAT", "rewards": [], "reward_time": False},
         "player": {"draw": [0, 1], "relics": [{"id": "Burning Blood"}]},
         "rng": {"cardRng": [1, 2, 3]},
         "cards": [{"id": "Strike_R", "times_upgraded": 0}, {"id": "Bash", "times_upgraded": 1}],
         "monsters": [{"id": "FuzzyLouseNormal", "is_dead": False, "f": {"isOpen": True, "biteDamage": 6},
                       "intent": "ATTACK", "intent_dmg": 6, "intent_multi_amt": 0, "is_multi_dmg": False, "next_move": 3},
                      {"id": "JawWorm", "is_dead": False, "f": {"firstMove": False},
                       "intent": "BUFF", "intent_dmg": -1, "intent_multi_amt": 0, "is_multi_dmg": False, "next_move": 2}]}
    for k, v in over.items():
        s[k] = {**s[k], **v} if isinstance(v, dict) else v
    return s


def test_nonpublic_holds_hidden_fields_alone():
    from sts_trace import describe as D
    h = D.nonpublic(state(), 1)
    assert h["draw_order"] == ["Bash+", "Strike"] and h["other_bosses"] == []  # (Act 1: the rest of the list is dead)
    assert h["monster_fields"] == [{"list_pos": 0, "monster": "Red Louse", "biteDamage": 6}]  # (the jaw worm: nothing)
    assert h["event_fields"] is None
    # Runic Dome: every live monster's intent, which the observation hides.
    dome = D.nonpublic(state(player={"relics": [{"id": "Runic Dome"}]}), 1)["monster_fields"]
    assert [m["monster"] for m in dome] == ["Red Louse", "Jaw Worm"]
    assert dome[1] == {"list_pos": 1, "monster": "Jaw Worm", "intent": "BUFF", "damage": -1, "hits": 1, "move": 2}
    # Frozen Eye: the order is public.
    assert D.nonpublic(state(player={"relics": [{"id": "Frozen Eye"}]}), 1)["draw_order"] is None
    # Events: the Goop Puddle and Neow show everything; The Joust hides its winner during the joust.
    for cls, f in (("events.exordium.GoopPuddle", {"damage": 11, "gold": 75, "goldLoss": 55, "screen": "INTRO"}),
                   ("neow.NeowEvent", {"screenNum": 2, "rewards": []})):
        s = state(room={"class": "rooms.EventRoom", "phase": "EVENT", "event": {"class": cls, "f": f}})
        assert D.nonpublic(s, 1)["event_fields"] is None and D.nonpublic(s, 1)["monster_fields"] == []
    joust = {"class": "events.city.TheJoust", "f": {"betFor": True, "ownerWins": False, "screen": "JOUST"}}
    assert D.nonpublic(state(room={"class": "rooms.EventRoom", "phase": "EVENT", "event": joust}), 1)["event_fields"] == \
        {"event": "TheJoust", "fields": {"ownerWins": False}}
    joust["f"]["screen"] = "COMPLETE"
    assert D.nonpublic(state(room={"class": "rooms.EventRoom", "phase": "EVENT", "event": joust}), 1)["event_fields"] is None
    # A20 Act 3: the second boss, hidden until its room.
    act3 = {"act": 3, "boss_key": "Time Eater", "boss_list": ["Time Eater", "Awakened One", "Donu and Deca"]}
    assert D.nonpublic(state(run=act3), 1)["other_bosses"] == ["Awakened One"]
    assert D.nonpublic(state(run={**act3, "boss_list": ["Awakened One", "Donu and Deca"]}), 1)["other_bosses"] == ["Awakened One"]
    assert D.nonpublic(state(run={**act3, "boss_list": ["Donu and Deca"]}), 1)["other_bosses"] == []
    assert D.nonpublic(state(run={**act3, "ascension": 19}), 1)["other_bosses"] == []


def _episode_at(tr, rec, t):
    import sts_env
    acts = np.asarray(rec["actions"], dtype=np.int32)
    eps, _ = sts_env.replay_episodes(tr.manifest["env_config"], np.asarray([rec["seed"]], dtype=np.uint64), acts,
                                     np.asarray([0, len(acts)]), np.asarray([t]))
    return eps[0]


def test_public_state_holds_nothing_hidden(a_set):
    """The public state at a fight's decision and at a map's is the same after the hidden state is resampled
    (`EnvEpisode.determinize`: the draw order, every stream, the run's unseen lists), the observation read again; and
    the resampling really moved the draw order: ending the turn draws another hand in some determinized copy."""
    import polars as pl
    from sts_trace import describe as D

    tr = Trace(a_set)
    kinds = tr.manifest["enums"]["decision_kind"]
    dec = tr.decisions(["game", "t", "kind", "legal"])
    found = None
    for game, t in dec.filter(pl.col("kind") == kinds.index("COMBAT_TURN")).select("game", "t").iter_rows():
        rec = tr.games.filter(pl.col("game") == game).row(0, named=True)
        canon = D.canonical_state(tr.manifest["env_config"], rec["seed"], rec["actions"], t)
        draw = [canon["cards"][o]["id"] for o in canon["player"]["draw"]]
        if len(draw) >= 6 and len(set(draw)) >= 3 and canon["player"]["hand"]:
            found = rec, t, canon
            break
    if found is None:
        pytest.skip("no fight decision with six cards to draw, three of them distinct")
    rec, t, canon = found
    ep = _episode_at(tr, rec, t)
    base = D.public_state(ep.observation())
    card = canon["cards"][canon["player"]["hand"][0]]
    cost = (card["cost"], card["cost_for_turn"], card["is_cost_modified"], card["is_cost_modified_for_turn"])

    def reread(e, c=cost):  # (setting a hand card's cost fields reads the observation again)
        e.set_card_cost("hand", 0, *c)
        return D.public_state(e.observation())

    def next_hand(e):  # (end the turn: the next turn's hand, drawn from the draw pile)
        e.step(0)
        return None if e.done else sorted(x["card"] for x in D.public_state(e.observation()).get("combat", {}).get("hand", []))

    assert reread(ep.copy(), (cost[0], cost[1] + 1, cost[2], True)) != base  # (the read is real)
    true_hand, hands = next_hand(ep.copy()), []
    for seed in range(1, 9):
        c = ep.copy()
        c.determinize(seed)
        assert c.rng() != ep.rng()  # (the hidden state moved)
        assert reread(c) == base
        hands.append(next_hand(c))
    assert any(h is not None and h != true_hand for h in hands), (true_hand, hands)  # (and the draw order with it)

    # A map decision: the observation read again through a no-op edit of the HP.
    maps = dec.filter((pl.col("kind") == kinds.index("MAP")) & (pl.col("legal") > 1))
    if maps.height:
        game, t = maps.row(0)[:2]
        rec = tr.games.filter(pl.col("game") == game).row(0, named=True)
        ep = _episode_at(tr, rec, t)
        hp = D.public_state(ep.observation())["run"]["hp"]
        same = ep.copy()
        same.set_hp(hp)
        base = D.public_state(same.observation())
        for seed in (1, 2):
            c = ep.copy()
            c.determinize(seed)
            c.set_hp(hp)
            assert c.rng() != ep.rng() and D.public_state(c.observation()) == base
