"""A decision as plain JSON: what the player sees, what the engine hides, and the legal actions with readable labels.
The starter guides (``guides/``) print these; a script of your own can use them the same way::

    from sts_trace import describe as D
    rep = replay(tr, games=[key], tables=D.TABLES)       # or an env's observation(): D.public_state(obs) (row 0)
    D.public_state(rep.tables, i)                        # {"decision", "run", "deck", "relics", "potions", ...}
    D.legal_actions(rep.tables, i, policy_row)           # [{"index", "label", "p"}, ...]
    state = D.canonical_state(manifest["env_config"], seed, actions, t)   # the engine's full state at decision t
    D.nonpublic(state, seed)                             # {"seed", "rng", "draw_order", ...}

**Public** (`public_state`) is decoded from the observation tables alone (`TABLES`), the network's own input, which by
the engine's design holds no hidden information: the run (act, floor, ascension, HP, gold, the keys, the act's boss),
the master deck out of combat, the relics and the potions; in a fight the player (energy, block, powers), the hand
(each card's cost this turn and whether it can be played), the draw, discard and exhaust piles as contents (the draw
pile sorted by name), the draw pile's cards whose position the player knows (``draw_known``: cards put on top, and
the whole pile under Frozen Eye, ``pos`` 0 the next card drawn) and the monsters (HP, block, intent, powers); and the
screen (its options with labels, the cards offered, a selection's bounds, the map at a map decision). Names are the
game's (`sts_trace.narrate`).

**Nonpublic** (`nonpublic`) is what the engine knows and the player does not, read from the engine's canonical state
(`canonical_state`). It follows the engine's own definition of hidden state, the determinizer's (what a search must
resample so that it never reads the true future: the engine's ``determinize`` module), field by field (`HIDDEN_EVENT`,
`HIDDEN_MONSTER`), rather than a diff against a determinized copy: a diff would miss a field the resampling happened
to leave equal, and the engine dumps no canonical state of a determinized env. The fields:

- ``seed``: the run's seed (the game's record; it determines everything else);
- ``rng``: the state of every random stream, ``[s0, s1, counter]`` by the game's field name (the 13 streams and
  Neow's): every future draw, shuffle, card reward and monster move follows from them;
- ``draw_order``: in a fight, the draw pile top card first (its contents are public, its order is not); None under
  Frozen Eye, where the whole order is public (``draw_known``). The positions the player knows otherwise (a card put
  on top) are in both halves;
- ``upcoming_fights``: the act's next hallway and elite encounters, in order (the current room's fight left out);
- ``other_bosses``: a later boss of the act the map does not show: at Ascension 20 in Act 3 the second boss, until
  its room is entered (empty elsewhere: the rest of an earlier act's boss list is never fought);
- ``relic_pools``: the order of the relic pools (the next relic of a tier is its first entry; which relics are left
  follows from the run's history, the order does not);
- ``unrevealed_rewards``: the room's rewards before the reward screen shows them (an event fight's gold and relics);
- ``closed_chest``: a closed chest's pre-rolled reward;
- ``event_fields``: the current event's pre-rolled fields the screen has not shown (`HIDDEN_EVENT`: Dead Adventurer's
  search order, the Wheel's result once it spins, Match and Keep's board (its seen slots too: below), The Joust's
  winner during the joust,
  Falling's three cards and the Designer's two offers on their first page) and the monsters an event built before
  its fight (``monsters``, with their HP); None for every other event (Neow's, the Goop Puddle's: all on the screen);
- ``monster_fields``: in a fight, the values a monster rolled when created and shows only when it uses them
  (`HIDDEN_MONSTER`: a louse's bite damage, a darkling's nip damage); under Runic Dome, which hides every intent,
  each live monster's intent, damage, hits and move as well. Only monsters with something hidden are listed.

**What the split leaves out.** Three items of the determinizer's list are not in ``nonpublic``: the colorless card
pool's order (the canonical state does not dump the card pools), a shop's stock before its screen showed it (the
canonical state holds the stock only while the shop's screen is up, when it is public) and the hidden part of the
potion-drop counter (Colosseum's first fight moves it by a roll the player does not see; the canonical state holds the
counter whole, ``run.blizzard_potion_mod``, and the observation the public part). Match and Keep's ``cards`` is the
whole board: the engine resamples only the slots the player has not seen, but which slots were seen is the env's
memory, not in the canonical state, so the seen ones repeat the observation's (the published games never show the
board: the env plays the game itself, README.md "The env's conventions"). Also left out on purpose: what the player's own
history determines though the screen does not show it (the event lists, the ``?``-room chances, the purge cost, which
relics remain), the action queue (empty at a decision) and the card records' bookkeeping.
"""

from __future__ import annotations

import functools
import json

import numpy as np

import sts_env
from sts_env import layout as L
from sts_env._native import EngineEpisode

from . import narrate as N

# The observation tables `public_state` and `legal_actions` read (besides ``scalars`` and ``mask``).
TABLES = (*N.TABLES, "powers", "map")
# The cards a SELECT_CARD action picks (a reward, a shop, a grid, a choice), by their ``loc``.
OFFER_LOCS = ("OFFER_REWARD", "OFFER_SHOP", "OFFER_CHOICE", "GRID", "OFFER_GRID", "MATCH")
SELECT_KINDS = ("HAND_SELECT", "GRID_SELECT", "CARD_CHOICE", "DECK_SELECT")
MAP_WIDTH = 7


def _row(tables: dict, name: str, i: int) -> np.ndarray:
    return tables[name][i]


def _at(tables: dict, i: int, column: str) -> int:
    return int(tables["scalars"][i][N.ctx().col["scalars"][column]])


def _powers(tables: dict, i: int, owner: str) -> list[dict]:
    pc = _cols("powers")
    out = []
    for r in _row(tables, "powers", i):
        if int(r[pc["power_id"]]) > 0 and N.enum("power_owner", r[pc["owner"]]) == owner:
            out.append({"power": N.name("power", r[pc["power_id"]]), "amount": int(r[pc["amount"]])})
    return out


@functools.cache
def _cols(table: str) -> dict:
    s = sts_env.VecEnv(1, num_threads=1).schema()
    return {c.name: c.offset for c in s.tables[table].columns}


def _cards(v: N.View, locs) -> list[tuple[int, np.ndarray]]:
    cc = v.c["cards"]
    return [(j, r) for j, r in enumerate(v.cards) if int(r[cc["card_id"]]) > 0 and N.enum("loc", r[cc["loc"]]) in locs]


def _expand(v: N.View, rows) -> list[str]:
    """Card names, a row of ``count`` copies counted that many times."""
    cc = v.c["cards"]
    return [v.card(r) for _, r in rows for _ in range(max(1, int(r[cc["count"]])))]


def public_state(tables: dict, i: int = 0) -> dict:
    """What the player sees at decision ``i`` of ``tables`` (a replay's tables with `TABLES`, or an env's observation:
    module docs), as a JSON-ready dict."""
    v = N.View(tables, i)
    boss = _at(tables, i, "act_boss_id")
    out = {
        "decision": v.kind,
        "run": {"act": v.act, "floor": v.floor, "ascension": _at(tables, i, "ascension"), "room": v.room,
                "hp": v.hp, "max_hp": v.max_hp, "gold": v.gold,
                "boss": N.display("encounter", N.raw_name("encounter", boss)) if boss > 0 else None,
                "keys": [k for k in ("ruby", "emerald", "sapphire") if _at(tables, i, f"{k}_key")]},
        "relics": [{"relic": N.name("relic", r[v.c["relics"]["relic_id"]]), "counter": int(r[v.c["relics"]["counter"]])}
                   for r in v.relics_t if int(r[v.c["relics"]["relic_id"]]) > 0],
        "potions": [N.name("potion", r[v.c["potions"]["potion_id"]]) if int(r[v.c["potions"]["potion_id"]]) > 0 else None
                    for r in v.potions_t if int(r[v.c["potions"]["slot_exists"]])],
    }
    if v.turn > 0:  # (in a fight: the piles instead of the deck)
        cc = v.c["cards"]
        mc = v.c["monsters"]
        mask = v.mask.astype(bool)
        hand = []
        for j, r in _cards(v, ("HAND",)):
            plays = mask[L.PLAY_BASE + j * L.TARGETS_PER_SOURCE:L.PLAY_BASE + (j + 1) * L.TARGETS_PER_SOURCE]
            hand.append({"card": v.card(r), "cost": int(r[cc["cost_for_turn"]]), "playable": bool(plays.any())})
        monsters = []
        for k, r in enumerate(v.monsters):
            if int(r[mc["monster_id"]]) <= 0:
                continue
            m = {"target": k, "monster": v.monster(k), "hp": int(r[mc["hp"]]), "max_hp": int(r[mc["max_hp"]]),
                 "block": int(r[mc["block"]]), "intent": N.enum("intent", r[mc["intent"]]), "powers": _powers(tables, i, f"MON{k}")}
            if int(r[mc["intent_dmg"]]) > 0:
                m["damage"], m["hits"] = int(r[mc["intent_dmg"]]), max(1, int(r[mc["intent_hits"]]))
            if int(r[mc["hp"]]) <= 0 or int(r[mc["dying"]]) or int(r[mc["escaping"]]):
                m["gone"] = True
            monsters.append(m)
        out["combat"] = {
            "turn": v.turn, "energy": _at(tables, i, "energy"), "block": _at(tables, i, "block"),
            "powers": _powers(tables, i, "PLAYER"), "hand": hand,
            "draw_pile": sorted(_expand(v, _cards(v, ("DRAW",)))),
            "draw_known": [{"pos": int(r[cc["pos"]]), "card": v.card(r)} for _, r in sorted(
                (x for x in _cards(v, ("DRAW",)) if int(x[1][cc["pos"]]) >= 0), key=lambda x: int(x[1][cc["pos"]]))],
            "discard_pile": _expand(v, _cards(v, ("DISCARD",))), "exhaust_pile": _expand(v, _cards(v, ("EXHAUST",))),
            "monsters": monsters,
        }
    else:
        out["deck"] = _expand(v, _cards(v, ("DECK",)))
    screen = {}
    options = [{"option": j, "label": v.option_label(j)} for j, r in enumerate(v.options) if v.option_kind(j) != "NONE"]
    if options:
        screen["options"] = options
    offered = [{"row": j, "card": v.card(r), "where": N.enum("loc", r[v.c["cards"]["loc"]]).lower()}
               | ({"price": int(r[v.c["cards"]["price"]])} if int(r[v.c["cards"]["price"]]) > 0 else {})
               for j, r in _cards(v, OFFER_LOCS)]
    if offered:
        screen["cards"] = offered
    if v.kind in SELECT_KINDS:
        screen["select"] = {"purpose": N.enum("select_purpose", _at(tables, i, "select_purpose")),
                            "min": _at(tables, i, "select_min"), "max": _at(tables, i, "select_max")}
    if v.kind in ("EVENT", "MATCH_GAME") and _at(tables, i, "event_id") > 0:
        screen["event"] = N.name("event", _at(tables, i, "event_id"))
    if v.kind == "MAP":
        screen["map"] = public_map(tables, i)
    if screen:
        out["screen"] = screen
    return out


def public_map(tables: dict, i: int = 0) -> dict:
    """The act's map as the observation holds it: each room ``[x, y, symbol, [the x of the rooms it leads to]]`` (y 0
    the bottom row; the boss is ``[-1, 15, "BOSS", []]``), the rooms visited and the current one."""
    nodes, visited, current = [], [], None
    for row, (sym, edges, dyn) in enumerate(_row(tables, "map", i)):
        if sym == 0:
            continue
        x, y = (row % MAP_WIDTH, row // MAP_WIDTH) if row < 15 * MAP_WIDTH else (-1, 15)
        nxt = [x + d for d in (-1, 0, 1) if int(edges) >> (d + 1) & 1]
        nodes.append([x, y, N.enum("room_symbol", sym), nxt])
        if dyn & 1:
            visited.append([x, y])
        if dyn & 2:
            current = [x, y]
    return {"rooms": nodes, "visited": visited, "current": current}


def legal_actions(tables: dict, i: int = 0, policy: dict | None = None) -> list[dict]:
    """The legal actions at decision ``i``: ``{"index", "label"}`` each (the index in the 256-action layout), with
    ``"p"``, the probability the policy gave it, when ``policy`` is the decision's policy row (``legal_idx`` and
    ``pi``, the log-probabilities)."""
    v = N.View(tables, i)
    legal = np.flatnonzero(v.mask)
    p = {}
    if policy is not None:
        p = dict(zip((int(a) for a in policy["legal_idx"]), np.exp(np.asarray(policy["pi"], dtype=np.float64))))
    return [{"index": int(a), "label": v.label(int(a))} | ({"p": round(float(p.get(int(a), 0.0)), 4)} if policy is not None else {})
            for a in legal]


def _signed(seed: int) -> int:
    seed = int(seed) & (1 << 64) - 1
    return seed - (1 << 64) if seed >> 63 else seed


def canonical_state(config: dict, seed: int, actions, t: int) -> dict:
    """The engine's full canonical state at decision ``t`` (before action ``t``) of the game that ``seed`` and
    ``actions`` play under ``config`` (a set's ``env_config``; a run from Neow): the env is replayed to ``t``
    (`sts_env.replay_episodes`), then the engine's own episode applies the env's engine inputs one by one and dumps its
    state (the format: the engine's canonical state, a JSON object of ``run``, ``room``, ``player``, ``monsters``,
    ``rng``, ``cards`` and the rest). Checked against the observation's HP and floor."""
    sts = (config or {}).get("sts") or {}
    if sts.get("episode") != "run":
        raise ValueError("canonical_state: a run from Neow only (env_config sts.episode 'run')")
    acts = np.asarray(list(actions), dtype=np.int32)
    eps, res = sts_env.replay_episodes(config, np.asarray([seed], dtype=np.uint64), acts, np.asarray([0, len(acts)]),
                                       np.asarray([t]))
    ep = eps[0]
    if ep is None:
        raise ValueError(f"canonical_state: the game is not live at decision {t} (replay status {int(res['status'][0])})")
    sc = ep.observation()["scalars"][0]
    col = N.ctx().col["scalars"]
    engine = EngineEpisode(_signed(seed), int(sc[col["ascension"]]), sts.get("content", "masked:implemented"), "none",
                           bool(sts.get("final_act", True)), sts.get("character", "ironclad"))
    for x in ep.inputs():
        engine.act(x)
    state = json.loads(engine.state_json())
    got = (state["player"]["hp"], state["run"]["floor"])
    want = (int(sc[col["hp"]]), int(sc[col["floor"]]))
    if got != want:
        raise RuntimeError(f"canonical_state: the engine's state (HP, floor) {got} differs from the observation's {want}")
    return state


def _card(state: dict, ordinal: int) -> str:
    rec = state["cards"][ordinal]
    up = int(rec.get("times_upgraded") or 0)
    return N.display("card", rec["id"]) + ("" if up == 0 else "+" if up == 1 else f"+{up}")


# The events' pre-rolled fields the screen has not shown (module docs), as the determinizer resamples them (the engine's
# events' ``determinize`` hooks): class -> [(the condition on its fields, the hidden fields)].
HIDDEN_EVENT = {
    "events.exordium.DeadAdventurer": [(lambda f: True, ("rewards",))],
    "events.shrines.GremlinWheelGame": [(lambda f: f.get("startSpin") and not f.get("buttonPressed"), ("result",))],
    "events.shrines.GremlinMatchGame": [(lambda f: True, ("cards",))],
    "events.city.TheJoust": [(lambda f: f.get("screen") == "JOUST", ("ownerWins",))],
    "events.beyond.Falling": [(lambda f: f.get("screen") == "INTRO", ("attackCard", "skillCard", "powerCard"))],
    "events.shrines.Designer": [(lambda f: f.get("curScreen") == "INTRO", ("adjustmentUpgradesOne", "cleanUpRemovesCards"))],
}
# The events whose fight's monsters are built before the fight (their HP rolled then, shown by the fight): class ->
# the condition on its fields, while the room is still the event's.
HIDDEN_ENCOUNTER = {
    "events.exordium.DeadAdventurer": lambda f: f.get("screen") == "FAIL",
    "events.exordium.Mushrooms": lambda f: f.get("screenNum") == 2,
    "events.city.MaskedBandits": lambda f: True,
    "events.beyond.MysteriousSphere": lambda f: True,
}
# The monsters' fields rolled at creation and shown only when used (the game's constructors), by monster id.
HIDDEN_MONSTER = {"FuzzyLouseNormal": ("biteDamage",), "FuzzyLouseDefensive": ("biteDamage",), "Darkling": ("nipDmg",)}


def _relic_held(state: dict, relic: str) -> bool:
    return any((r or {}).get("id") == relic for r in state["player"].get("relics") or [])


def _value(state: dict, v):
    """A field's value with card ordinals as names (a card field holds an ordinal, a card list a list of them)."""
    if isinstance(v, list) and v and all(isinstance(x, int) for x in v) and max(v) < len(state["cards"]):
        return [_card(state, x) for x in v]
    return v


def _hidden_event(state: dict) -> dict | None:
    room = state["room"]
    event = room.get("event")
    if not event:
        return None
    cls, f = event["class"], event.get("f") or {}
    fields = {}
    for cond, names in HIDDEN_EVENT.get(cls, ()):
        if cond(f):
            for n in names:
                v = f.get(n)
                fields[n] = _card(state, v) if n.endswith("Card") and isinstance(v, int) else _value(state, v)
    if room.get("phase") == "EVENT" and HIDDEN_ENCOUNTER.get(cls, lambda f: False)(f) and state["monsters"]:
        fields["monsters"] = [{"monster": N.display("monster", m["id"]), "hp": m["hp"], "max_hp": m["max_hp"]}
                              for m in state["monsters"]]
    return {"event": cls.rsplit(".", 1)[-1], "fields": fields} if fields else None


def _hidden_monsters(state: dict) -> list[dict]:
    if state["room"].get("phase") != "COMBAT":
        return []
    dome = _relic_held(state, "Runic Dome")
    out = []
    for k, m in enumerate(state["monsters"]):
        if m.get("is_dead") or m.get("is_dying") or m.get("escaped"):
            continue
        f = m.get("f") or {}
        hidden = {n: f[n] for n in HIDDEN_MONSTER.get(m["id"], ()) if n in f}
        if dome and m.get("intent") is not None:
            hidden.update(intent=m["intent"], damage=m.get("intent_dmg"),
                          hits=m.get("intent_multi_amt") if m.get("is_multi_dmg") else 1, move=m.get("next_move"))
        if hidden:
            out.append({"list_pos": k, "monster": N.display("monster", m["id"]), **hidden})
    return out


def _other_bosses(state: dict) -> list[str]:
    """Act 3's second boss at Ascension 20 while it is hidden (the game's Proceed button leads to it only there): the
    act's boss list holds three entries before the first boss's room (the second boss its second entry) and two from
    that room's entry (its head) until the second boss's room is entered."""
    run = state["run"]
    bosses = list(run.get("boss_list") or [])
    if run.get("act") != 3 or run.get("ascension", 0) < 20 or len(bosses) not in (2, 3):
        return []
    return [N.display("encounter", bosses[len(bosses) - 2])]


def nonpublic(state: dict, seed: int) -> dict:
    """The hidden part of a canonical state (`canonical_state`; module docs), as a JSON-ready dict."""
    run, room, player = state["run"], state["room"], state["player"]
    fighting = room.get("phase") == "COMBAT"
    hallway, elite = list(run.get("monster_list") or []), list(run.get("elite_monster_list") or [])
    cls = room.get("class", "")
    if cls == "rooms.MonsterRoom" and hallway:  # (the head is the current room's fight, which the player sees)
        hallway = hallway[1:]
    elif cls == "rooms.MonsterRoomElite" and elite:
        elite = elite[1:]
    rewards = [] if room.get("reward_time") else [
        {k: x for k, x in r.items() if x not in (None, False, 0) or k == "type"}
        | ({"cards": [_card(state, o) for o in r["cards"]]} if r.get("cards") else {})
        for r in room.get("rewards") or []]
    chest = room.get("chest")
    return {
        "seed": int(seed),
        "rng": state["rng"],
        "draw_order": ([_card(state, o) for o in reversed(player["draw"])]
                       if fighting and not _relic_held(state, "Frozen Eye") else None),
        "upcoming_fights": {"hallway": hallway, "elite": elite},
        "other_bosses": _other_bosses(state),
        "relic_pools": {tier: [N.display("relic", r) for r in pool] for tier, pool in (run.get("relic_pools") or {}).items()},
        "unrevealed_rewards": rewards,
        "closed_chest": ({k: x for k, x in chest.items() if k not in ("class", "is_open")}
                         if chest and not chest.get("is_open") and chest.get("class") != "rewards.chests.BossChest" else None),
        "event_fields": _hidden_event(state),
        "monster_fields": _hidden_monsters(state),
    }


# Encounters no act's pool and no event uses (the game's helper keeps them from older versions): never named.
UNUSED_ENCOUNTERS = {"4 Byrds", "Flame Bruiser 1 Orb", "Flame Bruiser 2 Orb", "Snecko and Mystics"}
# The room kind each encounter is met in, for the ties between encounters of the same monsters (the rest: MONSTER).
ENCOUNTER_ROOM = {
    **dict.fromkeys(("Gremlin Nob", "Lagavulin", "3 Sentries", "Gremlin Leader", "Slavers", "Book of Stabbing",
                     "Giant Head", "Nemesis", "Reptomancer", "Shield and Spear"), "ELITE"),
    **dict.fromkeys(("Lagavulin Event", "Colosseum Nobs", "Colosseum Slavers", "Masked Bandits", "The Mushroom Lair",
                     "2 Orb Walkers"), "EVENT"),
    **dict.fromkeys(("The Guardian", "Hexaghost", "Slime Boss", "Automaton", "Champ", "Collector", "Awakened One",
                     "Time Eater", "Donu and Deca", "The Heart"), "BOSS"),
}


@functools.cache
def _encounters() -> list[tuple[str, dict]]:
    """Every encounter in use (not `UNUSED_ENCOUNTERS`) and its monsters ``{monster id: expected count}`` (the engine's
    static table)."""
    env = sts_env.VecEnv(1, num_threads=1)
    meta = env.static_tables()["encounter_meta"]
    names = N.ctx().vocab["encounter"]
    return [(names[e - 1], {int(m): int(c) / 100 for m, c in meta[e] if m > 0}) for e in range(1, len(names) + 1)
            if names[e - 1] not in UNUSED_ENCOUNTERS]


def encounter(tables: dict, i: int) -> str:
    """The encounter of the fight at decision ``i`` (best at the fight's first decision, before any monster spawns or
    dies): the encounter in use whose monsters include every monster present and whose size is the closest, a tie
    broken by the room's kind (`ENCOUNTER_ROOM`: Lagavulin in an elite room or an event's) (the game's name,
    `narrate.display`); the monsters' names when none fits."""
    mc = N.ctx().col["monsters"]
    ids = tuple(sorted(int(r[mc["monster_id"]]) for r in _row(tables, "monsters", i) if int(r[mc["monster_id"]]) > 0))
    return encounter_of(ids, N.enum("room_symbol", _at(tables, i, "room_kind")))


@functools.cache
def encounter_of(ids: tuple, room: str | None = None) -> str:
    """`encounter` for the monsters' ids (sorted) in a room of kind ``room`` (a ``room_symbol`` name, or None)."""
    best = None
    for name, mons in _encounters():
        if mons and set(ids) <= set(mons):
            kind = ENCOUNTER_ROOM.get(name, "MONSTER")
            key = (abs(sum(mons.values()) - len(ids)), room is not None and kind != room)
            if best is None or key < best[0]:
                best = (key, name)
    if best is None:
        return " + ".join(N.name("monster", m) for m in ids) or "?"
    return N.display("encounter", best[1])
