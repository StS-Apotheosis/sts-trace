"""A traced game as a table, in the layout a bridge run ends with (`sts_bridge.summary`, which ``self.play`` prints):
a block per floor, a row per stretch of it (the fight, its rewards, the event, the campfire, the shop, the chest, the
boss relic, Neow), the columns Floor | Room | HP as a bar with its numbers | Gold and its change | What happened, the
pick of an offer *starred* and an item left behind "(skipped)", a title line where each act begins (the act, its
dungeon and its boss), the outcome below. For drilling into a game, a lost one above all: where the HP went, what was
offered and passed over, what the shop held::

    python -m sts_trace transcript DIR [DIR ...] (--game KEY | --seed SEED) [--acts 2,3] [--floors 17-33]
                                   [--scenarios PATH] [--title TEXT] [--width N] [--values]
    from sts_trace.transcript import transcript
    text = transcript([dir], game=key, acts={2})     # the same text

DIR are trace sets (a production's parts, ``.../p2``; a directory of parts is searched too); the game is found in
whichever set holds it (``--seed``: the natural game of that seed). Rebuilt from the set alone: the observations by
replay (`sts_trace.replay`, under the manifest's env config; the scenarios file it names must be on this machine:
``--scenarios`` gives a local copy, else the manifest's path is used where it exists), HP, gold and the keys from the
replayed scalars, the outcome from the game's record. ``--values`` adds a column W: the macro critic's value the trace
recorded (`W`) at each floor's first out-of-combat decision, on the row of the stretch holding it, blank where the trace
has none. On a fight floor that decision comes after the fight: the W is on the Rewards row, or on the fight's own row
marked "(after)" where the floor has no reward row (a boss fight with no reward screen, the last fight of a won game).

**How a row is made.** The game's decisions are cut into stretches (a new one at a change of floor, act or kind: a fight
is every decision with ``turn`` > 0; a reward or card screen after a fight is its rewards, elsewhere it belongs to the
stretch that opened it, as a deck grid does). A stretch's outcome is the difference between its first decision and the
next stretch's first (for the deck the boundaries of `deck_cuts`: a fight's observation does not hold the deck): HP,
max HP, gold, the deck, relics, potions and keys; the choices are read from the actions at its screens (`narrate`). A
fight line's "HP a -> b" is its first decision's HP and the next stretch's, so b includes the end-of-combat heals
(Burning Blood, Meat on the Bone).
What a choice names is not repeated as an effect (the picked card, the bought relic). Potions: used and discarded by
their actions, a potion gone otherwise is "Potion -:" (given away at an event, Fairy in a Bottle), one gained "Potion:";
the reward potions the env claims before the reward screen (``auto_claim_potions``) show on the rewards row. A forced
screen (one legal action besides the potion verbs: the env's afterstate nodes, a lone Proceed, a forced map click)
names no choice; a potion's own select screen follows its name ("Attack Potion (Fiend Fire)"). A stretch with no row
(a forced map click, a reward screen of gold alone) gives its gold to the next row (a chest's gold, claimed before the
chest's first decision), except an act's start (the heal), said on the row before as the bridge says it. On a set without
the afterstate nodes (no map decision between two rooms) a room's entry gold (a chest's, Maw Bank's) goes to its room
the same way (`entry_gold`). The game's
end: a death shows 0 HP and DIED on its row; a won game ends with a Victory row; HP at the end of a game that stops in a
fight without dying (a cap, a stall: "Ended: STALLED") is the last decision's.

Module docs of `narrate` for the names (the game's English names; an event's button text when the decompile or the jar
is on this machine)."""

from __future__ import annotations

import glob
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ._summary import DUNGEONS, Row, Span, render
from ._summary import _join, _listed, _monsters, _offered  # (the bridge's conventions, shared so they cannot drift)
from sts_env import layout as L

from . import narrate as N
from .reader import Trace

SELECT_KINDS = ("HAND_SELECT", "GRID_SELECT", "CARD_CHOICE", "DECK_SELECT")
BOWL = "bowl"  # a card offer's pick: Singing Bowl (the bridge's `_offered` spelling)
ROOMS = {"rewards": "Rewards", "chest": "Chest", "campfire": "Campfire", "shop": "Shop", "boss_relic": "Boss relic",
         "neow": "Neow", "event": "Event", "map": "Map"}


# --- finding the game ----------------------------------------------------------------------------


def parts_of(dirs) -> list[str]:
    """The trace sets among ``dirs``: a set (a directory with ``manifest.json``) or a directory of sets (a production's
    ``p0``, ``p1``, ...)."""
    out = []
    for d in [dirs] if isinstance(dirs, str) else dirs:
        if os.path.exists(os.path.join(d, "manifest.json")):
            out.append(d)
            continue
        subs = sorted(p for p in glob.glob(os.path.join(d, "*")) if os.path.exists(os.path.join(p, "manifest.json")))
        if not subs:
            raise ValueError(f"{d}: not a trace set (no manifest.json) nor a directory of sets")
        out += subs
    return out


def find_game(dirs, game: int | None = None, seed: int | None = None) -> tuple[Trace, int, str]:
    """``(the set holding it, the game's key, the set's path)`` for game ``game`` or the natural game of seed ``seed``."""
    if (game is None) == (seed is None):
        raise ValueError("name the game by its key or by its seed (one of the two)")
    found = []
    for d in parts_of(dirs):
        tr = Trace(d)
        g = tr.games
        if game is not None:
            hit = g.filter(pl.col("game") == pl.lit(int(game), dtype=pl.UInt64))
        else:
            hit = g.filter(pl.col("seed") == pl.lit(int(seed), dtype=pl.UInt64))
            natural = hit.filter(pl.col("base_game").is_null() & (pl.col("rep").fill_null(0) == 0))
            hit = natural if natural.height else hit
        found += [(tr, int(k), d) for k in hit["game"].to_list()]
    what = f"game {game}" if game is not None else f"seed {seed}"
    if not found:
        raise LookupError(f"{what} is in none of {list(dirs) if not isinstance(dirs, str) else [dirs]}")
    if len(found) > 1:
        raise LookupError(f"{what} matches {len(found)} games: {[(d, k) for _, k, d in found][:6]} (name one by --game, one set)")
    return found[0]


def scenarios_for(tr: Trace, scenarios: str | None) -> str | None:
    """The scenarios path the replay needs: ``scenarios`` when given, else the manifest's where it exists on this machine
    (None for a config without one); a clear error otherwise."""
    if scenarios is not None:
        if not os.path.exists(scenarios):
            raise ValueError(f"--scenarios {scenarios}: no such file")
        return scenarios
    path = ((tr.manifest.get("env_config") or {}).get("sts") or {}).get("scenarios")
    if not path or os.path.exists(path):
        return path or None
    raise ValueError(f"the set's env config names the scenarios file {path}, which is not on this machine: pass "
                     f"--scenarios PATH (this machine's copy of that file)")


# --- the game, replayed ---------------------------------------------------------------------------


@dataclass
class Game:
    """One game's decisions: ``vs`` the replayed views (`narrate.View`), ``actions`` and ``W`` (NaN where none) per
    decision, the ``record`` (its games row) and the set's ``manifest``."""

    key: int
    record: dict
    manifest: dict
    vs: list
    actions: np.ndarray
    W: np.ndarray

    def __len__(self) -> int:
        return len(self.vs)

    def outcome(self) -> str | None:
        code = self.record.get("outcome")
        if code is None or not self.record.get("terminated"):
            return None
        names = (self.manifest.get("enums") or {}).get("outcome") or N.ctx().enums["outcome"]
        return names[int(code)] if 0 <= int(code) < len(names) else str(code)


def load(tr: Trace, key: int, scenarios: str | None = None) -> Game:
    """Game ``key`` of set ``tr`` replayed (every recorded decision; `scenarios_for` for the path). A row-subset game
    (`schema.row_subset`: `sts_train.fastgen`'s, the MAP rows of a whole game) is refused by name: the replay would return
    its kept rows alone, and the stretches and their differences are read between every decision's row."""
    from . import schema as S
    from .replay import replay

    sub = tr.games.filter((pl.col("game") == pl.lit(int(key), dtype=pl.UInt64)) & S.row_subset())
    if sub.height:
        raise ValueError(f"game {key}: its rows are a subset of its decisions ({sub['rows'][0]} of {sub['decisions'][0]}: a set that "
                         "keeps some rows of each game, fastgen's MAP rows); a transcript reads every decision's row")
    rep = replay(tr, games=[key], tables=N.TABLES, complete=None, scenarios=scenarios_for(tr, scenarios))
    g = tr.game(key, policy=False)
    dec = g["decisions"]
    if len(rep.t) != dec.height or not (rep.t == dec["t"].to_numpy()).all():
        raise ValueError(f"game {key}: the replay gave {len(rep.t)} decisions for the trace's {dec.height}")
    W = dec["W"].cast(pl.Float64).fill_null(float("nan")).to_numpy() if "W" in dec.columns else np.full(dec.height, np.nan)
    vs = [N.View(rep.tables, i) for i in range(len(rep.t))]
    return Game(key, g["record"], tr.manifest, vs, dec["action"].to_numpy().astype(np.int64), W)


# --- stretches ------------------------------------------------------------------------------------


@dataclass
class Phase:
    kind: str  # neow event combat rewards chest campfire shop boss_relic map
    idx: list = field(default_factory=list)

    @property
    def first(self) -> int:
        return self.idx[0]

    @property
    def last(self) -> int:
        return self.idx[-1]


def _phase_kind(v: N.View, cur: str | None) -> str:
    if v.turn > 0:
        return "combat"
    k = v.kind
    if k == "MAP":
        return "map"
    if v.floor == 0:
        return "neow"
    if k in ("EVENT", "MATCH_GAME"):
        return "event"
    if k in ("CAMPFIRE", "SHOP", "CHEST"):
        return k.lower()
    if k == "BOSS_RELIC":
        return "boss_relic"
    if k in ("COMBAT_REWARD", "CARD_REWARD"):
        if cur in (None, "map"):
            return "chest" if v.room == "TREASURE" else "rewards"
        return "rewards" if cur == "combat" else cur
    return cur or "map"  # a deck grid and the like: the stretch that opened it


def phases(g: Game) -> list[Phase]:
    """The game's stretches (module docs). The stretch before carries its kind only within its floor: on a set without the
    afterstate nodes no map decision separates two rooms (a forced map click is no row), and a chest's reward screen must
    not read as the room before it."""
    out: list[Phase] = []
    for i, v in enumerate(g.vs):
        same = bool(out) and (v.floor, v.act) == (g.vs[out[-1].first].floor, g.vs[out[-1].first].act)
        k = _phase_kind(v, out[-1].kind if same else None)
        if not same or k != out[-1].kind:
            out.append(Phase(k))
        out[-1].idx.append(i)
    return out


# --- what a stretch did ---------------------------------------------------------------------------


def _ups(card: str) -> int:
    m = re.search(r"\+(\d*)$", card)
    return 0 if m is None else int(m.group(1) or 1)


def _base(card: str) -> str:
    return re.sub(r"\+\d*$", "", card)


@dataclass
class Facts:
    """A stretch's outcome (module docs)."""

    hp0: int
    hp1: int
    max_hp1: int
    gold0: int
    gold1: int
    dmax: int
    used: list  # potions used (their labels: a select screen's picks with them)
    discarded: list
    pot_plus: Counter
    pot_minus: Counter
    deck_plus: Counter
    deck_minus: Counter
    relic_plus: Counter
    relic_minus: Counter
    keys: list
    died: bool = False
    end: str | None = None  # the game's end on this stretch (an outcome other than DEATH and VICTORY)


def _keys(v: N.View) -> set[str]:
    return {k.title() for k in ("ruby", "emerald", "sapphire") if v.at(f"{k}_key")}


def deck_cuts(g: Game, ps: list[Phase]) -> list[int | None]:
    """The decision whose deck is the deck at each boundary of the stretches: ``cuts[j]`` before stretch ``j``,
    ``cuts[j + 1]`` after it (None where no decision shows it). The deck is observed out of combat only. Into a fight the
    boundary is the stretch's last decision when that is a map click (its action leaves the deck alone: always so under
    the afterstate nodes), else the first decision after the fight: on a set without them a room's last action (a
    smith's pick, a card taken from a reward screen that then proceeds on its own) is followed by the fight with no
    decision between, so its change shows only after the fight, and it is the room's. (A fight's own change of the deck,
    Writhing Mass's Parasite, then shows on the room before it: rare, accepted.) A fight into a fight (two boss fights
    with no decision between) leaves the deck to the second."""
    ooc = np.flatnonzero(np.array([v.turn == 0 for v in g.vs], dtype=bool))
    cuts: list[int | None] = [ps[0].first if ps and g.vs[ps[0].first].turn == 0 else None]
    for j, p in enumerate(ps):
        q = ps[j + 1] if j + 1 < len(ps) else None
        if q is None:
            cuts.append(None)
        elif g.vs[q.first].turn == 0:
            cuts.append(q.first)
        elif p.kind == "combat":
            cuts.append(cuts[-1])
        elif g.vs[p.last].kind == "MAP":
            cuts.append(p.last)
        else:
            k = int(np.searchsorted(ooc, q.first))
            cuts.append(int(ooc[k]) if k < len(ooc) else p.last)  # (no decision after a fatal fight: the room's last)
    return cuts


def facts(g: Game, ps: list[Phase], j: int, cuts: list | None = None) -> Facts:
    p = ps[j]
    q = ps[j + 1] if j + 1 < len(ps) else None
    s, e = g.vs[p.first], (g.vs[q.first] if q else None)
    last = g.vs[-1]
    oc = g.outcome()
    died = q is None and oc == "DEATH"
    rec = g.record
    if e is not None:
        hp1, max1, gold1 = e.hp, e.max_hp, e.gold
    else:
        hp1 = 0 if died else (rec["hp"] if rec.get("hp") is not None else last.hp)
        max1 = rec["max_hp"] if rec.get("max_hp") is not None else last.max_hp
        gold1 = rec["gold"] if rec.get("gold") is not None else last.gold
    used, used_names, disc = [], Counter(), Counter()
    disc_list = []
    for i in p.idx:
        a = int(g.actions[i])
        v = g.vs[i]
        if L.USE_POTION_BASE <= a < L.DISCARD_POTION_BASE:
            nm = v.potion((a - L.USE_POTION_BASE) // L.TARGETS_PER_SOURCE)
            picks, k = [], i + 1
            while k < len(g) and g.vs[k].kind in SELECT_KINDS and N.enum("select_source_kind", g.vs[k].at("select_source_kind")) == "POTION":
                ak = int(g.actions[k])
                if L.SELECT_CARD_BASE <= ak < L.CHOOSE_OPTION_BASE:
                    picks.append(g.vs[k].card(g.vs[k].cards[ak - L.SELECT_CARD_BASE]))
                k += 1
            used.append(nm + (f" ({', '.join(picks)})" if picks else ""))
            used_names[nm] += 1
        elif L.DISCARD_POTION_BASE <= a < L.SELECT_CARD_BASE:
            nm = v.potion(a - L.DISCARD_POTION_BASE)
            disc_list.append(nm)
            disc[nm] += 1
    before = Counter(s.potions())
    if e is not None:
        spent = Counter(e.potions()) + used_names + disc
        pot_plus, pot_minus = spent - before, before - spent
    else:
        pot_plus, pot_minus = Counter(), Counter()
    # the deck: out of combat only (`deck_cuts`)
    cuts = deck_cuts(g, ps) if cuts is None else cuts
    d0, d1 = cuts[j], cuts[j + 1]
    if d0 is not None and d1 is not None:
        a0, a1 = g.vs[d0].deck(), g.vs[d1].deck()
        deck_plus, deck_minus = a1 - a0, a0 - a1
    else:
        deck_plus, deck_minus = Counter(), Counter()
    if e is not None:
        r0, r1 = Counter(s.relics()), Counter(e.relics())
        relic_plus, relic_minus = r1 - r0, r0 - r1
        keys = sorted(_keys(e) - _keys(s), key=["Ruby", "Emerald", "Sapphire"].index)
    else:
        relic_plus, relic_minus, keys = Counter(), Counter(), []
    end = None if q is not None or oc in (None, "DEATH", "VICTORY") else oc
    return Facts(s.hp, hp1, max1, s.gold, gold1, max1 - s.max_hp, used, disc_list, pot_plus, pot_minus, deck_plus, deck_minus,
                 relic_plus, relic_minus, keys, died, end)


def entry_gold(g: Game, ps: list[Phase], j: int) -> int:
    """The gold the next room paid on entry, before its first decision, when no map decision separates stretch ``j`` from
    it (a set without the afterstate nodes, whose forced map click is no row): a chest's (it opens on entry: all of the
    difference from ``j``'s last decision) and Maw Bank's 12 (paid on entering any room while it works). That gold is the
    next row's; the rest of the difference stays on ``j``'s (there it is also ``j``'s own last action: an event's paid
    option, a reward screen of gold alone, which must not move). 0 when the next stretch is on the same floor, is a map
    stretch, or ``j`` is one (an afterstate set: its map stretch carries the entry's gold, module docs)."""
    p = ps[j]
    if j + 1 >= len(ps) or p.kind == "map" or ps[j + 1].kind == "map":
        return 0
    s, e = g.vs[p.first], g.vs[ps[j + 1].first]
    if (e.floor, e.act) == (s.floor, s.act):
        return 0
    if ps[j + 1].kind == "chest" and e.kind != "CHEST":  # (a closed chest, Cursed Key's, pays nothing yet)
        return e.gold - g.vs[p.last].gold
    return 12 if e.relic_active("Maw Bank") else 0


def card_offers(g: Game, p: Phase) -> dict:
    """The stretch's card offers (a reward's, Neow's, Dream Catcher's, Orrery's): offer -> the pick (a card, `BOWL`, or
    None: skipped), in the order seen; a reward item never opened counts as skipped."""
    offers: dict = {}
    for i in p.idx:
        v, a = g.vs[i], int(g.actions[i])
        if v.kind == "CARD_REWARD":
            if L.USE_POTION_BASE <= a < L.SELECT_CARD_BASE:
                continue  # (a potion at the screen: the screen stays)
            off = v.offer("OFFER_REWARD")
            pick = None
            if L.SELECT_CARD_BASE <= a < L.CHOOSE_OPTION_BASE:
                pick = v.card(v.cards[a - L.SELECT_CARD_BASE])
            elif L.CHOOSE_OPTION_BASE <= a < L.CONFIRM and v.option_kind(a - L.CHOOSE_OPTION_BASE) == "SINGING_BOWL":
                pick = BOWL
            if off not in offers or pick is not None:
                offers[off] = pick
        elif v.kind == "COMBAT_REWARD":
            for row, _ in v.option_rows("REWARD"):
                if N.raw_name("reward_type", v.opt(row, "content_id")) == "CARD":
                    offers.setdefault(v.offer("OFFER_REWARD", group=row), None)
    return {k: x for k, x in offers.items() if k}


def reward_items(g: Game, p: Phase) -> tuple[dict, Counter]:
    """The reward screen's relic, potion and key items: ``({"sapphire_partner": the relic a sapphire key stands against,
    or None}, left)``, ``left`` the items (type, name) still on the screen when the player left it: not taken."""
    screens = [i for i in p.idx if g.vs[i].kind == "COMBAT_REWARD"]
    if not screens:
        return {}, Counter()
    first, last = g.vs[screens[0]], g.vs[screens[-1]]

    def items(v: N.View, skip_row: int | None = None) -> list[tuple[str, str]]:
        out = []
        for row, _ in v.option_rows("REWARD"):
            t = N.raw_name("reward_type", v.opt(row, "content_id"))
            if row == skip_row or t in ("CARD", "GOLD", "STOLEN_GOLD"):
                continue
            out.append((t, v.option_label(row)))
        return out

    a = int(g.actions[screens[-1]])
    taken = a - L.CHOOSE_OPTION_BASE if L.CHOOSE_OPTION_BASE <= a < L.CONFIRM else None
    partner = None
    for row, _ in first.option_rows("REWARD"):
        if N.raw_name("reward_type", first.opt(row, "content_id")) == "SAPPHIRE_KEY" and first.opt(row, "p3") > 0:
            partner = first.option_label(first.opt(row, "p3") - 1)
    return {"sapphire_partner": partner}, Counter(items(last, taken))


# --- rows -----------------------------------------------------------------------------------------


def _item(priced: str) -> str:
    """A shop entry's name ("Armaments+ 58g" -> "Armaments+")."""
    return priced.rsplit(" ", 1)[0]


def _upgrades(plus: Counter, minus: Counter) -> list[tuple[str, str]]:
    """Pairs a lost card with a gained one of the same name and more upgrades (an upgrade); takes them out of both."""
    pairs = []
    for c in list(minus.elements()):
        hit = next((x for x in plus.elements() if _base(x) == _base(c) and _ups(x) > _ups(c)), None)
        if hit is not None:
            pairs.append((c, hit))
            plus[hit] -= 1
            minus[c] -= 1
    plus += Counter()  # (drops the zeros)
    minus += Counter()
    return pairs


def _effects(f: Facts, *, deck: bool = True, relics: bool = True, potions: bool = True, keys: bool = True) -> list[list[Span]]:
    """The generic outcome (what no choice of the stretch names): max HP, the deck, relics, potions, keys."""
    out: list[list[Span]] = []
    if f.dmax:
        out.append([(f"Max HP {f.dmax:+d}", "")])
    if deck:
        plus, minus = Counter(f.deck_plus), Counter(f.deck_minus)
        up = _upgrades(plus, minus)
        if up:
            out.append(_listed("Upgraded:", [(f"{a} -> {b}", "") for a, b in up]))
        if plus:
            out.append(_listed("Deck +:", [(c, "") for c in plus.elements()]))
        if minus:
            out.append(_listed("Deck -:", [(c, "") for c in minus.elements()]))
    if relics:
        if f.relic_plus:
            out.append(_listed("Relic:", [(r, "") for r in f.relic_plus.elements()]))
        if f.relic_minus:
            out.append(_listed("Relic -:", [(r, "") for r in f.relic_minus.elements()]))
    if potions:
        if f.pot_plus:
            out.append(_listed("Potion:", [(x, "") for x in f.pot_plus.elements()]))
        if f.pot_minus:
            out.append(_listed("Potion -:", [(x, "") for x in f.pot_minus.elements()]))
    if keys and f.keys:
        out.append(_listed("Key:", [(k, "") for k in f.keys]))
    return out


def _uses(f: Facts) -> list[list[Span]]:
    out = []
    if f.used:
        out.append(_listed("Potions used:", [(x, "") for x in f.used]))
    if f.discarded:
        out.append(_listed("Discarded potion:", [(x, "") for x in f.discarded]))
    return out


def _net_offers(f: Facts, offers: dict) -> None:
    """Takes what the offers' picks explain out of ``f`` (the card; Singing Bowl's max HP)."""
    for pick in offers.values():
        if pick == BOWL:
            f.dmax -= 2
        elif pick is not None and f.deck_plus[pick] > 0:
            f.deck_plus[pick] -= 1
    f.deck_plus += Counter()


def _choices(g: Game, p: Phase, kinds, forced: bool = False) -> list[str]:
    """The labels of the stretch's choices at decisions of ``kinds`` (the potion verbs left out, and the forced screens
    unless ``forced``, where an option chosen still counts: a campfire with one usable option names it)."""
    out = []
    for i in p.idx:
        v, a = g.vs[i], int(g.actions[i])
        option = L.CHOOSE_OPTION_BASE <= a < L.CONFIRM
        if v.kind in kinds and (not v.forced() or (forced and option)) and not (L.USE_POTION_BASE <= a < L.SELECT_CARD_BASE):
            out.append(v.label(a))
    return out


@dataclass
class Entry:
    """A row before the table: the stretch's act and floor, the room label, HP and gold at its end, its lines, ``span``
    the stretches it covers (its own, then those folded into it: a reward screen of gold alone, an act's start)."""

    act: int
    floor: int
    room: str
    hp: int
    max_hp: int
    gold: int
    dgold: int
    lines: list
    span: list = field(default_factory=list)
    extra: str = ""

    @property
    def phase(self) -> Phase | None:
        return self.span[0] if self.span else None


def _reward_lines(g: Game, p: Phase, f: Facts) -> list[list[Span]]:
    offers = card_offers(g, p)
    _net_offers(f, offers)
    lines = [_offered(o, pick) for o, pick in offers.items()]
    info, left = reward_items(g, p)
    pots = [(x, "") for x in f.pot_plus.elements()] + [(n, "left") for (t, n) in left.elements() if t == "POTION"]
    rels = [(x, "") for x in f.relic_plus.elements()] + [(n, "left") for (t, n) in left.elements() if t == "RELIC"]
    potion_line = _join(([_listed("Potion:", pots)] if pots else []) + _uses(f))
    lines += [ln for ln in (potion_line, _listed("Relic:", rels) if rels else []) if ln]
    keys = list(f.keys)
    for t, n in left.elements():
        if t.endswith("_KEY"):
            lines.append([("Key: ", ""), (t.split("_")[0].title(), "left")])
    for k in [k for k in keys if k in ("Emerald", "Sapphire")]:
        line = [("Key: ", ""), (k, "")]
        if k == "Sapphire" and info.get("sapphire_partner"):
            line.append((f" (instead of {info['sapphire_partner']})", ""))
        lines.append(line)
        keys.remove(k)
    f.keys = keys
    rest = _join(_effects(f, relics=False, potions=False) + ([_listed("Relic -:", [(r, "") for r in f.relic_minus.elements()])]
                                                           if f.relic_minus else [])
                 + ([_listed("Potion -:", [(x, "") for x in f.pot_minus.elements()])] if f.pot_minus else []))
    return lines + ([rest] if rest else [])


def _shop_lines(g: Game, p: Phase, f: Facts) -> list[list[Span]]:
    stock_v = next((g.vs[i] for i in p.idx if g.vs[i].cards_at("OFFER_SHOP") or g.vs[i].option_rows("SHOP_RELIC")
                    or g.vs[i].option_rows("SHOP_POTION")), None)
    bought_cards, bought_relics, bought_pots, purges = [], [], [], []
    for i in p.idx:
        v, a = g.vs[i], int(g.actions[i])
        if L.SELECT_CARD_BASE <= a < L.CHOOSE_OPTION_BASE and v.kind == "SHOP":
            r = v.cards[a - L.SELECT_CARD_BASE]
            bought_cards.append(f"{v.card(r)} {int(r[N.ctx().col['cards']['price']])}g")
        elif L.CHOOSE_OPTION_BASE <= a < L.CONFIRM and v.kind == "SHOP":
            row = a - L.CHOOSE_OPTION_BASE
            k = v.option_kind(row)
            if k == "SHOP_RELIC":
                bought_relics.append(f"{v.option_label(row)} {v.opt(row, 'p0')}g")
            elif k == "SHOP_POTION":
                bought_pots.append(f"{v.option_label(row)} {v.opt(row, 'p0')}g")
            elif k == "SHOP_PURGE":
                purges.append(v.opt(row, "p0"))
    lines: list[list[Span]] = []
    if stock_v is not None:
        price = N.ctx().col["cards"]["price"]
        cards = [f"{stock_v.card(r)} {int(r[price])}g" for r in stock_v.cards_at("OFFER_SHOP")]
        relics = [f"{stock_v.option_label(j)} {stock_v.opt(j, 'p0')}g" for j, _ in stock_v.option_rows("SHOP_RELIC")]
        pots = [f"{stock_v.option_label(j)} {stock_v.opt(j, 'p0')}g" for j, _ in stock_v.option_rows("SHOP_POTION")]

        def stock(label, have, bought):
            """The stock with the purchases starred (matched by name: a price may change in the shop, Membership Card)."""
            left = Counter(_item(x) for x in bought)
            items = []
            for x in have:
                hit = left[_item(x)] > 0
                left[_item(x)] -= hit
                items.append((x, "pick" if hit else "pass"))
            for x in bought:  # (bought, not in the first stock: a restock, The Courier)
                if left[_item(x)] > 0:
                    left[_item(x)] -= 1
                    items.append((x, "pick"))
            return _listed(label, items) if items else [(f"{label} none", "")]

        lines.append(stock("Cards:", cards, bought_cards))
        lines.append(_join([stock("Relics:", relics, bought_relics), stock("potions:", pots, bought_pots)], "; "))
    # what the purchases and the purge explain
    for bought, have in ((bought_cards, f.deck_plus), (bought_relics, f.relic_plus), (bought_pots, f.pot_plus)):
        for x in bought:
            if have[_item(x)] > 0:
                have[_item(x)] -= 1
    f.deck_plus += Counter()
    f.relic_plus += Counter()
    f.pot_plus += Counter()
    parts: list[list[Span]] = []
    if purges:
        plus, minus = Counter(f.deck_plus), Counter(f.deck_minus)
        # A lost card paired with a gained copy of more upgrades reads as an upgrade, not the purge (a shop upgrades
        # nothing, so this is the purge of a card while an upgraded copy is bought: "Upgraded:", rare and accepted).
        _upgrades(plus, minus)
        gone = list(minus.elements())
        if gone:
            parts.append(_listed("Purged:", [(c, "") for c in gone]) + [(f" ({purges[0]}g)", "")])
            f.deck_minus -= Counter(gone)
    if not (bought_cards or bought_relics or bought_pots or purges):
        parts.append([("Bought nothing" if stock_v is not None else "Left without opening the shop", "")])
    parts += _effects(f) + _uses(f)
    offers = card_offers(g, p)  # (Orrery's)
    _net_offers(f, offers)
    return lines + [_join(parts)] + [_offered(o, x) for o, x in offers.items()]


def entries(g: Game) -> list[Entry]:
    """The game's rows (module docs), before the act and floor selection."""
    ps = phases(g)
    cuts = deck_cuts(g, ps)
    fs = [facts(g, ps, j, cuts) for j in range(len(ps))]
    # The reward potions the env claimed before the reward screen: the rewards row's. A potion the fight itself gained
    # (Entropic Brew's) moves too: the stretches' boundary cannot tell the two apart.
    for j in range(len(ps) - 1):
        if ps[j].kind == "combat" and ps[j + 1].kind in ("rewards", "chest"):
            fs[j + 1].pot_plus += fs[j].pot_plus
            fs[j].pot_plus = Counter()
    out: list[Entry] = []
    bosses: Counter = Counter()
    carry = 0  # the gold of the stretches with no row since the last row, for the next row
    for j, (p, f) in enumerate(zip(ps, fs)):
        s = g.vs[p.first]
        nxt = g.vs[ps[j + 1].first] if j + 1 < len(ps) else None
        fwd = entry_gold(g, ps, j)
        f.gold1 -= fwd
        room = ROOMS.get(p.kind, p.kind)
        lines: list[list[Span]] = []
        skip = False
        if p.kind == "combat":
            room = {"BOSS": "Boss", "ELITE": "Elite", "EMERALD": "Elite"}.get(s.room, "Combat")
            if room == "Boss":
                bosses[s.act] += 1
                room = "Boss" if bosses[s.act] == 1 else f"Boss {bosses[s.act]}"
            turns = max(g.vs[i].turn for i in p.idx)
            head = [(f"{_monsters(s.alive()) or '?'} ({turns} turn{'s' * (turns != 1)}), HP {f.hp0} -> {f.hp1}", "")]
            parts = [head] + _uses(f) + _effects(f)
            if f.died:
                parts.append([("DIED", "")])
            elif f.end:
                parts.append([(f"Ended: {f.end}", "")])
            lines.append(_join(parts))
        elif p.kind in ("rewards", "chest"):
            if p.kind == "chest":
                closed = [i for i in p.idx if g.vs[i].kind == "CHEST"]  # (a closed chest: Cursed Key's choice)
                if closed and not L.CHOOSE_OPTION_BASE <= int(g.actions[closed[-1]]) < L.CONFIRM:
                    lines.append([("Left closed", "")])
            lines += _reward_lines(g, p, f)
            skip = not lines and p.kind == "rewards"  # (nothing but gold: the gold column says it)
        elif p.kind == "neow":
            offers = card_offers(g, p)
            _net_offers(f, offers)
            ch = _choices(g, p, ("NEOW",))
            head = [(" -> ".join(c[:1].upper() + c[1:] for c in ch), "")] if ch else []
            lines.append(_join([head] + _effects(f) + _uses(f)))
            lines += [_offered(o, x) for o, x in offers.items()]
        elif p.kind == "event":
            ev = N.raw_name("event", next((g.vs[i].at("event_id") for i in p.idx if g.vs[i].at("event_id") > 0), 0))
            if ev == "Spire Heart" and nxt is not None and nxt.act == 4:
                room = "Spire Heart"
                lines.append([("The keys open the door", "")])
            else:
                offers = card_offers(g, p)
                _net_offers(f, offers)
                ch = _choices(g, p, ("EVENT",))
                flips = len(_choices(g, p, ("MATCH_GAME",)))
                if flips:
                    ch.append(f"{flips} cards flipped")
                head = [(N.display("event", ev) + (": " + " -> ".join(ch) if ch else ""), "")]
                lines.append(_join([head] + _effects(f) + _uses(f)))
                lines += [_offered(o, x) for o, x in offers.items()]
        elif p.kind == "campfire":
            offers = card_offers(g, p)  # (Dream Catcher's)
            _net_offers(f, offers)
            ch = _choices(g, p, ("CAMPFIRE",), forced=True)
            lines.append(_join([[(" -> ".join(ch) or "left", "")]] + _effects(f) + _uses(f)))
            lines += [_offered(o, x) for o, x in offers.items()]
        elif p.kind == "shop":
            lines += _shop_lines(g, p, f)
        elif p.kind == "boss_relic":
            v = next((g.vs[i] for i in p.idx if g.vs[i].kind == "BOSS_RELIC"), s)
            offer = [v.option_label(j) for j, _ in v.option_rows("BOSS_RELIC")]
            pick = None
            for i in p.idx:
                a = int(g.actions[i])
                if g.vs[i].kind == "BOSS_RELIC" and L.CHOOSE_OPTION_BASE <= a < L.CONFIRM:
                    pick = g.vs[i].option_label(a - L.CHOOSE_OPTION_BASE)
            if pick is not None and f.relic_plus[pick] > 0:
                f.relic_plus[pick] -= 1
                f.relic_plus += Counter()
            lines.append(_join(([_offered(offer, pick)] if offer else []) + _effects(f) + _uses(f)))
        else:  # map (and the like): only what happened there
            parts = _uses(f) + _effects(f)
            skip = not parts and not f.end
            lines.append(_join(parts))
        if f.end and p.kind != "combat":
            lines.append([(f"Ended: {f.end}", "")])
        if f.died and p.kind != "combat":
            lines.append([("DIED", "")])
        if nxt is not None and nxt.act > s.act:
            heal = nxt.hp - g.vs[p.last].hp
            lines.append([(f"Entered Act {nxt.act}" + (f" (heal +{heal})" if heal > 0 else ""), "")])
        lines = [ln for ln in lines if ln]
        if skip:
            # A stretch with no row (a forced map click, a reward screen of gold alone). A reward screen's end is the
            # fight's row's, and so is an act's start (the heal: said there, as the bridge's boss relic row says it);
            # a map click's gold goes to the room it leads to (a chest's gold, claimed before the chest's first decision).
            if out and (p.kind == "rewards" or (nxt is not None and nxt.act > s.act)):
                e = out[-1]
                e.dgold += f.gold1 - e.gold
                e.hp, e.max_hp, e.gold = f.hp1, f.max_hp1, f.gold1
                e.lines += lines
                e.span.append(p)
            else:
                carry += f.gold1 - f.gold0
        else:
            out.append(Entry(s.act, s.floor, room, f.hp1, f.max_hp1, f.gold1, f.gold1 - f.gold0 + carry, lines or [[]], [p]))
            carry = 0
        carry += fwd
    if carry and out:  # (the gold of stretches with no row after the last row: the game's end)
        out[-1].gold += carry
        out[-1].dgold += carry
    oc = g.outcome()
    if oc == "VICTORY" and out:
        last = g.vs[-1]
        if g.record.get("heart_killed"):
            text = "Heart killed: the run is won"
        else:
            text = f"The Act {last.act} boss{'es' if bosses[last.act] > 1 else ''} beaten"
            if last.at("final_act"):
                held = sorted(_keys(last), key=["Ruby", "Emerald", "Sapphire"].index)
                text += f"; the door stays shut (keys: {', '.join(held) or 'none'}): no Heart"
            else:
                text += ": the run is won"
        e = out[-1]
        out.append(Entry(e.act, e.floor, "Victory", e.hp, e.max_hp, e.gold, 0, [[(text, "")]]))
    return out


def _values(g: Game, es: list[Entry]) -> None:
    """Each floor's W (module docs) into a row's ``extra``: the row whose stretches hold the floor's first decision out of
    combat, else the floor's last row before that decision. On a fight's row (a boss fight with no reward screen, a
    fight whose reward screen held gold alone, the last fight of a won game) that decision came after the fight: the W
    is marked "(after)"."""
    firsts: dict = {}
    for i, v in enumerate(g.vs):
        if v.turn == 0 and math.isfinite(g.W[i]) and (v.act, v.floor) not in firsts:
            firsts[(v.act, v.floor)] = i
    for (act, floor), i in firsts.items():
        rows = [e for e in es if (e.act, e.floor) == (act, floor) and e.span]
        hit = next((e for e in rows if any(i in p.idx for p in e.span)), None)
        if hit is None:
            before = [e for e in rows if e.span[0].first < i]
            hit = before[-1] if before else None
        if hit is not None:
            hit.extra = f"{g.W[i]:.3f}" + (" (after)" if hit.span[0].kind == "combat" else "")


def _bosses(g: Game, act: int) -> list[str]:
    ids = [v.at("act_boss_id") for v in g.vs if v.act == act and v.at("act_boss_id") > 0]
    return [N.display("encounter", N.raw_name("encounter", x)) for x in dict.fromkeys(ids)]


def table_rows(g: Game, es: list[Entry]):
    """The bridge's rows (`sts_bridge.summary.Row`): the floor on a block's first row, a title row where an act begins."""
    out = []
    last_act = last_floor = None
    for e in es:
        if e.act != last_act:
            bosses = _bosses(g, e.act)
            title = [(f"Act {e.act}: {DUNGEONS.get(e.act, '?')}", "")]
            if bosses:
                title.append((f" (boss{'es' if len(bosses) > 1 else ''}: {', '.join(bosses)})", ""))
            out.append(Row(None, ("", ""), e.hp, e.max_hp, e.gold, 0, [title], act=e.act))
            last_floor = None
        out.append(Row(e.floor if e.floor != last_floor else None, (e.room, ""), e.hp, e.max_hp, e.gold, e.dgold, e.lines,
                       extra=e.extra))
        last_act, last_floor = e.act, e.floor
    return out


def header(g: Game, where: str) -> str:
    rec, m, v0 = g.record, g.manifest, g.vs[0]
    parts = [f"Seed {rec['seed']}" + (f" (game {g.key})" if int(rec["seed"]) != g.key else ""), f"A{v0.at('ascension')}"]
    if v0.at("final_act"):
        parts.append("heart run")
    if rec.get("base_game") is not None:
        parts.append(f"a world of game {rec['base_game']} from t {rec.get('base_t')}")
    pol, ck = (m.get("policy") or {}).get("mode"), m.get("checkpoint") or {}
    if pol:
        name = os.path.basename(ck.get("path") or "")
        step = ck.get("global_step")
        parts.append(f"policy {pol}" + (f" ({name}" + (f", step {step}" if step else "") + ")" if name else ""))
    return ", ".join(parts) + f"; {len(g)} decisions in {where}"


def footer(g: Game, es: list[Entry]) -> str:
    rec, last = g.record, g.vs[-1]
    oc = g.outcome()
    floor, act = (es[-1].floor, es[-1].act) if es else (last.floor, last.act)  # (the last row's)
    hp = es[-1].hp if es else last.hp
    if oc is None:
        return f"Unfinished: the trace ends at floor {last.floor} in Act {last.act} ({len(g)} decisions recorded)"
    if oc == "DEATH":
        p = es[-1].phase if es else None
        fight = g.vs[p.first] if p is not None and p.kind == "combat" else None  # (a death outside a fight names none)
        return f"Died on floor {floor} in Act {act}" + (f" ({_monsters(fight.alive()) or '?'})" if fight is not None else "")
    if oc == "VICTORY" and rec.get("heart_killed"):
        return f"Victory: the Heart killed, {hp} HP (floor {floor})"
    if oc == "VICTORY" and last.at("final_act"):
        held = sorted(_keys(last), key=["Ruby", "Emerald", "Sapphire"].index)
        return f"Act {act} won without the Heart (keys: {', '.join(held) or 'none'}), {hp} HP (floor {floor})"
    if oc == "VICTORY":
        return f"Victory: Act {act} won, {hp} HP (floor {floor})"
    if oc == "ACT_END":
        return f"Act {act} won with {hp} HP (floor {floor})"
    return f"{oc} on floor {floor} in Act {act} with {hp} HP"


def transcript(dirs, *, game: int | None = None, seed: int | None = None, acts=None, floors=None, scenarios: str | None = None,
               title: str | None = None, width: int = 160, values: bool = False) -> str:
    """The game's transcript (module docs): ``dirs`` the sets to search, ``game`` its key or ``seed`` its seed, ``acts``
    the acts to show (an iterable of ints; None all), ``floors`` an inclusive ``(lo, hi)`` (None all), ``scenarios`` the
    scenarios path on this machine (default the manifest's), ``title`` a line above, ``width`` the table's width,
    ``values`` the W column."""
    tr, key, where = find_game(dirs, game, seed)
    g = load(tr, key, scenarios)
    es = entries(g)
    if values:
        _values(g, es)
    acts = None if acts is None else {int(a) for a in acts}
    keep = [e for e in es if (acts is None or e.act in acts) and (floors is None or floors[0] <= e.floor <= floors[1])]
    out = [title] if title else []
    out.append(header(g, where))
    if values:
        out.append("W: the macro critic's value the trace recorded at the floor's first decision out of combat"
                   + ("" if np.isfinite(g.W).any() else " (none recorded for this game)"))
    if keep:
        table = render(table_rows(g, keep), width=width, extra="W" if values else None)
        if table[3].startswith("+="):  # (an act's title first: one rule under the heading)
            del table[2]
        out += table
    else:
        out.append("(no rows in the acts and floors asked for)")
    out.append(footer(g, es))
    return "\n".join(out) + "\n"


def parse_floors(text: str | None) -> tuple[int, int] | None:
    """``"A-B"`` or ``"A"`` as an inclusive range."""
    if not text:
        return None
    lo, _, hi = text.partition("-")
    return int(lo), int(hi or lo)


def parse_acts(text: str | None) -> set[int] | None:
    return None if not text else {int(x) for x in text.split(",") if x.strip()}
