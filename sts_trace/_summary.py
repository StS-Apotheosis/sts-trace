"""The floor table `sts_trace.transcript` renders: the self-sts bridge's summary (``sts_bridge.summary``, which
tells the story of a run in the real game) without its command line, so a transcript keeps the bridge's layout.
The functions that read a bridge run's messages are unused here. The bridge's module docs follow.

A bridge run's story as one table: what happened in every room and what the agent chose,
rebuilt after the run from the real game's own messages (``messages.ndjson``).

    uv run python -m sts_bridge.summary [RUN_DIR ...] [--color auto|always|never] [--width N]

With no run directory, the newest run under ``runs/bridge/``. ``sts_bridge.launch`` prints the
table when the game has closed and writes it (without colors) to the run's ``summary.txt``.

The messages are CommunicationMod's states (``game_state``, with the game's own names) and the
commands the agent sent. The run is cut into phases (a fight, its rewards, an event, a campfire,
a shop, a chest, the boss relic); each phase's outcome is the difference between the state at its
first message and the state at the next phase's first message (HP, max HP, gold, the deck by card
``uuid``, relics and potions), and the choices are read from the commands at each screen.
Observation only: nothing here touches the agent's play.

The table: a rule between floors; HP as a bar with its numbers; in the last column one line per
item (a fight, a card offer, the potions, the relics). An offer shows its pick in bold and the
rest in gray, an item left behind is gray; without colors (``summary.txt``) the pick is
``*starred*`` and a skipped item or offer says ``(skipped)``. A card reward the agent proceeded
past without opening is such an offer too, its cards named by the bridge mod's
``selfsts.reward_cards`` (version 14; the policy reads them in its own observation).

A full run (``launch --full-run``) adds a double rule and a title line where each later act begins
(the act, its dungeon and its boss), labels A20's second Act-3 boss fight ``Boss 2``, leaves out the
Act-3 boss room's empty Proceed (it has no reward screen), and ends with the VictoryRoom's row.

A heart run (the final act on, the default; ``--act3-only`` leaves it off) shows the keys as they
come (``Key:`` on Recall's campfire row; on a reward screen the emerald key, and the sapphire key with
the relic it stands against, taken or left), the VictoryRoom's row as the door opening (all three
keys) or staying shut, Act 4's title, rest, shop, Shield and Spear (``Elite``) and the Heart
(``Boss``), and the TrueVictoryRoom's ``Heart killed`` row.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# A styled piece of text: (text, style), style a space-separated subset of _SGR's keys, a role
# (`_resolve`) or "".
Span = tuple[str, str]

_SGR = {"bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33", "magenta": "35", "cyan": "36"}

EMPTY_POTION = "Potion Slot"


@dataclass
class Phase:
    """One stretch of consecutive messages of the same kind on one floor."""

    kind: str  # neow event combat rewards chest campfire shop boss_relic map
    start: dict
    end: dict = None  # type: ignore[assignment]  # the next phase's first state (or the last)
    event_name: str = ""
    choices: list[str] = field(default_factory=list)  # event options picked (when there was a choice)
    monsters: list[str] = field(default_factory=list)
    turns: int = 0
    potions_used: list[str] = field(default_factory=list)
    potions_discarded: list[str] = field(default_factory=list)
    rewards: list[dict] | None = None  # the first reward screen's list (the offer)
    # That screen's card rewards as the bridge mod tells them (``selfsts.reward_cards``, version 14: one entry a
    # reward, its cards for a card reward, else None): what a reward the agent never opened held.
    reward_cards: list | None = None
    card_offers: dict[tuple, dict] = field(default_factory=dict)  # uuids -> {names, pick}
    relic_offer: list[str] = field(default_factory=list)
    relic_pick: str | None = None
    rest: str | None = None
    opened: bool = False
    died: bool = False

    @property
    def floor(self) -> int:
        return self.start.get("floor", 0)

    def see(self, gs: dict) -> None:
        st, ss = gs.get("screen_type"), gs.get("screen_state") or {}
        cs = gs.get("combat_state")
        if self.kind == "combat" and cs:
            if not self.monsters:
                self.monsters = [m["name"] for m in cs.get("monsters", [])]
            self.turns = max(self.turns, cs.get("turn") or 0)
        if st == "GAME_OVER" and not ss.get("victory"):
            self.died = True
        if st == "EVENT" and not self.event_name:
            self.event_name = ss.get("event_name", "")
        if st == "COMBAT_REWARD" and self.rewards is None:
            self.rewards = list(ss.get("rewards", []))
            told = (gs.get("selfsts") or {}).get("reward_cards")
            self.reward_cards = list(told) if isinstance(told, list) and len(told) == len(self.rewards) else None
        if st == "CARD_REWARD" and self.kind != "combat":
            key = tuple(c.get("uuid") for c in ss.get("cards", []))
            self.card_offers.setdefault(key, {"names": [c["name"] for c in ss.get("cards", [])], "pick": None})
        if st == "BOSS_REWARD" and not self.relic_offer:
            self.relic_offer = [r["name"] for r in ss.get("relics", [])]

    def command(self, cmd: str, gs: dict) -> None:
        """The agent's command ``cmd``, sent at state ``gs``."""
        tok = cmd.split()
        if not tok:
            return
        st, ss = gs.get("screen_type"), gs.get("screen_state") or {}
        if tok[0] == "potion" and len(tok) >= 3:
            potions = gs.get("potions") or []
            k = int(tok[2])
            name = potions[k]["name"] if k < len(potions) else f"potion {k}"
            (self.potions_used if tok[1] == "use" else self.potions_discarded).append(name)
            return
        k = int(tok[1]) if tok[0] == "choose" and len(tok) > 1 and tok[1].isdigit() else None
        if st == "CARD_REWARD" and self.kind != "combat":
            cards = ss.get("cards", [])
            offer = self.card_offers.get(tuple(c.get("uuid") for c in cards))
            if offer is None:
                return
            if k is not None:
                offer["pick"] = cards[k]["name"] if k < len(cards) else "bowl"
            elif tok[0] in ("skip", "return", "cancel", "leave"):
                offer["pick"] = "skip"
        elif st == "EVENT" and k is not None:
            options = [o for o in ss.get("options", []) if not o.get("disabled")]
            if len(options) > 1:
                label = next((o.get("label") or o.get("text", "") for o in options if o.get("choice_index") == k), "")
                self.choices.append(label.strip() or f"option {k}")
        elif st == "REST" and k is not None:
            options = gs.get("choice_list") or ss.get("rest_options") or []
            self.rest = options[k] if k < len(options) else f"option {k}"
        elif st == "CHEST" and k is not None:
            self.opened = True
        elif st == "BOSS_REWARD":
            relics = ss.get("relics", [])
            if k is not None:
                self.relic_pick = relics[k]["name"] if k < len(relics) else f"relic {k}"
            elif tok[0] in ("skip", "return", "cancel", "leave", "proceed"):
                self.relic_pick = "skip"


def _kind(gs: dict, cur: Phase | None) -> str:
    st, room = gs.get("screen_type"), gs.get("room_type") or ""
    if room == "TrueVictoryRoom":
        return "true_victory"  # the Heart's death: the cutscene, then the VictoryScreen
    if st == "GAME_OVER":
        return cur.kind if cur is not None else "combat"
    if gs.get("room_phase") == "COMBAT" or gs.get("combat_state"):
        return "combat"
    if st == "MAP":
        return "map"
    if st == "EVENT":
        return "neow" if room == "NeowRoom" else "victory" if room == "VictoryRoom" else "event"
    if st == "REST":
        return "campfire"
    if st in ("SHOP_ROOM", "SHOP_SCREEN"):
        return "shop"
    if st == "BOSS_REWARD" or st == "CHEST" and room == "TreasureRoomBoss":
        return "boss_relic"
    if st == "CHEST":
        return "chest"
    # Reward screens, grids and the like belong to the phase that opened them, except a fight's
    # rewards.
    if cur is None or cur.kind == "map":
        return "rewards" if st in ("COMBAT_REWARD", "CARD_REWARD") else "map"
    return "rewards" if cur.kind == "combat" else cur.kind


def phases(messages) -> list[Phase]:
    """The run's phases, from the bridge's messages (``messages.ndjson``'s records, in order)."""
    out: list[Phase] = []
    cur: Phase | None = None
    last: dict | None = None
    for m in messages:
        if "to_game" in m:
            if cur is not None and last is not None:
                cur.command(m["to_game"], last)
            continue
        g = m.get("from_game") or {}
        gs = g.get("game_state")
        if not g.get("in_game") or not gs:
            continue
        kind = _kind(gs, cur)
        if cur is None or kind != cur.kind or gs.get("floor") != cur.floor:
            if cur is not None:
                cur.end = gs
                out.append(cur)
            cur = Phase(kind, gs)
        cur.see(gs)
        last = gs
    if cur is not None:
        cur.end = last
        out.append(cur)
    return out


# --- the outcome of a phase ------------------------------------------------------------------


@dataclass
class Diff:
    hp: int
    max_hp: int
    gold: int
    added: list[dict]  # cards
    removed: list[dict]
    upgraded: list[tuple[dict, dict]]
    relics_added: list[str]
    relics_lost: list[str]
    potions_added: list[str]
    potions_lost: list[str]
    keys_added: list[str] = field(default_factory=list)  # the final act's keys, "Ruby" ...


def _multiset_diff(a: list[str], b: list[str]) -> tuple[list[str], list[str]]:
    ca, cb = Counter(a), Counter(b)
    return list((cb - ca).elements()), list((ca - cb).elements())


def _names(gs: dict, key: str) -> list[str]:
    return [x["name"] for x in gs.get(key, []) if x.get("id") != EMPTY_POTION]


KEYS = ("ruby", "emerald", "sapphire")


def keys_held(gs: dict) -> list[str]:
    """CommunicationMod's ``keys``: the ones held."""
    k = gs.get("keys") or {}
    return [x for x in KEYS if k.get(x)]


def diff(a: dict, b: dict) -> Diff:
    da = {c["uuid"]: c for c in a.get("deck", [])}
    db = {c["uuid"]: c for c in b.get("deck", [])}
    radd, rlost = _multiset_diff(_names(a, "relics"), _names(b, "relics"))
    padd, plost = _multiset_diff(_names(a, "potions"), _names(b, "potions"))
    return Diff(
        hp=b.get("current_hp", 0) - a.get("current_hp", 0),
        max_hp=b.get("max_hp", 0) - a.get("max_hp", 0),
        gold=b.get("gold", 0) - a.get("gold", 0),
        added=[c for u, c in db.items() if u not in da],
        removed=[c for u, c in da.items() if u not in db],
        upgraded=[(da[u], c) for u, c in db.items() if u in da and c.get("upgrades", 0) > da[u].get("upgrades", 0)],
        relics_added=radd,
        relics_lost=rlost,
        potions_added=padd,
        potions_lost=plost,
        keys_added=[k.title() for k in keys_held(b) if k not in keys_held(a)],
    )


@dataclass
class Row:
    floor: int | None  # shown on a floor's first row only
    room: Span
    hp: int
    max_hp: int
    gold: int
    dgold: int
    lines: list[list[Span]]  # the last column, one entry per line (each wraps on its own)
    act: int | None = None  # an act's title line (a full run's later acts), not a room: `lines` is the title
    extra: str = ""  # the optional column's cell (`render`'s ``extra``)
    # The win probability at the floor's end and its change from the floor before that has one, in percent (`floor_wins`;
    # `with_wins` sets it on a floor's first row): the Win column, shown when any row has one.
    win: tuple[float, float | None] | None = None


# The dungeon of each act (`act` 1-4), for a full run's act titles.
DUNGEONS = {1: "Exordium", 2: "The City", 3: "The Beyond", 4: "The Ending"}


# Besides _SGR's styles, a span may carry a role, resolved by `_resolve`: "pick" (chosen among
# alternatives: bold; *starred* without colors), "pass" (offered and passed over: gray), "left"
# (one item not taken: gray; "(skipped)" without colors), "plain" (a marker shown only without
# colors). A style may also carry a mark beside its SGR styles, which says what the span is and
# changes nothing in the table (`_resolve` drops it): "choice" (what was chosen where nothing else
# was listed: an event's option, the campfire's action, what a shop sold or removed), "name" (an
# event's or a notable fight's name) and "gone" (a card removed elsewhere). The overlay's log panel
# (`sts_bridge.recent`) colours by them.
_MARKS = frozenset({"choice", "name", "gone"})


def _resolve(spans: list[Span], color: bool) -> list[Span]:
    out: list[Span] = []
    for text, style in spans:
        if style == "pick":
            out.append((text, "bold") if color else (f"*{text}*", ""))
        elif style == "pass":
            out.append((text, "dim"))
        elif style == "left":
            out.append((text, "dim") if color else (f"{text} (skipped)", ""))
        elif style == "plain":
            if not color:
                out.append((text, ""))
        else:
            out.append((text, " ".join(s for s in style.split() if s not in _MARKS)))
    return out


def _card(c: dict) -> Span:
    return (c["name"], "red" if c.get("type") == "CURSE" else "")


def _listed(label: str, items: list[Span]) -> list[Span]:
    """``label`` and the items, repeats counted ("Strike x5")."""
    counts = Counter(items)
    out: list[Span] = [(label, "")]
    for i, (text, style) in enumerate(dict.fromkeys(items)):
        out.append((" " if i == 0 else ", ", ""))
        n = counts[(text, style)]
        out.append((text if n == 1 else f"{text} x{n}", style))
    return out


def _join(parts: list[list[Span]], sep: str = ". ") -> list[Span]:
    out: list[Span] = []
    for p in parts:
        if not p:
            continue
        if out:
            out.append((sep, ""))
        out += p
    return out


def _effects(d: Diff, potions: bool = True) -> list[list[Span]]:
    """The generic outcome: max HP, the deck, relics and potions."""
    out: list[list[Span]] = []
    if d.max_hp:
        out.append([(f"Max HP {d.max_hp:+d}", "green" if d.max_hp > 0 else "red")])
    if d.upgraded:
        out.append(_listed("Upgraded:", [(f"{a['name']} -> {b['name']}", "") for a, b in d.upgraded]))
    if d.added:
        out.append(_listed("Added:", [_card(c) for c in d.added]))
    if d.removed:
        out.append(_listed("Removed:", [(c["name"], "gone red") for c in d.removed]))
    if d.relics_added:
        out.append(_listed("Relic:", [(r, "") for r in d.relics_added]))
    if d.relics_lost:
        out.append(_listed("Lost relic:", [(r, "red") for r in d.relics_lost]))
    if potions and d.potions_added:
        out.append(_listed("Potion:", [(p, "") for p in d.potions_added]))
    if d.keys_added:
        out.append(_listed("Key:", [(k, "bold cyan") for k in d.keys_added]))
    return out


def _potion_uses(p: Phase) -> list[list[Span]]:
    out = []
    if p.potions_used:
        out.append(_listed("Potions used:", [(n, "magenta") for n in p.potions_used]))
    if p.potions_discarded:
        out.append(_listed("Discarded:", [(n, "pass") for n in p.potions_discarded]))
    return out


def _offered(names: list[str], pick: str | None) -> list[Span]:
    """An offer with the pick in bold and the rest gray (all gray when skipped)."""
    out = _listed("Offered:", [(n, "pick" if n == pick else "pass") for n in names])
    if pick == "bowl":
        out += [(". ", ""), ("Singing Bowl: Max HP +2", "pick")]
    elif pick not in names:
        out.append((" (skipped)", "plain"))
    return out


def _offer_lines(p: Phase) -> list[list[Span]]:
    """The phase's card offers (card rewards, Neow's, Dream Catcher's), one line each."""
    return [_offered(o["names"], o["pick"]) for o in p.card_offers.values()]


def _net(d: Diff, p: Phase) -> Diff:
    """``d`` without what the card offers' picks explain (the card, Singing Bowl's +2 Max HP)."""
    added = list(d.added)
    for o in p.card_offers.values():
        c = next((c for c in added if c["name"] == o["pick"]), None)
        if c is not None:
            added.remove(c)
    bowls = sum(o["pick"] == "bowl" for o in p.card_offers.values())
    return Diff(**{**d.__dict__, "added": added, "max_hp": d.max_hp - 2 * bowls})


def _monsters(names: list[str]) -> str:
    return "".join(t for t, _ in _listed("", [(n, "") for n in names])).strip()


_ROOMS = {
    "neow": ("Neow", "cyan"),
    "event": ("Event", "cyan"),
    "rewards": ("Rewards", ""),
    "chest": ("Chest", "yellow"),
    "campfire": ("Campfire", "green"),
    "shop": ("Shop", "yellow"),
    "boss_relic": ("Boss relic", "bold magenta"),
    "map": ("Map", "dim"),
    "true_victory": ("Victory", "bold green"),
}
_FIGHTS = {"MonsterRoomBoss": ("Boss", "bold red"), "MonsterRoomElite": ("Elite", "bold yellow")}


def _reward_lines(p: Phase, d: Diff) -> list[list[Span]]:
    """A reward screen's items (a fight's, a chest's): the card offers, then a line for the
    potions and one for the relics, taken in the normal color and left in gray. A card reward
    the agent proceeded past without opening its screen is an offer skipped like any other (the
    policy sees a reward's cards in its observation; the game's messages name them only through
    the bridge mod's ``selfsts.reward_cards``): its cards in gray. Without the mod's list (an
    older mod, an older run) such a reward is a line that says its cards were not recorded."""
    lines: list[list[Span]] = []
    told: set[tuple] = set()
    for i, r in enumerate(p.rewards or []):
        held = p.reward_cards[i] if p.reward_cards and r.get("reward_type") == "CARD" else None
        if not held:
            continue
        key = tuple(c.get("uuid") for c in held)
        told.add(key)
        offer = p.card_offers.get(key) or {"names": [c["name"] for c in held], "pick": None}
        lines.append(_offered(offer["names"], offer["pick"]))
    lines += [_offered(o["names"], o["pick"]) for key, o in p.card_offers.items() if key not in told]
    cards = sum(1 for r in p.rewards or [] if r.get("reward_type") == "CARD")
    lines += [[("Card reward skipped (cards not recorded)", "dim")]] * max(0, cards - len(lines))
    nd = _net(d, p)
    relics, potions = list(nd.relics_added), list(nd.potions_added)
    got: dict[str, list[Span]] = {"POTION": [], "RELIC": []}
    other: list[list[Span]] = []
    keys = set(nd.keys_added)
    for r in p.rewards or []:
        t = r.get("reward_type")
        if t in ("EMERALD_KEY", "SAPPHIRE_KEY"):
            # The final act's keys: the burning elite's emerald, a chest's sapphire against its relic.
            name = t.split("_")[0].title()
            took = name in keys
            keys.discard(name)
            line: list[Span] = [("Key: ", ""), (name, "bold cyan" if took else "left")]
            if t == "SAPPHIRE_KEY" and (r.get("link") or {}).get("name"):
                line.append((f" (instead of {r['link']['name']})", "dim"))
            other.append(line)
        elif t in got:
            name = r["relic" if t == "RELIC" else "potion"]["name"]
            pool = relics if t == "RELIC" else potions
            took = name in pool
            if took:
                pool.remove(name)
            got[t].append((name, "" if took else "left"))
        elif t not in ("GOLD", "STOLEN_GOLD", "CARD"):
            other.append([(str(t).replace("_", " ").title(), "")])
    potion_line = _join(([_listed("Potion:", got["POTION"])] if got["POTION"] else []) + _potion_uses(p))
    lines += [ln for ln in (potion_line, _listed("Relic:", got["RELIC"]) if got["RELIC"] else []) if ln]
    rest = Diff(0, nd.max_hp, 0, nd.added, nd.removed, nd.upgraded, relics, nd.relics_lost, potions, [], sorted(keys))
    lines += other + [ln for ln in [_join(_effects(rest))] if ln]
    return lines


def _act(gs: dict) -> int:
    return gs.get("act") or 1


def _act_title(gs: dict) -> Row:
    """A later act's title row (module docs): the act, its dungeon and its boss."""
    act = _act(gs)
    title: list[Span] = [(f"Act {act}", "bold"), (f": {DUNGEONS.get(act, '?')}", "bold")]
    if gs.get("act_boss"):
        title.append((f" (boss: {gs['act_boss']})", ""))
    return Row(None, ("", ""), gs.get("current_hp", 0), gs.get("max_hp", 0), gs.get("gold", 0), 0, [title], act=act)


def rows(ps: list[Phase]) -> list[Row]:
    out: list[Row] = []
    last_floor = None
    last_act = 1
    bosses: dict[int, int] = {}  # boss fights so far per act (A20's second Act-3 boss)
    for p in ps:
        d = diff(p.start, p.end)
        room = _ROOMS.get(p.kind, (p.kind, ""))
        lines: list[list[Span]] = []
        if p.kind == "combat":
            room = _FIGHTS.get(p.start.get("room_type") or "", ("Combat", ""))
            if room[0] == "Boss":
                bosses[_act(p.start)] = bosses.get(_act(p.start), 0) + 1
                if bosses[_act(p.start)] > 1:
                    room = ("Boss 2", room[1])
            style = "name bold" if room[0] in ("Boss", "Elite") else ""
            turns = f" ({p.turns} turn{'s' * (p.turns != 1)})"
            parts = [[(_monsters(p.monsters) or "?", style), (turns, "dim")]] + _potion_uses(p)
            # A potion gone without a command (Fairy in a Bottle).
            _, gone = _multiset_diff(p.potions_used + p.potions_discarded, d.potions_lost)
            if gone:
                parts.append(_listed("Potions consumed:", [(n, "magenta") for n in gone]))
            parts += _effects(d, potions=False)
            if p.died:
                parts.append([("DIED", "bold red")])
            lines.append(_join(parts))
        elif p.kind == "rewards" and p.rewards is None and not p.card_offers and \
                p.start.get("screen_type") == "COMPLETE" and p.start.get("room_type") == "MonsterRoomBoss":
            # The Act-3 boss room: no reward screen, only its Proceed (on to A20's second boss or
            # the VictoryRoom). A row only for what happened there (a potion).
            parts = _potion_uses(p) + _effects(d)
            if not parts:
                continue
            lines.append(_join(parts))
        elif p.kind == "rewards":
            lines += _reward_lines(p, d)
        elif p.kind == "victory" and _act(p.end) == 4:
            # SpireHeart's pages, then the door (the three keys): Act 4 follows.
            room = ("Spire Heart", "bold cyan")
            lines.append([("The keys open the door", "bold cyan")])
        elif p.kind == "victory":
            room = ("Victory", "bold green")
            final = (p.start.get("selfsts") or {}).get("final_act") or keys_held(p.start)
            lines.append([("The Heart: the run is won", "bold green")])
            if final:  # a heart run without all three keys: the door stays shut
                held = keys_held(p.start)
                lines.append([(f"The door stays shut (keys: {', '.join(k.title() for k in held) or 'none'})", "dim")])
        elif p.kind == "true_victory":
            lines.append([("Heart killed: the run is won", "bold green")])
        elif p.kind == "chest":
            lines += [[("Skipped", "dim")]] if not p.opened else []
            lines += _reward_lines(p, d) or ([[("Opened", "")]] if p.opened else [])
        elif p.kind in ("neow", "event"):
            head: list[Span] = []
            if p.kind == "event":
                head.append((p.event_name or "?", "name bold"))
            # Match and Keep's face-down cards are labelled cardN: count the flips instead.
            choices = [c for c in p.choices if not re.fullmatch(r"card\d+", c)]
            flips = len(p.choices) - len(choices)
            if flips:
                choices = [f"{flips} cards flipped"]
            if choices:
                head += [(": " if head else "", "")] + [(" -> ".join(choices), "choice")]
            # An effect the chosen option's label already states (Neow's "Max HP +7").
            said = " ".join(p.choices).lower()
            effects = [e for e in _effects(_net(d, p)) if "".join(t for t, _ in e).lower() not in said]
            lines.append(_join([head] + effects + _potion_uses(p)))
            lines += _offer_lines(p)
        elif p.kind == "campfire":
            lines.append(_join([[((p.rest or "left").title(), "choice bold")]] + _effects(_net(d, p)) + _potion_uses(p)))
            lines += _offer_lines(p)  # Dream Catcher's
        elif p.kind == "shop":
            nd = _net(d, p)
            bought = [(t, s or "choice") for t, s in map(_card, nd.added)] + \
                [(x, "choice") for x in nd.relics_added + nd.potions_added]
            parts = [[(f"Spent {-d.gold} gold", "")]] if d.gold < 0 else []
            if nd.removed:
                parts.append(_listed("Removed:", [(c["name"], "choice red") for c in nd.removed]))
            if bought:
                parts.append(_listed("Bought:", bought))
            if not bought and not nd.removed:
                parts.append([("Bought nothing", "dim")])
            parts += _effects(Diff(0, nd.max_hp, 0, [], [], nd.upgraded, [], nd.relics_lost, [], []))
            lines.append(_join(parts + _potion_uses(p)))
            lines += _offer_lines(p)
        elif p.kind == "boss_relic":
            rest = Diff(**{**d.__dict__, "relics_added": [r for r in d.relics_added if r != p.relic_pick]})
            if p.relic_offer:
                pick = None if p.relic_pick == "skip" else p.relic_pick
                lines.append(_join([_offered(p.relic_offer, pick)] + _effects(rest)))
            else:
                lines.append(_join([[("Chest not opened", "dim")]] + _effects(rest)))
        elif p.kind == "map":
            uses = _potion_uses(p)
            if not uses:
                continue
            lines.append(_join(uses + _effects(d, potions=False)))
        else:
            lines.append(_join(_effects(d)))
        if (p.end.get("act") or 1) > (p.start.get("act") or 1):
            lines.append([(f"Entered Act {p.end['act']} (heal)", "dim")])
        if _act(p.start) > last_act:
            out.append(_act_title(p.start))
            last_floor = None
        last_act = max(last_act, _act(p.start))
        floor = p.floor if p.floor != last_floor else None
        last_floor = p.floor
        end = p.end
        out.append(Row(floor, room, end.get("current_hp", 0), end.get("max_hp", 0), end.get("gold", 0), d.gold,
                       [ln for ln in lines if ln] or [[]]))
    return out


# --- the win probability at each floor's end ----------------------------------------------------


def floor_wins(points) -> dict[int, tuple[float, float | None]]:
    """The win probability at each floor's end, from the win-probability series' points (``w.ndjson``'s lines, or the
    run's as it goes: `sts_bridge.wtrack`): W at the map screen shown after the floor (the last such point of a floor;
    the points inside a fight and the run's end are other kinds), with its change from the floor before that has one.
    Both in percent, rounded as the game's panel shows them (one decimal): ``{floor: (percent, change or None)}``. A
    floor with no map screen after it (a boss's, the last) has no entry."""
    last: dict[int, float] = {}
    for p in points:
        try:
            if p.get("kind", "map") == "map":
                last[int(p["floor"])] = round(100.0 * float(p["p"]), 1)
        except (AttributeError, KeyError, TypeError, ValueError):  # (a line that is no point: not an object, a key short)
            continue
    out: dict[int, tuple[float, float | None]] = {}
    prev = None
    for f in sorted(last):
        out[f] = (last[f], None if prev is None else round(last[f] - prev, 1))
        prev = last[f]
    return out


def win_text(win: tuple[float, float | None]) -> tuple[str, str]:
    """A floor's win probability and its change as text (``94.8%``, ``+9.8``; no change, or none to tell: empty)."""
    p, d = win
    return f"{p:.1f}%", f"{d:+.1f}" if d else ""


def with_wins(rs: list[Row], wins: dict[int, tuple[float, float | None]]) -> list[Row]:
    """The rows with each floor's win probability on its first row (`Row.win`)."""
    for r in rs:
        if r.act is None and r.floor is not None and r.floor in wins:
            r.win = wins[r.floor]
    return rs


# --- rendering ---------------------------------------------------------------------------------


def _paint(text: str, style: str, color: bool) -> str:
    if not color or not style or not text.strip():
        return text
    codes = ";".join(_SGR[s] for s in style.split())
    return f"\x1b[{codes}m{text}\x1b[0m"


def _wrap(spans: list[Span], width: int) -> list[list[Span]]:
    """Greedy word wrap of styled text into lines of at most ``width`` characters. A piece with
    no space before it stays with the word it follows (the comma after a styled item never
    starts a line)."""
    words: list[tuple[str, str, bool]] = []  # (word, style, space before)
    space = False
    for text, style in spans:
        parts = text.split(" ")
        for i, w in enumerate(parts):
            if i > 0:
                space = True
            if w:
                words.append((w, style, space))
                space = False
    units: list[list[tuple[str, str, bool]]] = []  # the words with no space between them
    for word in words:
        if word[2] or not units:
            units.append([word])
        else:
            units[-1].append(word)
    lines: list[list[Span]] = [[]]
    n = 0
    for unit in units:
        if n and n + (1 if unit[0][2] else 0) + sum(len(w) for w, _, _ in unit) > width:
            lines.append([])
            n = 0
        for w, style, sp in unit:
            line = lines[-1]
            gap = " " if sp and n else ""
            if line and line[-1][1] == style:  # one run per style
                line[-1] = (line[-1][0] + gap + w, style)
            else:
                if gap:
                    line.append((gap, ""))
                line.append((w, style))
            n += len(gap) + len(w)
    return lines


def _plain_len(spans: list[Span]) -> int:
    return sum(len(t) for t, _ in spans)


_EIGHTHS = " ▏▎▍▌▋▊▉"
BAR = 10  # the HP bar's cells


def hp_bar(hp: int, max_hp: int, cells: int = BAR) -> list[Span]:
    """HP as a bar of ``cells`` block characters (eighths), green above half, yellow above a
    quarter, red below; the empty part in gray."""
    frac = max(0.0, min(1.0, hp / max_hp)) if max_hp > 0 else 0.0
    eighths = round(frac * cells * 8) or (1 if hp > 0 else 0)
    full, part = divmod(eighths, 8)
    filled = "█" * full + (_EIGHTHS[part] if part else "")
    style = "green" if frac >= 0.5 else "yellow" if frac >= 0.25 else "red"
    return [(filled, style), ("░" * (cells - len(filled)), "dim")]


def render(rs: list[Row], color: bool = False, width: int = 160, extra: str | None = None) -> list[str]:
    """The table's lines, at most ``width`` characters wide (the last column wraps), with a rule
    between floors and a double rule above a later act's title line (`Row.act`). A floor's later
    rows leave the HP column empty while HP is unchanged. With ``extra`` (its heading), a column
    after Gold holds the rows' `Row.extra`, right-aligned (a trace transcript's critic values,
    `sts_trace.transcript`). With a win probability on any row (`Row.win`), a Win column after HP: the value at
    the floor's end and, coloured, its change from the floor before."""
    rooms = [r for r in rs if r.act is None]
    prev = [None] + rs[:-1]
    hp_cells = [[] if r.act is not None or r.floor is None and q is not None and (r.hp, r.max_hp) == (q.hp, q.max_hp)
                else hp_bar(r.hp, r.max_hp) + [(f"{r.hp}/{r.max_hp}".rjust(8), "")] for r, q in zip(rs, prev)]
    gold_cells = [[] if r.act is not None else [(str(r.gold).rjust(4), ""), (" ", ""),
                  (f"{r.dgold:+d}".rjust(5) if r.dgold else " " * 5, "yellow")] for r in rs]
    extra_cells = [[(r.extra, "")] if r.act is None and r.extra else [] for r in rs]
    wins = any(r.win is not None for r in rooms)
    win_cells = []
    for r in rs:
        if r.act is not None or r.win is None:
            win_cells.append([])
            continue
        value, change = win_text(r.win)
        win_cells.append([(value.rjust(6), ""), (" ", ""), (change.rjust(5), "green" if (r.win[1] or 0) > 0 else "red")])
    texts = [[_resolve(ln, color) for ln in r.lines] for r in rs]
    heads = ["Floor", "Room", "HP"] + (["Win"] if wins else []) + ["Gold"] + ([extra] if extra else []) + ["What happened"]
    w = [
        max([len("Floor")] + [len(str(r.floor)) for r in rooms if r.floor is not None]),
        max([len("Room")] + [len(r.room[0]) for r in rooms]),
        max([len("HP")] + [_plain_len(c) for c in hp_cells]),
    ]
    if wins:
        w.append(max([len("Win")] + [_plain_len(c) for c in win_cells]))
    w.append(max([len("Gold")] + [_plain_len(c) for c in gold_cells]))
    if extra:
        w.append(max([len(extra)] + [_plain_len(c) for c in extra_cells]))
    fixed = sum(w) + 3 * len(w) + 4  # "| " + " | " between the columns + " |"
    longest = max([len(heads[-1])] + [_plain_len(ln) for t, r in zip(texts, rs) if r.act is None for ln in t])
    w.append(max(24, min(longest, width - fixed)))
    rule = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    right = [True, False, False] + ([False] if wins else []) + [False] + ([True] if extra else []) + [False]
    inner = len(rule) - 4  # a title line spans the columns

    def line(cells: list[list[Span]], right: list[bool]) -> str:
        out = []
        for c, x, r in zip(cells, w, right):
            pad = " " * (x - _plain_len(c))
            body = "".join(_paint(t, s, color) for t, s in c)
            out.append(pad + body if r else body + pad)
        return "| " + " | ".join(out) + " |"

    lines = [rule, line([[(h, "bold")] for h in heads], [False] * len(heads)), rule]
    for i, (r, hp, wc, gold, xc, text) in enumerate(zip(rs, hp_cells, win_cells, gold_cells, extra_cells, texts)):
        if r.act is not None:
            lines.append(rule.replace("-", "="))
            for piece in [piece for ln in text for piece in _wrap(ln, inner)] or [[]]:
                body = "".join(_paint(t, s, color) for t, s in piece)
                lines.append("| " + body + " " * (inner - _plain_len(piece)) + " |")
            lines.append(rule.replace("-", "="))
            continue
        if i and r.floor is not None and rs[i - 1].act is None:
            lines.append(rule)
        wrapped = [piece for ln in text for piece in _wrap(ln, w[-1])] or [[]]
        floor = [(str(r.floor), "bold")] if r.floor is not None else []
        lines.append(line([floor, [r.room], hp] + ([wc] if wins else []) + [gold] + ([xc] if extra else []) + [wrapped[0]], right))
        for more in wrapped[1:]:
            lines.append(line([[]] * (len(w) - 1) + [more], right))
    lines.append(rule)
    return lines


def _header(job: dict) -> list[Span]:
    if not job:
        return []
    model = Path(job.get("model") or "").name
    policy = job.get("policy", "?") + (f" ({model})" if job.get("policy") == "net" and model else "")
    run = ", full run" if job.get("stop") == "none" else ""
    run += ", heart run (the final act on)" if job.get("final_act") else ""
    # O6 (launch --o6, until R-SHARD on 2026-10-07): Prismatic Shard left out of the real game's
    # relic pools; a run recorded then still says so.
    run += ", O6 (no Prismatic Shard)" if job.get("o6") else ""
    if job.get("policy") == "net" and job.get("search") and job.get("search") != "off":
        st = job.get("search_settings") or {}
        chains = f", chains {st['chains']}" if st.get("chains") not in (None, "step") else ""
        run += f", search {job['search']} (K {st.get('macro_k', '?')}, combat K {st.get('combat_k') or 1}{chains}, beta {st.get('beta', '?')})"
    return [("Seed ", ""), (str(job.get("seed")), "bold"), (f", A{job.get('ascension')}{run}, policy {policy}", "")]


def _adopted(result: dict) -> list[Span]:
    """The footer's word on a run whose shadow adopted the game's state (`sts_bridge.recover`): after losing track (a
    recovered run, never to be read as a clean one), and as scheduled by ``--recover-adopt-every`` (the verification
    option: the run was in step), counted apart."""
    adoptions = result.get("adoptions") or []
    n = result.get("adopted") or len(adoptions)
    scheduled = sum(1 for a in adoptions if isinstance(a, dict) and a.get("why") == "adopt_every")
    lost = n - scheduled
    out: list[Span] = []
    if lost:
        out.append((f". Recovered: the shadow adopted the game's state {lost} time{'s' if lost != 1 else ''} after losing "
                    "track (recover.ndjson)", "yellow"))
    if scheduled:
        out.append((f". The shadow adopted the game's state {scheduled} time{'s' if scheduled != 1 else ''} as scheduled "
                    "(--recover-adopt-every, the run in step)", "cyan"))
    return out


def _footer(result: dict | None, ps: list[Phase]) -> list[Span]:
    if not result:
        return [("No result: the game closed or timed out before the agent finished", "bold red")]
    if not result.get("ok"):
        return [("Stopped: ", "bold red"), (str(result.get("why")), "red")] + _adopted(result)
    outcome, floor, hp = result.get("outcome"), result.get("floor"), result.get("hp")
    if outcome == "ACT_END":
        boss = next((p for p in reversed(ps)
                     if p.kind == "combat" and p.start.get("room_type") == "MonsterRoomBoss"), None)
        act = boss.start.get("act", 1) if boss else 1
        out: list[Span] = [(f"Act {act} won", "bold green"), (f" with {hp} HP (floor {floor})", "")]
    elif outcome == "DEATH":
        fight = next((p for p in reversed(ps) if p.kind == "combat"), None)
        act = result.get("act") or 1  # a full run's
        out = [(f"Died on floor {floor}" + (f" in Act {act}" if act > 1 else ""), "bold red")]
        out += [(f" ({_monsters(fight.monsters)})", "")] if fight else []
    elif outcome == "VICTORY" and result.get("heart_killed"):
        out = [("Victory", "bold green"), (f": the Heart killed, {hp} HP (floor {floor})", "")]
    elif outcome == "VICTORY":
        # The VictoryRoom: after the Act-3 boss, after both at A20 (two boss fights in Act 3).
        two = sum(p.kind == "combat" and p.start.get("room_type") == "MonsterRoomBoss" and _act(p.start) == 3
                  for p in ps) > 1
        out = [("Victory", "bold green"),
               (f": the Act 3 boss{'es' if two else ''} beaten, {hp} HP (floor {floor})", "")]
        if result.get("final_act"):
            held = result.get("keys") or []
            out.append((f"; the door stays shut (keys: {', '.join(k.title() for k in held) or 'none'})", ""))
    else:
        out = [(f"{outcome} on floor {floor} with {hp} HP", "bold yellow")]
    out += _adopted(result)
    taken = result.get("free_kills_taken")
    if taken:
        out.append((f". The bridge took {len(taken)} free kill{'s' if len(taken) != 1 else ''} the network passed up",
                    "cyan"))
    search = result.get("search")
    if search and search.get("searched"):
        out.append((f". The search played {search['searched']} decisions ({search.get('seconds', 0):.0f} s), "
                    f"{search.get('changed', 0)} of them other than the network's pick"
                    + (f"; {search['failures']} fell back to the network" if search.get("failures") else ""), "cyan"))
    pred = result.get("predicted")
    if pred:
        same = pred.get("terminal") == outcome and pred.get("floor") == floor and pred.get("hp") == hp
        if same:
            out.append((". The simulator predicted exactly this.", "green"))
        else:
            said = f"{pred.get('terminal')} on floor {pred.get('floor')} with {pred.get('hp')} HP"
            out.append((f". The simulator predicted {said}.", "yellow"))
    return out


def summarize(run_dir: Path, color: bool = False, width: int = 160) -> str:
    """The run's summary: a header line, the table (with a Win column where the run recorded its win-probability
    series, ``w.ndjson``), the outcome."""
    run_dir = Path(run_dir)
    msgs = []
    with open(run_dir / "messages.ndjson") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    msgs.append(json.loads(line))
                except json.JSONDecodeError:
                    break  # a line cut off by a killed game
    ps = phases(msgs)
    job = _read(run_dir / "job.json")
    result = _read(run_dir / "result.json")
    out = []
    head = _header(job)
    if head:
        out.append("".join(_paint(t, s, color) for t, s in head))
    # The win probability at each floor's end (`floor_wins`), where the run recorded its series.
    points = []
    try:
        with open(run_dir / "w.ndjson") as f:
            for line in f:
                try:
                    points.append(json.loads(line))
                except json.JSONDecodeError:
                    break
    except OSError:
        pass
    out += render(with_wins(rows(ps), floor_wins(points)), color=color, width=width)
    out.append("".join(_paint(t, s, color) for t, s in _footer(result, ps)))
    return "\n".join(out) + "\n"


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def use_color(stream) -> bool:
    return stream.isatty() and not os.environ.get("NO_COLOR") and os.environ.get("TERM") != "dumb"


def report(run_dir: Path, stream=None) -> None:
    """``launch``'s end of run: the table to ``stream`` (stdout), and to ``summary.txt``."""
    stream = stream or sys.stdout
    run_dir = Path(run_dir)
    if not (run_dir / "messages.ndjson").exists():
        return
    (run_dir / "summary.txt").write_text(summarize(run_dir))
    color = use_color(stream)
    width = shutil.get_terminal_size((160, 24)).columns if stream.isatty() else 160
    stream.write("\n" + summarize(run_dir, color=color, width=width))
    stream.flush()

