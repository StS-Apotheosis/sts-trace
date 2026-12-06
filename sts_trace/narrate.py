"""Readable labels for a traced game's decisions: names for the ids in the observation tables a replay regenerates
(`sts_trace.replay`) and a label for an action of the flat layout (`sts_env.layout`) at its decision. The building
blocks of `sts_trace.transcript`; a script that walks a game decision by decision uses them the same way::

    from sts_trace import narrate as N
    rep = replay(tr, games=[key], tables=N.TABLES)
    v = N.View(rep.tables, i)                 # decision i of the replay
    v.kind, v.floor, v.hp, v.deck(), v.potions(), v.forced()
    v.label(action)                           # "Bash -> Jaw Worm", "Fire Potion -> Cultist", "Shrug It Off", "Smith", ...
    N.display("monster", "GremlinThief")      # "Sneaky Gremlin"

**Names.** The env's vocabularies are the game's Java ids (`sts_env.vocab_names`: ``BookOfStabbing``, ``LiquidMemories``,
``Strike_R``); `display` shows the name the game shows: the id split at its capitals with the small words lowered ("Book
of Stabbing"), a card's ``_R`` dropped, a slime's size in parentheses ("Acid Slime (L)"), and `NAMES` where the game
names it otherwise ("Sneaky Gremlin", "Apparition", "Ominous Forge"). `NAMES` is checked against the game's own English
names (``localization/eng``) by `tests/test_transcript.py` where the decompile is on the machine; the lice, the slavers
and the bronze orb keep the words that tell them apart ("Red Louse", "Blue Slaver", "Bronze Orb": the game shows "Louse",
"Slaver", "Orb").

**Event buttons** read the game's own text (the bracketed part of the event's ``OPTIONS`` string the row's label index
names: "[Give Potion]") from the decompile (``game-src-logic/`` or ``game-src/``) or the pinned jar
(``ext-tools/desktop-1.0.jar``) when one is on this machine, read at run time and never stored (CLAUDE.md "Game source");
without them a button is "button i/n". Either way the entity the button names (We Meet Again's potion and card, Dead
Adventurer's elite: ``options.p4``/``p5``) follows it."""

from __future__ import annotations

import functools
import json
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import sts_env
from sts_env import layout as L

# The observation tables a transcript reads besides scalars and mask (the replay's ``tables``).
TABLES = ("cards", "options", "monsters", "relics", "potions")

# The game's name where the split id reads otherwise (module docs), by vocabulary.
NAMES = {
    "card": {
        "AscendersBane": "Ascender's Bane", "Ghostly": "Apparition",
        # The Silent's, the Defect's and the Watcher's cards (ids appended by the multi-character port).
        "Adaptation": "Rushdown", "All Out Attack": "All-Out Attack", "Auto Shields": "Auto-Shields", "ClearTheMind": "Tranquility",
        "Conserve Battery": "Charge Battery", "Crippling Poison": "Crippling Cloud", "Defend_B": "Defend", "Defend_G": "Defend",
        "Defend_P": "Defend", "Fasting2": "Fasting", "FollowUp": "Follow-Up", "Gash": "Claw", "Judgement": "Judgment",
        "Lockon": "Bullseye", "Night Terror": "Nightmare", "PathToVictory": "Pressure Points", "Redo": "Recursion",
        "Riddle With Holes": "Riddle with Holes", "Steam": "Steam Barrier", "Steam Power": "Overclock", "Strike_B": "Strike",
        "Strike_G": "Strike", "Strike_P": "Strike", "Turbo": "TURBO", "Underhanded Strike": "Sneaky Strike", "Undo": "Equilibrium",
        "Vengeance": "Simmering Fury", "Venomology": "Alchemize", "Well Laid Plans": "Well-Laid Plans", "Wireheading": "Foresight",
        "Wraith Form v2": "Wraith Form",
    },
    "monster": {
        "BanditBear": "Bear", "BanditChild": "Pointy", "BanditLeader": "Romeo", "Champ": "The Champ",
        "FuzzyLouseDefensive": "Green Louse", "FuzzyLouseNormal": "Red Louse", "GremlinFat": "Fat Gremlin",
        "GremlinThief": "Sneaky Gremlin", "GremlinTsundere": "Shield Gremlin", "GremlinWarrior": "Mad Gremlin",
        "Healer": "Mystic", "Maw": "The Maw", "Serpent": "Spire Growth", "SlaverBlue": "Blue Slaver", "SlaverBoss": "Taskmaster",
        "SlaverRed": "Red Slaver",
    },
    "potion": {"ElixirPotion": "Elixir", "FairyPotion": "Fairy in a Bottle", "GamblersBrew": "Gambler's Brew",
               "SteroidPotion": "Flex Potion",
               # The Silent's, the Defect's and the Watcher's potions (appended ids): the game capitalises "Of" in these two.
               "EssenceOfDarkness": "Essence Of Darkness", "PotionOfCapacity": "Potion Of Capacity"},
    "relic": {
        "Bird Faced Urn": "Bird-Faced Urn", "Boot": "The Boot", "CaptainsWheel": "Captain's Wheel", "CultistMask": "Cultist Headpiece",
        "DollysMirror": "Dolly's Mirror", "FaceOfCleric": "Face Of Cleric", "Frozen Egg 2": "Frozen Egg", "GremlinMask": "Gremlin Visage",
        "Molten Egg 2": "Molten Egg", "NeowsBlessing": "Neow's Lament", "Nloth's Gift": "N'loth's Gift", "NlothsMask": "N'loth's Hungry Face",
        "Paper Frog": "Paper Phrog", "Self Forming Clay": "Self-Forming Clay", "SlaversCollar": "Slaver's Collar", "Sling": "Sling of Courage",
        "Toxic Egg 2": "Toxic Egg", "WingedGreaves": "Wing Boots",
        # The Silent's, the Defect's and the Watcher's relics (appended ids).
        "Cables": "Gold-Plated Cables", "Paper Crane": "Paper Krane", "Snake Skull": "Snecko Skull", "Yang": "Duality",
    },
    "event": {
        "Accursed Blacksmith": "Ominous Forge", "Addict": "Pleading Vagrant", "Back to Basics": "Ancient Writing", "Beggar": "Old Beggar",
        "Bonfire Elementals": "Bonfire Spirits", "Colosseum": "The Colosseum", "Designer": "Designer In-Spire", "Drug Dealer": "Augmenter",
        "Fountain of Cleansing": "The Divine Fountain", "Ghosts": "Council of Ghosts", "Golden Wing": "Wing Statue",
        "Liars Game": "The Ssssserpent", "Nest": "The Nest", "NoteForYourself": "A Note For Yourself", "Transmorgrifier": "Transmogrifier",
        "Vampires": "Vampires(?)", "WeMeetAgain": "We Meet Again!",
    },
    # The act bosses (`scalars.act_boss_id`), as the game names the monsters.
    "encounter": {"Automaton": "Bronze Automaton", "Champ": "The Champ", "Collector": "The Collector"},
}
# Kept apart where the game shows one name for two monsters (module docs): not the game's name.
NAMES_NOT_THE_GAMES = {("monster", "FuzzyLouseDefensive"), ("monster", "FuzzyLouseNormal"), ("monster", "SlaverBlue"),
                       ("monster", "SlaverRed"), ("monster", "BronzeOrb")}
_SMALL = {"of", "the", "and", "in", "a", "to", "for", "on"}

# Neow's rewards and drawbacks (`neow_type`, `neow_drawback` ids), in a few words.
NEOW = {
    "THREE_CARDS": "choose a card", "ONE_RANDOM_RARE_CARD": "a random rare card", "REMOVE_CARD": "remove a card",
    "UPGRADE_CARD": "upgrade a card", "TRANSFORM_CARD": "transform a card", "RANDOM_COLORLESS": "choose a colorless card",
    "THREE_SMALL_POTIONS": "three potions", "RANDOM_COMMON_RELIC": "a random common relic", "TEN_PERCENT_HP_BONUS": "max HP +10%",
    "THREE_ENEMY_KILL": "Neow's Lament", "HUNDRED_GOLD": "100 gold", "RANDOM_COLORLESS_2": "choose a rare colorless card",
    "REMOVE_TWO": "remove two cards", "TRANSFORM_TWO_CARDS": "transform two cards", "ONE_RARE_RELIC": "a random rare relic",
    "THREE_RARE_CARDS": "choose a rare card", "TWO_FIFTY_GOLD": "250 gold", "TWENTY_PERCENT_HP_BONUS": "max HP +20%",
    "BOSS_RELIC": "swap the starter relic for a boss relic",
}
NEOW_DRAWBACK = {"TEN_PERCENT_HP_LOSS": "lose 10% max HP", "NO_GOLD": "lose all gold", "CURSE": "a curse",
                 "PERCENT_DAMAGE": "take 30% damage"}
PROCEED_LABEL = 23  # an EVENT row's label index for the base "[ Proceed ]" (`OptionPublic`)


@dataclass(frozen=True)
class Ctx:
    """The engine's names: ``vocab`` (vocabulary -> Java ids, a table's id ``i`` is ``vocab[i - 1]``), ``enums`` and ``col``
    (table -> column -> offset)."""

    vocab: dict
    enums: dict
    col: dict


@functools.cache
def ctx() -> Ctx:
    s = sts_env.VecEnv(1, num_threads=1).schema()
    col = {t: {c.name: c.offset for c in s.tables[t].columns} for t in ("scalars",) + TABLES}
    return Ctx(dict(sts_env.vocab_names()), dict(s.enums), col)


def display(vocab: str, raw: str) -> str:
    """The game's name for the Java id ``raw`` of ``vocab`` (module docs)."""
    got = NAMES.get(vocab, {}).get(raw)
    if got is not None:
        return got
    s = re.sub(r"_R$", "", raw)
    s = re.sub(r"_([LMS])$", r" (\1)", s)
    words = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", s).split(" ")
    return " ".join(w.lower() if i and w.lower() in _SMALL else w for i, w in enumerate(words))


def raw_name(vocab: str, i) -> str:
    """The Java id of a table's id ``i`` (1-based; 0 is none)."""
    names = ctx().vocab[vocab]
    i = int(i)
    return names[i - 1] if 0 < i <= len(names) else f"?{vocab}{i}"


def name(vocab: str, i) -> str:
    """The game's name of a table's id ``i``."""
    return display(vocab, raw_name(vocab, i))


def enum(e: str, i) -> str:
    names = ctx().enums[e]
    i = int(i)
    return names[i] if 0 <= i < len(names) else f"?{e}{i}"


def _repo() -> Path:
    return Path(__file__).resolve().parents[1]  # (the folder: its ext-tools/desktop-1.0.jar, README.md)


@functools.cache
def event_options() -> dict[str, list[str]] | None:
    """The game's event button texts (``events.json``'s ``OPTIONS`` by event id) from the decompile or the jar on this
    machine (module docs), or None."""
    root = _repo()
    text = None
    for p in (root / "game-src-logic/localization/eng/events.json", root / "game-src/localization/eng/events.json"):
        if p.is_file():
            text = p.read_text(encoding="utf-8-sig")
            break
    jar = root / "ext-tools/desktop-1.0.jar"
    if text is None and jar.is_file():
        try:
            with zipfile.ZipFile(jar) as z:
                text = z.read("localization/eng/events.json").decode("utf-8-sig")
        except (OSError, KeyError, zipfile.BadZipFile, UnicodeDecodeError):
            return None
    if text is None:
        return None
    try:
        return {k: list(v.get("OPTIONS") or []) for k, v in json.loads(text).items() if isinstance(v, dict)}
    except ValueError:
        return None


def button_text(event_raw: str, label: int) -> str | None:
    """The bracketed start of event ``event_raw``'s button ``label`` ("[Give Potion]"), or None: without the text, or a
    string that does not start with one (a transcript carries the button's name, never the game's prose)."""
    if label == PROCEED_LABEL:
        return "[Proceed]"
    opts = (event_options() or {}).get(event_raw)
    if not opts or not 0 <= label < len(opts):
        return None
    m = re.match(r"\s*(\[[^\]]*\])", opts[label])
    return m.group(1) if m else None


class View:
    """Decision ``i`` of a replay's tables (`replay.Replay.tables`, with `TABLES`): its rows and their readable parts."""

    def __init__(self, tables: dict, i: int):
        self.sc = tables["scalars"][i]
        self.mask = tables["mask"][i]
        self.cards = tables["cards"][i]
        self.options = tables["options"][i]
        self.monsters = tables["monsters"][i]
        self.relics_t = tables["relics"][i]
        self.potions_t = tables["potions"][i]
        self.c = ctx().col

    def at(self, column: str) -> int:
        return int(self.sc[self.c["scalars"][column]])

    @property
    def kind(self) -> str:
        return enum("decision_kind", self.at("decision_kind"))

    @property
    def room(self) -> str:
        return enum("room_symbol", self.at("room_kind"))

    turn = property(lambda self: self.at("turn"))
    act = property(lambda self: self.at("act"))
    floor = property(lambda self: self.at("floor"))
    hp = property(lambda self: self.at("hp"))
    max_hp = property(lambda self: self.at("max_hp"))
    gold = property(lambda self: self.at("gold"))

    def forced(self) -> bool:
        """One legal action besides the potion verbs: a screen the player only passes through (a lone Proceed, a forced
        map click: the env's afterstate nodes; the potions stay usable there)."""
        m = self.mask.astype(bool)
        return int(m.sum()) - int(m[L.USE_POTION_BASE:L.SELECT_CARD_BASE].sum()) <= 1

    # --- cards
    def card(self, row) -> str:
        cc = self.c["cards"]
        up = int(row[cc["upgrades"]])
        return name("card", row[cc["card_id"]]) + ("" if up == 0 else "+" if up == 1 else f"+{up}")

    def cards_at(self, loc: str) -> list:
        cc = self.c["cards"]
        return [r for r in self.cards if int(r[cc["card_id"]]) > 0 and enum("loc", r[cc["loc"]]) == loc]

    def deck(self) -> Counter:
        """The master deck (out of combat: the DECK rows; empty in a fight, whose observation holds the piles)."""
        cc = self.c["cards"]
        out: Counter = Counter()
        for r in self.cards_at("DECK"):
            out[self.card(r)] += max(1, int(r[cc["count"]]))
        return out

    def offer(self, loc: str = "OFFER_REWARD", group: int | None = None) -> tuple[str, ...]:
        """An offer's cards in screen order (a reward item's: ``group`` its row on the reward screen)."""
        cc = self.c["cards"]
        rows = [r for r in self.cards_at(loc) if group is None or int(r[cc["group"]]) == group]
        return tuple(self.card(r) for r in sorted(rows, key=lambda r: int(r[cc["pos"]])))

    # --- the rest
    def potions(self) -> list[str]:
        pc = self.c["potions"]
        return [name("potion", r[pc["potion_id"]]) for r in self.potions_t if int(r[pc["slot_exists"]]) and int(r[pc["potion_id"]]) > 0]

    def potion(self, slot: int) -> str:
        return name("potion", self.potions_t[slot][self.c["potions"]["potion_id"]])

    def relics(self) -> list[str]:
        rc = self.c["relics"]
        return [name("relic", r[rc["relic_id"]]) for r in self.relics_t if int(r[rc["relic_id"]]) > 0]

    def relic_active(self, relic: str) -> bool:
        """``relic`` (its display name) is held and not used up (Maw Bank after a shop's spending)."""
        rc = self.c["relics"]
        return any(name("relic", r[rc["relic_id"]]) == relic and not int(r[rc["used_up"]]) for r in self.relics_t
                   if int(r[rc["relic_id"]]) > 0)

    def monster(self, row: int) -> str:
        return name("monster", self.monsters[row][self.c["monsters"]["monster_id"]])

    def alive(self) -> list[str]:
        mc = self.c["monsters"]
        return [name("monster", r[mc["monster_id"]]) for r in self.monsters
                if int(r[mc["monster_id"]]) > 0 and int(r[mc["hp"]]) > 0 and not int(r[mc["escaping"]])]

    def option_rows(self, kind: str) -> list[tuple[int, np.ndarray]]:
        oc = self.c["options"]
        return [(j, r) for j, r in enumerate(self.options) if enum("option_kind", r[oc["kind"]]) == kind]

    def option_kind(self, row: int) -> str:
        return enum("option_kind", self.options[row][self.c["options"]["kind"]])

    def opt(self, row: int, column: str) -> int:
        return int(self.options[row][self.c["options"][column]])

    def entity(self, row: int) -> str | None:
        """The entity an EVENT row's text names (module docs), or None."""
        kind = enum("option_entity", self.opt(row, "p4"))
        vocab = {"CARD": "card", "POTION": "potion", "RELIC": "relic", "ENCOUNTER": "encounter"}.get(kind)
        if vocab is None or self.opt(row, "p5") <= 0:
            return None
        up = self.opt(row, "p6") if kind == "CARD" else 0
        return name(vocab, self.opt(row, "p5")) + ("" if up == 0 else "+" if up == 1 else f"+{up}")

    def option_label(self, row: int) -> str:
        """A readable label for option row ``row``."""
        k, cid = self.option_kind(row), self.opt(row, "content_id")
        p = [self.opt(row, f"p{i}") for i in range(7)]
        if k == "EVENT":
            raw = raw_name("event", cid)
            buttons = len(self.option_rows("EVENT"))
            text = button_text(raw, p[0]) or f"button {row + 1}/{buttons}"
            ent = self.entity(row)
            return text + (f" {ent}" if ent else "")
        if k == "NEOW":
            if cid <= 0:
                return "continue"
            t = raw_name("neow_type", cid)
            d = raw_name("neow_drawback", p[0]) if p[0] > 0 else "NONE"
            return NEOW.get(t, t.lower()) + (f" ({NEOW_DRAWBACK.get(d, d.lower())})" if d != "NONE" else "")
        if k == "REWARD":
            rt = raw_name("reward_type", cid)
            if rt in ("GOLD", "STOLEN_GOLD"):
                return f"{p[0]} gold"
            if rt == "RELIC":
                return name("relic", p[1])
            if rt == "POTION":
                return name("potion", p[2])
            return rt.replace("_", " ").title()
        if k in ("SHOP_RELIC", "BOSS_RELIC"):
            return name("relic", cid)
        if k == "SHOP_POTION":
            return name("potion", cid)
        if k == "SHOP_PURGE":
            return f"purge ({p[0]}g)"
        if k == "CAMPFIRE":
            return raw_name("campfire_option", cid).replace("Option", "")
        if k == "CHEST":
            return "open the chest"
        if k == "SINGING_BOWL":
            return "Singing Bowl"
        if k == "MAP":
            return f"map {enum('room_symbol', p[2]).title()}"
        return f"{k.lower()} {cid}"

    def label(self, a: int) -> str:
        """A readable label for action ``a`` (the flat layout) at this decision."""
        a = int(a)
        if a == L.END_TURN:
            return "End turn"
        if L.PLAY_BASE <= a < L.USE_POTION_BASE:
            h, t = divmod(a - L.PLAY_BASE, L.TARGETS_PER_SOURCE)
            return self.card(self.cards[h]) + (f" -> {self.monster(t - 1)}" if t else "")
        if L.USE_POTION_BASE <= a < L.DISCARD_POTION_BASE:
            s, t = divmod(a - L.USE_POTION_BASE, L.TARGETS_PER_SOURCE)
            return self.potion(s) + (f" -> {self.monster(t - 1)}" if t else "")
        if L.DISCARD_POTION_BASE <= a < L.SELECT_CARD_BASE:
            return "discard " + self.potion(a - L.DISCARD_POTION_BASE)
        if L.SELECT_CARD_BASE <= a < L.CHOOSE_OPTION_BASE:
            return self.card(self.cards[a - L.SELECT_CARD_BASE])
        if L.CHOOSE_OPTION_BASE <= a < L.CONFIRM:
            return self.option_label(a - L.CHOOSE_OPTION_BASE)
        if a == L.CONFIRM:
            return "confirm"
        if a == L.SKIP:
            meaning = enum("skip_meaning", self.at("skip_meaning"))
            return "skip" if meaning == "NONE" else meaning.lower()
        return f"action {a}"
