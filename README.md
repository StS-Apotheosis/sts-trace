# sts-trace

This repo is a set of analysis scripts and tools, designed to work with recordings of [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis)'s runs.

In addition to the sequence of game states and actions taken in each run, the recording also contains, for each state *s* encountered in the run:

  - the network's policy of each action *a* available at *s*, i.e., the probabilities *π(a|s)*


Some use cases include:

- **Data Analysis**: Analyze Apotheosis runs and collect fun stats. Examples:
  - Win percentage, loss percentage by act/boss
  - Pick rates for cards, relics
  - Any other ad hoc data analysis

- **Distillation**: Train your own network on Apotheosis's labels.


# Quick Start and Examples
Please install [uv](https://docs.astral.sh/uv/) first. Then:
```
git clone https://github.com/StS-Apotheosis/sts-trace.git
cd sts-trace
uv sync                   # numpy, polars, huggingface_hub, the engine, this package
```

Then, try out these example scripts, which (except for `00_first_look.py` and `05_play_your_bot.py`, which generates new data locally)
fetch the [raw data](https://huggingface.co/datasets/StS-Apotheosis/Greedy5M-001) and print some summary statistics:

```
uv run guides/00_first_look.py
uv run guides/01_win_rates.py
uv run guides/02_card_picks.py
uv run guides/03_state_and_actions.py
uv run guides/04_distill_data.py
uv run guides/05_play_your_bot.py
```

| Example script | What it does |
|---|---|
| `00_first_look.py` | Play some new random seeds and replay them to dump their data. Serves as a showcase of the library. |
| `01_win_rates.py` | Compute the win rate and loss statistics |
| `02_card_picks.py` | Compute card reward pick rates (picked / offered) |
| `03_state_and_actions.py` | Sample one state from the recording, dumping it as JSON |
| `04_distill_data.py` | Get the network's inputs and outputs as numpy arrays, for training your own model. The script contains an example logistic regression. |
| `05_play_your_bot.py` | Evaluate your network (its decisions as a function of publicly available state) and report its win rate |
| `06_train_a_network.py` | Train a network on Apotheosis's labels (i.e., distillation) and report its win rate |

The above example scripts use a small part of the data. To run the scripts on more shards of the data, use, e.g.
```
uv run guides/01_win_rates.py --parts p00      # use one shard (p00 is the default)
uv run guides/01_win_rates.py --parts p00,p01  # use two shards instead of one
uv run guides/01_win_rates.py --parts p00-p09  # use a range of shards (both ends included)
uv run guides/01_win_rates.py --parts all      # use all available data (500 shards, about 117 GB)
```

# Train Your Own Network
`06_train_a_network.py` trains a new network by using Apotheosis's labels as label data, i.e., by distilling Apotheosis.
You may run it on your own machine, or rent a box on the cloud.

To get started:
```
uv sync --group train                                   # installs PyTorch
uv run guides/06_train_a_network.py --parts p00-p09 --size large  # sizes: tiny/small/medium/large/xlarge
```

The above command trains on the first 100,000 runs and achieves the following win rates after training for **30 minutes on a single 5090 GPU**. (This costs less than $1 on vast.ai.) Use `--all` to train on all 5,000,000 runs instead (a download of about 117 GB).
| `--size` | Parameter Count | Act 4 Win Rate | Act 1 Win Rate | Act 3 Win Rate |
|---|---|---|---|---|
| tiny | 55k | 0.0% | 15.4% | 0.0% |
| small | 207k | 1.8% | 43.4% | 4.6% |
| medium | 1.4M | 24.6% | 79.4% | 37.2% |
| large| 4.7M | 41.2% | 87.6% | 56.0% |
| xlarge | 12.6M | 45.6% | 87.0% | 59.6% |

Win rates are measured over 500 evaluation runs.

# Raw Data
The raw data is found on Hugging Face, at the [StS-Apotheosis/Greedy5M-001](https://huggingface.co/datasets/StS-Apotheosis/Greedy5M-001) repository.

As of 2026-12-08, **5,000,000 runs** are available (500 shards of 10,000 runs each, about 117 GB in total). If your use-case would benefit from having more data, please file an issue and I could generate more data - no guarantees though!

# Enjoy!
Please file bug reports or requests for more data. Cheers.

# Everything below is LLM generated

Read and replay **trace sets**: recorded games of Slay the Spire (the Ironclad, from Neow) played on the self-sts
engine, the simulator behind [Apotheosis](https://github.com/StS-Apotheosis/Apotheosis). A set stores each game's seed
and its full action log, a row per decision, and the policy that chose each action, as log-probabilities over the
legal actions. Everything else, the cards in hand, the monsters' intents, the map, is regenerated exactly by replaying the
game on the engine.

**The data.** The games are published as collections on Hugging Face (the first:
[StS-Apotheosis/Greedy5M-001](https://huggingface.co/datasets/StS-Apotheosis/Greedy5M-001), greedy games of the
champion network of Apotheosis, in parts of 10,000 games), which the starter guides below
download for you. You can also record your own sets (guide 00 plays random games); every call shown here works the
same on both.

## Installing

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/):

    git clone https://github.com/StS-Apotheosis/sts-trace.git
    cd sts-trace
    uv sync                   # numpy, polars, huggingface_hub, the engine, this package
    uv run pytest -q tests    # about a minute

The engine (`self-sts-engine`, the Python module `sts_env`) installs as a prebuilt wheel from the Apotheosis release
v1.2.0, so no Rust or C compiler is needed. Wheels exist for Windows x64, macOS (Apple silicon and Intel) and Linux
x86_64. With pip instead of uv, install your platform's wheel first, then this folder:

    pip install https://github.com/StS-Apotheosis/Apotheosis/releases/download/v1.2.0/self_sts_engine-1.2.0-cp311-abi3-<tag>.whl
    pip install -e .

with `<tag>` one of `win_amd64`, `macosx_11_0_arm64`, `macosx_10_12_x86_64`,
`manylinux2014_x86_64.manylinux_2_17_x86_64` (the release page lists them). On another platform, build the engine from
the Apotheosis repository's `engine/` (Rust and a C compiler; its README) and install this folder with pip.

## Quick start

    uv run guides/00_first_look.py

plays three games with a random legal action at every decision, writes them as a set, then reads it back: the
manifest, the games, one game's first decisions with readable labels, its replay, its transcript (a table of the game
floor by floor, with the card rewards offered and the pick starred). Pass `--out DIR` to keep the set.

## Starter guides

Short scripts in `guides/` that each do one useful thing and show the library at work; read them top to bottom, run
them with `uv run guides/NN_name.py`, and copy what you need. Each prints plain text or JSON.

| Guide | What it does |
|---|---|
| `00_first_look.py` | Plays a few random games, records them as a set and reads it back: the files, a replay, a transcript. |
| `01_win_rates.py` | The win rate (the Heart killed), the losses by act, by boss and by encounter, and each encounter's loss rate (the replay shows every fight). |
| `02_card_picks.py` | Card reward pick rates (picked / offered) overall and by act, skips and Singing Bowl apart. |
| `03_state_and_actions.py` | One combat and one out-of-combat decision as JSON: the public state (what the player sees), the hidden state (the draw order, the random streams, the seed, unrevealed rewards) and the actions with the network's probabilities. |
| `04_distill_data.py` | The network's inputs and outputs saved as arrays (`.npz`) for training a model of your own, and a small numpy logistic regression fitted to its card picks, scored on held-out games. |
| `05_play_your_bot.py` | Plays your own bot, a function of the public state, on fixed seeds under the same rules, and reports its win rate, floors and deaths. |
| `06_train_a_network.py` | Trains a small PyTorch network on the champion's policy, streaming the replayed observations (about 30 minutes on one GPU; `uv sync --group train` installs PyTorch), then plays fresh seeds with it and reports its win rate. |

**Where the data comes from.** By default a guide downloads the first part (`p00`, about 300 MB) of the default
collection into this folder's `data/Greedy5M-001/p00/` (`data/` is git-ignored; a part already there is not downloaded again), using
`sts_trace.datasets`. `--all` (or `--parts all`) takes every part of the collection (500 parts, about 117 GB), `--parts p00,p01` or `--parts p00-p09` some of them (names, numbers or ranges, comma-separated), `--repo OWNER/NAME`
another collection, and `--data PATH` a set (or a folder of sets) already on disk, downloaded or recorded. **While a
collection is private** the download needs a Hugging Face token with access to it: set `HF_TOKEN`, or sign in once with
`hf auth login` (the token file it writes is read by default; `HF_TOKEN_PATH` names another). A stale or revoked
token breaks every download, even from a public repository: unset `HF_TOKEN` or run `hf auth logout`.

`tests/test_guides.py` runs every guide on 20 random games recorded on the spot (guide 06 only where PyTorch is installed).

## The format

A set is a directory (`sts_trace/schema.py`'s module docs describe every file and column):

- **`manifest.json`**: the format (`sts-trace/1.1`), the engine the games were played on (`engine`: its commit and
  schema hash), the env config they were played under (`env_config`, below), the policy (`policy.mode`), the seed
  set, the enum names by code (`enums`: `decision_kind`, `outcome`, `room_symbol`) and the counts.
- **`games.parquet`**: a row per game: `game` (its key; a recorded game's key is its seed), `seed`, the outcome
  (`outcome`, `win`, `heart_killed`, the last `act`, `floor`, `hp`), `n` (its decisions), `complete`, and
  **`actions`, the full action log**: the action at every decision from the first, Neow's, to the last.
- **`decisions.parquet`**: a row per decision, sorted by `(game, t)`: what the observation shows of the state
  (`kind`, `turn`, `act`, `floor`, `room`, `hp`, `max_hp`, `gold`, `deck_size`, `potion_slots`, `energy`, the
  three keys), the `action` taken, `legal` (how many actions were legal), the row classes (`in_combat`; `macro`, a
  decision out of combat such as a card reward or a map node; `x0`, a fight's first decision) and, where the producer
  recorded them, its critics' values and the rewards and returns.
- **`policy.parquet`**: a row per decision, the same order: `legal_idx` (the legal actions, ascending) and `pi`, the
  policy's **log-probabilities** at them (`prior`, the policy before any search, is stored only where it differs;
  `q`, a search's action values, where there was one). `Trace.dense(policy, 256)` gives the dense `[n, 256]` array.
- **`obs-NNNNN.parquet`** (optional): a cache of the observation tables as bytes; a set usually leaves them to the
  replay.

The files are zstd-compressed parquet (the compact layout); sets of the older layout (`sts-trace/1`, many files) read
the same. Any parquet reader opens them; `sts_trace` adds the checks and the joins.

## Reading

```python
from sts_trace import Trace, validate

tr = Trace("path/to/set")          # a set, or a list of sets (a production's parts)
tr.manifest                          # the manifest
tr.games                             # polars DataFrame, one row per game
tr.decisions()                       # the complete games' decisions (columns=[...], lazy=True for big sets)
tr.policy()                          # their policy rows
g = tr.game(key)                     # {"record", "decisions", "policy"} of one game
validate("path/to/set")              # the format's checks: [] when the set is valid
```

## Replay

A game is its env config, its seed and its actions, so the engine plays it again exactly, in parallel, and returns
any observation table at any decision:

```python
from sts_trace.replay import replay

rep = replay(tr, tables=("cards", "monsters"))     # every complete game, every decision
rep.tables["cards"][i]                              # the cards table at decision (rep.game[i], rep.t[i])
rep = replay(tr, games=[key], rows="macro")         # one game's macro decisions (out of combat)
```

The replay checks itself: at every decision the replayed state must equal the recorded columns (HP, gold, floor and
the rest), and it raises at the first decision where it diverges, naming the game and `t`. The games replay on the
engine they were recorded on: a set names it in its manifest (`engine`), and its documentation names the release
(this folder installs the engine of Apotheosis v1.2.0). A set whose env config names a scenarios file
(`sts.scenarios`) replays with that file (`scenarios=PATH`, the command line's `--scenarios`) or with an env config
of your own in place of the manifest's (`replay(tr, config=...)`).

The tables are the engine's raw observation: entity tables of ids and numbers, whose columns the engine's schema lists
(`sts_env.VecEnv(1).schema()`; `sts_env.vocab_names()` names the ids). `docs/encoding.pdf` is not a spec of those
tables: it is the design of how the network reads them (its tokens, number encodings and relations; draft 16,
for observation schema 2.0, `4f61020840b917f3`), useful for building a network of your own on them.

## Transcripts and names

```python
from sts_trace.transcript import transcript
print(transcript(["path/to/set"], game=key))       # a game floor by floor: fights, rewards, shops, events
```

`sts_trace.narrate` gives the game's names for the ids and a label for each action at its decision
(`View(rep.tables, i).label(action)`: "Bash -> Jaw Worm", "Smith", "map Elite"). Without the game an event's buttons
are named by number; if you own the game, copy its `desktop-1.0.jar` to `ext-tools/desktop-1.0.jar` in this folder
(git-ignored) and the transcripts show the buttons' own text, read from your copy at run time. The jar is looked for
beside the package's own folder, so this works with the package installed in place (`uv sync`, or `pip install -e .`),
not from a copy installed elsewhere.

## The command line

    uv run python -m sts_trace info DIR                    # the manifest's summary and counts
    uv run python -m sts_trace validate DIR                # the format's checks
    uv run python -m sts_trace game DIR KEY --policy       # one game's record, decisions and policy rows
    uv run python -m sts_trace transcript DIR --game KEY   # one game as a table (--acts 2,3, --floors 17-33,
                                                           # --scenarios PATH)
    uv run python -m sts_trace sql DIR "select kind, count(*) from decisions group by kind"

`sql` runs [duckdb](https://duckdb.org/docs/installation) (its command line on your PATH) over views `games`,
`decisions` and `policy`.

## The action space

Every decision has the same 256 actions (`sts_env.layout`), of which the mask marks the legal ones:

| Index | Verb | What it acts on |
|---|---|---|
| 0 | END_TURN | |
| 1-70 | PLAY | hand card h, target t: `1 + 7h + (t + 1)` (t = -1 for no target) |
| 71-105 | USE_POTION | potion slot s, target t: `71 + 7s + (t + 1)` |
| 106-110 | DISCARD_POTION | potion slot 0-4 |
| 111-206 | SELECT_CARD | row 0-95 of the cards table (a grid, a hand selection, a card reward) |
| 207-238 | CHOOSE_OPTION | row 0-31 of the options table (Neow, the map, events, rewards, shops, campfires) |
| 239 | CONFIRM | |
| 240 | SKIP | |

What an index means depends on its decision (which card is in hand row h): the replay's tables say, and `narrate`
labels it.

## The env's conventions

A recorded game follows the env's rules, which its manifest's `env_config` records (keys under `sts`; an absent key is
the engine's default, given here). The replay applies the same rules, so they matter only for reading the decisions:

- **A run from Neow** (`episode: "run"`, `neow_fraction: 1.0`; the ascension in `neow_ascension`). The final act is on
  (`final_act`, on by default for runs): a run holding the three keys after Act 3's boss plays Act 4 and is won only
  by killing the Heart (`heart_killed`); without the keys it ends at Act 3. The game ends at the step that kills its
  last boss (`run_ends_at_kill`).
- **Steps the env takes itself** are not decisions and not in the action log: in combat, a decision with one legal
  action (the potions aside); the gold on a reward screen and the reward potions when a slot is free (`auto_claim_potions`); Match
  and Keep, played by a fixed rule that flips the lowest face-down cards (`match_game_auto`); the Secret Portal, always
  declined (`secret_portal_decline`).
- **Out of combat every screen is a decision** (`afterstate_nodes`), a forced one (a lone Proceed, a map node with
  one path) included, with `legal` 1.
- **Mask conventions**: no potion use or discard at a deck grid (`deck_select_no_potions`), and a potion's discard is
  legal only when a potion waits for a full belt (`discard_only_for_waiting_potion`).
- **Observation options** such as `gold_escrow` (the thieves' stolen gold) add columns to the tables and change no
  rule.
- **Caps**: a run past 3,000 decisions or a fight past 30 turns ends as a loss (outcomes `DECISION_CAP`, `TURN_CAP`;
  rare in trained play).

## License

MIT (LICENSE). Slay the Spire is Mega Crit's; this repository holds none of its files (NOTICE.md).
