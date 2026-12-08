"""The published collections of recorded games: download them from Hugging Face and open them.

A collection is a Hugging Face dataset repository (`DATASET_REPO` by default) whose top-level folders are its parts,
``p00/``, ``p01/``, ... (the 5M-game collection has 500, ``p00/`` to ``p499/``), each a trace set of its own
(``manifest.json``, ``games.parquet``, ``decisions.parquet``, ``policy.parquet``). `fetch` downloads parts into
``data/<repository name>/<part>/`` (`ROOT`: the folder's ``data/``, git-ignored, when the package is installed in
place; else ``data/`` in the current directory) and skips the parts already there; `open` returns a
`sts_trace.Trace` over them::

    from sts_trace import datasets
    dirs = datasets.fetch()                       # the first part, data/Greedy5M-001/p00 (about 300 MB)
    dirs = datasets.fetch(parts="all")            # every part the repository holds
    tr = datasets.open(("p00", "p01"))            # a Trace over two parts (downloaded first when missing)
    tr = datasets.open("p00-p09")                 # a range of parts, both ends included (the first 100,000 games)

**Naming parts** (`resolve_parts`). A part is named by its folder (``p00``) or by its number however it is written
(``p0``, ``p000`` and ``0`` all mean the part numbered 0); a range names its two ends and every part between them
(``p00-p09``, ``120-129``); several are separated by commas (``p00,p05-p09,p120``), and ``all`` is every part. The
parts come back in the order asked, each once, a range and ``all`` in the order of their numbers (``p9`` before
``p10`` before ``p100``: the folders' names are not all of one width). A part the collection does not hold is a
ValueError, raised before anything is downloaded.

**Access.** While a collection is private, downloading needs a Hugging Face token with access to it:
``huggingface_hub`` reads it from the environment variable ``HF_TOKEN``, or from the file ``hf auth login`` writes
(``HF_TOKEN_PATH`` names another). A public collection needs none, but a stale or revoked token in either place
fails every download, a public repository's too: unset it (or ``hf auth logout``).

The starter guides (``guides/``) take the same choices on their command line (`add_arguments`): ``--data PATH`` for a
set or a folder of parts already on disk, else ``--repo``, ``--parts`` and ``--all`` for a download.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from .reader import Trace

# The default collection: greedy games of the champion network (A20, the Ironclad, from Neow to the Heart).
DATASET_REPO = "StS-Apotheosis/Greedy5M-001"
DEFAULT_PARTS = ("p00",)
# Where downloads go: this folder's data/ when the package is installed in place (``uv sync``, ``pip install -e .``),
# else data/ in the current directory.
_FOLDER = Path(__file__).resolve().parents[1]
ROOT = str(_FOLDER / "data") if (_FOLDER / "pyproject.toml").is_file() else "data"
# The env config the collections were played under (their manifests' ``env_config``): runs from Neow at Ascension 20
# with the Heart (README.md, "The env's conventions"). For playing new games the same way (guides/05_play_your_bot.py).
ENV_CONFIG = {"sts": {
    "episode": "run", "content": "masked:implemented", "neow_ascension": [20, 20], "neow_fraction": 1.0,
    "final_act": True, "free_kill": False, "gold_escrow": True, "auto_claim_potions": True, "deck_select_no_potions": True,
    "afterstate_nodes": True, "match_game_auto": True, "discard_only_for_waiting_potion": True, "run_ends_at_kill": True,
    "secret_portal_decline": True,
}}


def local_dir(repo: str = DATASET_REPO, root: str | Path = ROOT) -> Path:
    """Where a repository's parts go: ``root/<repository name>`` (``data/Greedy5M-001``)."""
    return Path(root) / repo.rstrip("/").split("/")[-1]


def complete(path: str | Path) -> bool:
    """Whether ``path`` holds a whole set: a finalized manifest and every file it lists."""
    path = Path(path)
    try:
        m = json.loads((path / "manifest.json").read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(m, dict):
        return False
    files = m.get("files") or {}
    names = [files.get("games") or "games.parquet"]
    for key in ("decisions", "policy"):
        entry = files.get(key)
        names += [e["path"] for e in entry] if isinstance(entry, list) else [entry] if isinstance(entry, str) else []
    return bool(m.get("finalized")) and all((path / n).is_file() for n in names)


def list_parts(repo: str = DATASET_REPO, *, lister=None) -> list[str]:
    """The parts a repository holds: its top-level folders with a ``manifest.json``, in the order of their numbers
    (`part_order`). ``lister(repo_id, repo_type=...)`` lists its files (default ``huggingface_hub.list_repo_files``)."""
    if lister is None:
        from huggingface_hub import list_repo_files as lister
    files = lister(repo, repo_type="dataset")
    return part_order({f.split("/")[0] for f in files if f.count("/") == 1 and f.endswith("/manifest.json")})


def part_number(name: str) -> int | None:
    """The number of a part's name, a prefix without digits and then digits (``p07``: 7, ``p120``: 120, ``7``: 7);
    None for any other name (``train``, ``p1_2``)."""
    m = re.fullmatch(r"\D*?(\d+)", name)
    return int(m.group(1)) if m else None


def part_order(names) -> list[str]:
    """``names`` sorted as text, except that names of one prefix and a number go by the number (``p9`` before
    ``p10`` before ``p100``; ``p07`` before ``p007``). Names of any other shape keep their place in the text order."""
    def key(n: str):
        k = part_number(n)
        return (n, 1, 0, 0, n) if k is None else (n.rstrip("0123456789"), 0, k, len(n), n)

    return sorted(names, key=key)


_RANGE = re.compile(r"([^\d\s,-]*\d+)\s*-\s*([^\d\s,-]*\d+)")


def _tokens(parts) -> list[str]:
    if isinstance(parts, (bytes, bytearray)):
        raise TypeError("parts are named by strings, not bytes")
    items = [parts] if isinstance(parts, str) else list(parts)
    return [t.strip() for item in items for t in str(item).split(",") if t.strip()]


def resolve_parts(parts, available, where: str = "the collection") -> list[str]:
    """The folders of ``available`` (a collection's parts) that ``parts`` names (module docs "Naming parts"): a string
    or a list of names, numbers, ranges and ``all``. In the order asked, each part once; nothing asked gives an
    empty list. A part that is not there, a range with a missing number, with its ends the wrong way round or with
    two prefixes, and a number two folders share (``p07`` beside ``p007``) raise ValueError."""
    available = part_order(available)
    have = set(available)
    by_number: dict[int, list[str]] = {}
    for n in available:
        k = part_number(n)
        if k is not None:
            by_number.setdefault(k, []).append(n)
    span = f"{where} holds {len(available)} part(s)" + (f", {available[0]} to {available[-1]}" if available else "")

    def by_name(token: str) -> str:
        if token in have:
            return token
        k = part_number(token)
        prefix = token.rstrip("0123456789")
        named = [n for n in by_number.get(k, []) if not prefix or n.rstrip("0123456789") == prefix] if k is not None else []
        if len(named) > 1:
            raise ValueError(f"part {token!r}: {named} share the number {k}: name the folder itself")
        if not named:
            raise ValueError(f"no part {token!r}: {span}")
        return named[0]

    out: list[str] = []
    for token in _tokens(parts):
        m = None if token in have else _RANGE.fullmatch(token)
        if token == "all":
            found = available
        elif m:
            first, last = part_number(m.group(1)), part_number(m.group(2))
            prefix, other = m.group(1).rstrip("0123456789"), m.group(2).rstrip("0123456789")
            if other not in ("", prefix):
                raise ValueError(f"the range {token!r} names two kinds of part ({prefix!r} and {other!r})")
            if first > last:
                raise ValueError(f"the range {token!r} runs backwards")
            found = []
            for k in range(first, last + 1):
                try:
                    found.append(by_name(f"{prefix}{k}"))
                except ValueError as e:
                    if "share the number" in str(e):
                        raise
                    raise ValueError(f"the range {token!r}: no part numbered {k}: {span}") from None
        else:
            found = [by_name(token)]
        out += [n for n in found if n not in out]
    return out


def patterns(parts) -> list[str]:
    """The download's file patterns: every file of each part's folder."""
    return [f"{p}/*" for p in parts]


def fetch(parts=DEFAULT_PARTS, repo: str = DATASET_REPO, root: str | Path = ROOT, *, download=None, lister=None) -> list[Path]:
    """Downloads ``parts`` of ``repo`` (`resolve_parts`: names such as ``"p00"``, numbers, ranges such as
    ``"p00-p09"``, or ``"all"`` for every part) into `local_dir` and returns their folders. A part already complete
    there (`complete`) is not downloaded again; a part left half-downloaded is resumed. The repository's parts are
    listed (`list_parts`) only when the parts already complete on disk do not settle what was asked, so parts on disk
    open without the network (``all`` always asks the repository). A part the repository does not hold is a
    ValueError, before any download. ``download`` is the downloader (default ``huggingface_hub.snapshot_download``,
    called with ``repo_id``, ``repo_type="dataset"``, ``allow_patterns`` and ``local_dir``)."""
    tokens = _tokens(parts)
    if not tokens:
        return []
    dest = local_dir(repo, root)
    here = [p.name for p in dest.iterdir() if complete(p)] if dest.is_dir() else []
    parts = None
    if "all" not in tokens:
        try:
            parts = resolve_parts(tokens, here, str(dest))
        except ValueError:
            parts = None  # (not all on disk, or misnamed: the repository's parts settle it)
    if parts is None:
        parts = resolve_parts(tokens, list_parts(repo, lister=lister), repo)
    missing = [p for p in parts if not complete(dest / p)]
    if missing:
        if download is None:
            from huggingface_hub import snapshot_download as download
        print(f"downloading {len(missing)} part(s) of {repo} into {dest}: {', '.join(missing[:5])}"
              f"{' ...' if len(missing) > 5 else ''}", file=sys.stderr)  # (stderr: a guide's output stays clean)
        download(repo_id=repo, repo_type="dataset", allow_patterns=patterns(missing), local_dir=str(dest))
        bad = [p for p in missing if not complete(dest / p)]
        if bad:
            raise RuntimeError(f"{repo}: parts {bad} are incomplete after the download (no such part, or no access: a "
                               "private collection needs HF_TOKEN)")
    return [dest / p for p in parts]


def open(parts=DEFAULT_PARTS, repo: str = DATASET_REPO, root: str | Path = ROOT, *, download=None, lister=None) -> Trace:  # noqa: A001
    """A `Trace` over ``parts`` of ``repo`` (`fetch`ed first where missing)."""
    return Trace([str(p) for p in fetch(parts, repo, root, download=download, lister=lister)])


def sets(path: str | Path) -> list[str]:
    """The trace sets at ``path``: the set itself, or the sets in its subfolders (a collection's parts), in the order
    of their numbers (`part_order`)."""
    path = Path(path)
    if (path / "manifest.json").is_file():
        return [str(path)]
    names = part_order(p.name for p in path.iterdir() if (p / "manifest.json").is_file()) if path.is_dir() else []
    found = [str(path / n) for n in names]
    if not found:
        raise FileNotFoundError(f"{path}: no trace set (a manifest.json) there or in its subfolders")
    return found


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """The guides' data options: ``--data``, else ``--repo``, ``--parts``, ``--all`` and ``--root`` for a download."""
    g = ap.add_argument_group("data (default: the first part of the default collection, downloaded once)")
    g.add_argument("--data", default=None, help="a trace set, or a folder of sets (a collection's parts), on disk")
    g.add_argument("--repo", default=DATASET_REPO, help=f"the Hugging Face dataset repository (default {DATASET_REPO})")
    g.add_argument("--parts", default=",".join(DEFAULT_PARTS),
                   help="the parts to download: names, numbers or ranges, comma-separated, or all; for example "
                   "'p00', 'p00,p01', 'p00-p09' (both ends included) or 'p00,p05-p09,p120' (default p00)")
    g.add_argument("--all", action="store_true", help="every part of the repository")
    g.add_argument("--root", default=ROOT, help="where downloads go (default this folder's data/)")


def from_args(args: argparse.Namespace) -> list[str]:
    """The trace sets `add_arguments`' options name (downloaded first where needed)."""
    if args.data:
        return sets(args.data)
    return [str(p) for p in fetch("all" if args.all else args.parts, args.repo, args.root)]  # (--parts all is --all)
