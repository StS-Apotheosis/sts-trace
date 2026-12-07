"""The published collections of recorded games: download them from Hugging Face and open them.

A collection is a Hugging Face dataset repository (`DATASET_REPO` by default) whose top-level folders are its parts,
``p00/``, ``p01/``, ... (a 5M-game collection may have hundreds: ``p000/`` ...), each a trace set of its own
(``manifest.json``, ``games.parquet``, ``decisions.parquet``, ``policy.parquet``). `fetch` downloads parts into
``data/<repository name>/<part>/`` (`ROOT`: the folder's ``data/``, git-ignored, when the package is installed in
place; else ``data/`` in the current directory) and skips the parts already there; `open` returns a
`sts_trace.Trace` over them::

    from sts_trace import datasets
    dirs = datasets.fetch()                       # the first part, data/Greedy5M-001/p00 (about 300 MB)
    dirs = datasets.fetch(parts="all")            # every part the repository holds
    tr = datasets.open(("p00", "p01"))            # a Trace over two parts (downloaded first when missing)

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
    files = m.get("files") or {}
    names = [files.get("games") or "games.parquet"]
    for key in ("decisions", "policy"):
        entry = files.get(key)
        names += [e["path"] for e in entry] if isinstance(entry, list) else [entry] if isinstance(entry, str) else []
    return bool(m.get("finalized")) and all((path / n).is_file() for n in names)


def list_parts(repo: str = DATASET_REPO, *, lister=None) -> list[str]:
    """The parts a repository holds: its top-level folders with a ``manifest.json``, sorted. ``lister(repo_id,
    repo_type=...)`` lists its files (default ``huggingface_hub.list_repo_files``)."""
    if lister is None:
        from huggingface_hub import list_repo_files as lister
    files = lister(repo, repo_type="dataset")
    return sorted({f.split("/")[0] for f in files if f.count("/") == 1 and f.endswith("/manifest.json")})


def patterns(parts) -> list[str]:
    """The download's file patterns: every file of each part's folder."""
    return [f"{p}/*" for p in parts]


def fetch(parts=DEFAULT_PARTS, repo: str = DATASET_REPO, root: str | Path = ROOT, *, download=None, lister=None) -> list[Path]:
    """Downloads ``parts`` of ``repo`` (names such as ``"p00"``, or ``"all"`` for every part, `list_parts`) into
    `local_dir` and returns their folders. A part already complete there (`complete`) is not downloaded again; a part
    left half-downloaded is resumed. ``download`` is the downloader (default ``huggingface_hub.snapshot_download``,
    called with ``repo_id``, ``repo_type="dataset"``, ``allow_patterns`` and ``local_dir``)."""
    if isinstance(parts, str):
        parts = list_parts(repo, lister=lister) if parts == "all" else [parts]
    dest = local_dir(repo, root)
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


def open(parts=DEFAULT_PARTS, repo: str = DATASET_REPO, root: str | Path = ROOT, *, download=None) -> Trace:  # noqa: A001
    """A `Trace` over ``parts`` of ``repo`` (`fetch`ed first where missing)."""
    return Trace([str(p) for p in fetch(parts, repo, root, download=download)])


def sets(path: str | Path) -> list[str]:
    """The trace sets at ``path``: the set itself, or the sets in its subfolders (a collection's parts), sorted."""
    path = Path(path)
    if (path / "manifest.json").is_file():
        return [str(path)]
    found = sorted(str(p) for p in path.iterdir() if (p / "manifest.json").is_file()) if path.is_dir() else []
    if not found:
        raise FileNotFoundError(f"{path}: no trace set (a manifest.json) there or in its subfolders")
    return found


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """The guides' data options: ``--data``, else ``--repo``, ``--parts``, ``--all`` and ``--root`` for a download."""
    g = ap.add_argument_group("data (default: the first part of the default collection, downloaded once)")
    g.add_argument("--data", default=None, help="a trace set, or a folder of sets (a collection's parts), on disk")
    g.add_argument("--repo", default=DATASET_REPO, help=f"the Hugging Face dataset repository (default {DATASET_REPO})")
    g.add_argument("--parts", default=",".join(DEFAULT_PARTS),
                   help="the parts to download, comma-separated, or all (default p00)")
    g.add_argument("--all", action="store_true", help="every part of the repository")
    g.add_argument("--root", default=ROOT, help="where downloads go (default this folder's data/)")


def from_args(args: argparse.Namespace) -> list[str]:
    """The trace sets `add_arguments`' options name (downloaded first where needed)."""
    if args.data:
        return sets(args.data)
    names = [p.strip() for p in args.parts.split(",") if p.strip()]
    parts = "all" if args.all or names == ["all"] else names  # (--parts all is --all)
    return [str(p) for p in fetch(parts, args.repo, args.root)]
