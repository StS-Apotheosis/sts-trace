"""`sts_trace`: read and replay trace sets, recorded games of Slay the Spire played on the self-sts engine (README.md).
A set is a directory: ``manifest.json``, ``games.parquet`` (each game's seed and its full action log),
``decisions.parquet`` (a row per decision) and ``policy.parquet`` (the policy over the legal actions at each decision);
`sts_trace.schema`'s module docs describe every file and column. The reader is `Trace` (`sts_trace.reader`), the
format's checks `validate`, the replay `sts_trace.replay` (the observations, regenerated exactly from the seed and the
actions by the engine), a game as a floor-by-floor table `sts_trace.transcript`, readable names for the ids and the
actions `sts_trace.narrate`, a decision as JSON (the public state, the hidden one, the actions) `sts_trace.describe`, the
published collections' download `sts_trace.datasets`, the writer `TraceWriter` (`sts_trace.writer`), the command line
``python -m sts_trace``; the starter guides, ``guides/``, use them all."""

from . import loader, replay, schema
from .reader import Trace, files, validate
from .schema import FORMAT, FORMAT_V1, FORMATS, MACRO_KINDS, game_id, new_manifest, read_manifest, row_classes, returns, splitmix64
from .writer import TraceWriter, finalize_set

__all__ = ["FORMAT", "FORMATS", "FORMAT_V1", "MACRO_KINDS", "Trace", "TraceWriter", "files", "finalize_set", "game_id",
           "loader", "new_manifest", "read_manifest", "replay", "returns", "row_classes", "schema", "splitmix64", "validate"]
