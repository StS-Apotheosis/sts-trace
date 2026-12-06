"""The trace command line: reading a set::

    python -m sts_trace info DIR [DIR ...]           # the manifest's summary and counts
    python -m sts_trace validate DIR [DIR ...]       # the format's checks (exit 1 on a problem)
    python -m sts_trace game DIR GAME [--policy] [--rows N]   # one game's record and decisions (and its policy rows)
    python -m sts_trace sql DIR "select ..."         # duckdb over the set (views games, decisions, policy, obs; the
                                                     # duckdb command line on PATH)
    python -m sts_trace transcript DIR [DIR ...] (--game KEY | --seed SEED) [--acts 1,2] [--floors 17-33]
                                   [--scenarios PATH] [--title TEXT] [--width N] [--values]
                                   # one game as a floor-by-floor table (--scenarios: this machine's copy of the scenarios
                                   # file the set's env config names, where it names one)
"""

from __future__ import annotations

import argparse
import sys

from .cli_read import add_read_commands


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m sts_trace", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    add_read_commands(sub)
    a = p.parse_args(argv)
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
