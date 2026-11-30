"""Machine-independent file names in cProfile output.

pstats records the absolute path of every profiled frame, which ties committed profiles
to one machine's user name, virtualenv and Python install. `make_portable` rewrites them
before a profile is saved or printed: third-party code as `site-packages/...`, the
standard library as `stdlib/...`, and the project's own files relative to the repository.
Only the file names change; timings, call counts and caller edges are untouched, so the
stage attribution in summarize_profile.py is the same before and after.
"""
from __future__ import annotations

import pstats
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_SITE_PACKAGES = re.compile(r"^.*?/site-packages/")
_STDLIB = re.compile(r"^.*?/lib/python3\.\d+/")


def portable(filename: str) -> str:
    """Path of one profiled frame without the machine-specific prefix.

    Built-ins ("~") and frozen modules ("<frozen os>") carry no path and pass through.
    """
    if not filename.startswith("/"):
        return filename
    if _SITE_PACKAGES.match(filename):
        return _SITE_PACKAGES.sub("site-packages/", filename, count=1)
    root = f"{REPO_ROOT}/"
    if filename.startswith(root):
        return filename[len(root):]
    if _STDLIB.match(filename):
        return _STDLIB.sub("stdlib/", filename, count=1)
    return filename


def _key(func: tuple[str, int, str]) -> tuple[str, int, str]:
    filename, line, name = func
    return portable(filename), line, name


def make_portable(stats: pstats.Stats) -> pstats.Stats:
    """Rewrite every frame key and caller key of `stats` in place; returns `stats`."""
    rewritten = {}
    for func, (cc, nc, tt, ct, callers) in stats.stats.items():
        key = _key(func)
        if key in rewritten:
            raise ValueError(f"two profiled frames collapse onto {key}")
        rewritten[key] = (cc, nc, tt, ct, {_key(c): v for c, v in callers.items()})
    stats.stats = rewritten
    # Rebuild what load time derived from the old keys; get_top_level_stats() adds to
    # the running totals rather than resetting them, so those are zeroed first.
    stats.top_level, stats.max_name_len = set(), 0
    stats.total_calls = stats.prim_calls = 0
    stats.total_tt = 0.0
    stats.get_top_level_stats()
    return stats
