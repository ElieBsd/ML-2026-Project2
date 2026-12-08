"""Compare a result file written by a run with its published copy.

Every field must be equal, except the fields that only trace the run: "git" (commit of
the run) and "seconds" (its duration). Numbers are compared exactly: result files store
them rounded, so a reproduced run gives the same text.

--ignore adds dotted paths to leave out, with shell wildcards on each part (for example
"sources.*.file"). It is only for fields that name files or software versions, never for
a number of the report.

Usage:
    python scripts/compare_results.py results/flip_models_5d790c8a.json \\
        published_results/flip_models_5d790c8a.json
Exit status 0 when the two files agree, 1 otherwise (the differing paths are printed).
"""

import argparse
import fnmatch
import json
import sys
from pathlib import Path

ALWAYS_IGNORED = ("git", "seconds")


def _ignored(path: tuple, patterns: list[tuple]) -> bool:
    return any(
        len(p) == len(path) and all(fnmatch.fnmatchcase(k, q) for k, q in zip(path, p))
        for p in patterns
    )


def differences(a, b, ignore=(), _path=()) -> list[str]:
    """Dotted paths where a and b differ, leaving out ALWAYS_IGNORED and ignore."""
    patterns = [tuple(p.split(".")) for p in (*ALWAYS_IGNORED, *ignore)]
    if _ignored(_path, patterns):
        return []
    here = ".".join(_path) or "(top)"
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            p = (*_path, str(k))
            if _ignored(p, patterns):
                continue
            if k not in a or k not in b:
                out.append(
                    ".".join(p) + (" (only in the first)" if k in a else " (only in the second)")
                )
                continue
            out += differences(a[k], b[k], ignore, p)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{here} (lengths {len(a)} and {len(b)})"]
        out = []
        for i, (x, y) in enumerate(zip(a, b)):
            out += differences(x, y, ignore, (*_path, str(i)))
        return out
    if type(a) is not type(b) or a != b:
        return [here]
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a result file with its published copy")
    parser.add_argument("produced", type=Path)
    parser.add_argument("published", type=Path)
    parser.add_argument("--ignore", nargs="*", default=[], help="dotted paths, wildcards allowed")
    args = parser.parse_args(argv)
    diff = differences(
        json.loads(args.produced.read_text()), json.loads(args.published.read_text()), args.ignore
    )
    if diff:
        print(f"{args.produced.name}: {len(diff)} difference(s) with {args.published}")
        for d in diff[:20]:
            print(f"  {d}")
        return 1
    print(f"{args.produced.name}: same as {args.published}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
