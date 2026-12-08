"""Compare a result file written by a run with its published copy.

Every field must be equal, except the fields that only trace the run: "git" (commit of
the run) and "seconds" (a duration), wherever they appear.

Numbers that differ only in their last digits are accepted: result files store them
rounded to 4 or 5 decimals, and on another machine (processor, math library, number of
threads) a computation can end a few units further in the last decimal. Two numbers
agree when |produced - published| <= ATOL + RTOL * |published|. Integers (counts), texts
and booleans must be exactly equal. --exact turns the tolerance off. The tolerance is
absolute: p-values and null ranges below 1e-4 are not protected by this comparison (use
--exact to check them).

--ignore adds dotted paths to leave out, with shell wildcards on each part (for example
"sources.*.file"). It is only for fields that name files or software versions, never for
a number of the report.

Usage:
    python scripts/compare_results.py results/flip_models_5d790c8a.json \\
        published_results/flip_models_5d790c8a.json
Exit status 0 when the two files agree (up to rounding), 1 otherwise (the differences are
printed with both values).
"""

import argparse
import fnmatch
import json
import sys
from pathlib import Path

ALWAYS_IGNORED = ("git", "seconds")  # keys left out at any depth
ATOL = 1e-4  # one unit in the 4th decimal
RTOL = 1e-5  # for large numbers (sums of log-likelihoods...)
MISSING = object()  # a key absent on one side


def _ignored(path: tuple, patterns: list[tuple]) -> bool:
    if path and path[-1] in ALWAYS_IGNORED:
        return True
    return any(
        len(p) == len(path) and all(fnmatch.fnmatchcase(k, q) for k, q in zip(path, p))
        for p in patterns
    )


def _is_float(x) -> bool:
    return isinstance(x, float) and not isinstance(x, bool)


def compare(a, b, ignore=(), exact=False, _path=()) -> tuple[list, list]:
    """(rounding, real) differences between a (produced) and b (published).

    rounding: (path, a, b) for floats that differ within ATOL + RTOL * |b|;
    real: (path, a, b) for everything else that differs (a or b is MISSING when the key
    is absent on that side).
    """
    patterns = [tuple(p.split(".")) for p in ignore]
    if _ignored(_path, patterns):
        return [], []
    here = ".".join(_path) or "(top)"
    if isinstance(a, dict) and isinstance(b, dict):
        rounding, real = [], []
        for k in sorted(set(a) | set(b)):
            p = (*_path, str(k))
            if _ignored(p, patterns):
                continue
            if k not in a or k not in b:
                real.append((".".join(p), a.get(k, MISSING), b.get(k, MISSING)))
                continue
            r, d = compare(a[k], b[k], ignore, exact, p)
            rounding += r
            real += d
        return rounding, real
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [], [(f"{here} (lengths)", len(a), len(b))]
        rounding, real = [], []
        for i, (x, y) in enumerate(zip(a, b)):
            r, d = compare(x, y, ignore, exact, (*_path, str(i)))
            rounding += r
            real += d
        return rounding, real
    if type(a) is type(b) and a == b:
        return [], []
    if not exact and _is_float(a) and _is_float(b) and abs(a - b) <= ATOL + RTOL * abs(b):
        return [(here, a, b)], []
    return [], [(here, a, b)]


def differences(a, b, ignore=(), exact=False) -> list[str]:
    """Dotted paths where a and b differ beyond rounding."""
    return [path for path, _, _ in compare(a, b, ignore, exact)[1]]


def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _value(x) -> str:
    return "(missing)" if x is MISSING else json.dumps(x)[:60]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare a result file with its published copy")
    parser.add_argument("produced", type=Path)
    parser.add_argument("published", type=Path)
    parser.add_argument("--ignore", nargs="*", default=[], help="dotted paths, wildcards allowed")
    parser.add_argument("--exact", action="store_true", help="no tolerance on numbers")
    args = parser.parse_args(argv)
    rounding, real = compare(
        json.loads(args.produced.read_text()),
        json.loads(args.published.read_text()),
        args.ignore,
        args.exact,
    )
    name = args.produced.name
    if not rounding and not real:
        print(f"{name}: same as {args.published}")
        return 0
    if rounding:
        largest = max(abs(a - b) for _, a, b in rounding)
        print(
            f"{name}: {len(rounding)} value(s) differ from {args.published} only in their last"
            f" digits (largest difference {largest:.1e}). This is expected on another machine"
            " (processor, math library, number of threads): the results are the same."
        )
    if not real:
        return 0
    print(f"{name}: {len(real)} difference(s) beyond rounding with {args.published}:")
    for path, a, b in real[:20]:
        line = f"  {path}: produced {_value(a)}, published {_value(b)}"
        if _is_number(a) and _is_number(b):
            line += f" (difference {a - b:+.3g})"
        print(line)
    if len(real) > 20:
        print(f"  ... and {len(real) - 20} more")
    print(
        "  They may come from the machine (a score right at a threshold moves a rate by one"
        " image or one template) or from a real change: check them."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
