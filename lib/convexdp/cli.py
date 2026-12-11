"""Command-line interface: ``convexdp input.csv -o projected.csv``."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

import numpy as np

from . import __version__
from .estimator import CDP


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convexdp",
        description="Project a numeric table with Convexity-Driven Projection (CDP).",
    )
    p.add_argument("input", help="CSV/TSV file of numbers, one row per point ('-' for stdin).")
    p.add_argument("-o", "--output", default="-", help="Where to write the projection (default: stdout).")
    p.add_argument("-k", "--n-components", type=int, default=2)
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--tau-scale", choices=["diameter", "absolute"], default="diameter")
    p.add_argument("--geodesic", choices=["exact", "landmark"], default="exact")
    p.add_argument("--n-landmarks", type=int, default=100)
    p.add_argument("--truncation-quantile", type=float, default=None)
    p.add_argument("--reliability", choices=["density", "mutual"], default=None)
    p.add_argument("--on-unidentified", choices=["raise", "warn", "nan"], default="raise")
    p.add_argument("--random-state", type=int, default=None)
    p.add_argument("-d", "--delimiter", default=",", help="Column separator (default ','; use '\\t' for TSV).")
    p.add_argument("--skip-header", action="store_true", help="Ignore the first line of the input.")
    p.add_argument("--components", metavar="FILE", help="Also save the projection directions to FILE.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    delim = "\t" if args.delimiter in ("\\t", "tab") else args.delimiter
    src = sys.stdin if args.input == "-" else args.input
    try:
        X = np.loadtxt(src, delimiter=delim, skiprows=1 if args.skip_header else 0, ndmin=2)
    except (OSError, ValueError) as exc:
        hint = (
            " (use --skip-header if the first line holds column names)"
            if isinstance(exc, ValueError) and not args.skip_header
            else ""
        )
        print(f"convexdp: error: could not read {args.input}: {exc}{hint}", file=sys.stderr)
        return 1
    model = CDP(
        args.n_components,
        n_neighbors=args.n_neighbors,
        tau=args.tau,
        tau_scale=args.tau_scale,
        geodesic=args.geodesic,
        n_landmarks=args.n_landmarks,
        truncation_quantile=args.truncation_quantile,
        reliability=args.reliability,
        on_unidentified=args.on_unidentified,
        random_state=args.random_state,
    )
    try:
        Y = model.fit_transform(X)
    except Exception as exc:  # report cleanly on the command line
        print(f"convexdp: error: {exc}", file=sys.stderr)
        return 1
    out = sys.stdout if args.output == "-" else args.output
    header = delim.join(f"cdp{t}" for t in range(Y.shape[1]))
    np.savetxt(out, Y, delimiter=delim, header=header, comments="")
    if args.components:
        np.savetxt(args.components, model.components_, delimiter=delim)
    print(
        f"CDP: {model.n_detour_pairs_} detour pairs, eigengap {model.eigengap_:.3g}, "
        f"status {model.identification_}",
        file=sys.stderr,
    )
    return 0
