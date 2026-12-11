"""Command-line interface: ``convexdp input.csv -o projected.csv``."""

from __future__ import annotations

import argparse
import io
import sys
from typing import Any, List, Optional

import numpy as np

from . import __version__
from .estimator import CDP


def _read_with_missing(src: Any, delim: str, skip_header: bool) -> np.ndarray:
    """Like ``loadtxt(..., ndmin=2)`` but empty cells and ``nan`` become NaN."""
    text = src.read() if hasattr(src, "read") else open(src, encoding="utf-8").read()
    lines = [ln for ln in text.splitlines()[1 if skip_header else 0 :] if ln.strip()]
    X = np.genfromtxt(io.StringIO("\n".join(lines)), delimiter=delim)
    if X.ndim == 0:
        X = X.reshape(1, 1)
    elif X.ndim == 1:
        # One row with several columns, or several rows with one column.
        X = X.reshape(1, -1) if len(lines) == 1 else X.reshape(-1, 1)
    return X


def _tau(text: str) -> object:
    if text == "auto":
        return "auto"
    try:
        return float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number or 'auto', got {text!r}") from None


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="convexdp",
        description="Project a numeric table with Convexity-Driven Projection (CDP).",
    )
    p.add_argument("input", help="CSV/TSV file of numbers, one row per point ('-' for stdin).")
    p.add_argument("-o", "--output", default="-", help="Where to write the projection (default: stdout).")
    p.add_argument("-k", "--n-components", type=int, default=2)
    p.add_argument("--n-neighbors", type=int, default=15)
    p.add_argument("--tau", type=_tau, default=0.1, help="Closeness threshold, or 'auto' to pick it from a grid (default 0.1).")
    p.add_argument("--tau-scale", choices=["diameter", "absolute"], default="diameter")
    p.add_argument("--geodesic", choices=["exact", "landmark"], default="exact")
    p.add_argument("--n-landmarks", type=int, default=100)
    p.add_argument("--truncation-quantile", type=float, default=None)
    p.add_argument("--reliability", choices=["density", "mutual"], default=None)
    p.add_argument("--standardize", action="store_true", help="Divide each column by its standard deviation first.")
    p.add_argument("--missing", choices=["raise", "mean", "median"], default="raise",
                   help="How to fill empty or NaN cells (default: refuse them).")
    p.add_argument("--n-jobs", type=int, default=None, help="Worker processes for neighbour searches and shortest paths.")
    p.add_argument("--on-unidentified", choices=["raise", "warn", "nan"], default="raise")
    p.add_argument("--random-state", type=int, default=None)
    p.add_argument("-d", "--delimiter", default=",", help="Column separator (default ','; use '\\t' for TSV).")
    p.add_argument("--skip-header", action="store_true", help="Ignore the first line of the input.")
    p.add_argument("--components", metavar="FILE", help="Also save the projection directions to FILE.")
    p.add_argument("--save-model", metavar="FILE", help="Also save the fitted model (load with convexdp.load).")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _parser().parse_args(argv)
    delim = "\t" if args.delimiter in ("\\t", "tab") else args.delimiter
    src = sys.stdin if args.input == "-" else args.input
    try:
        if args.missing == "raise":
            X = np.loadtxt(src, delimiter=delim, skiprows=1 if args.skip_header else 0, ndmin=2)
        else:
            X = _read_with_missing(src, delim, args.skip_header)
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
        standardize=args.standardize,
        missing=args.missing,
        n_jobs=args.n_jobs,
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
    if args.save_model:
        model.save(args.save_model)
    print(
        f"CDP: tau {model.tau_:.4g}, {model.n_detour_pairs_} detour pairs, eigengap {model.eigengap_:.3g}, "
        f"status {model.identification_}",
        file=sys.stderr,
    )
    return 0
