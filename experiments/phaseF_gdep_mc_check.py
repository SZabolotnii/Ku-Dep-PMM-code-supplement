#!/usr/bin/env python3
"""Independent Monte Carlo check of the exact MA(1)-Exp efficiency map."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from phaseB_grid import stable_offset


def basis(e):
    e0, e1 = e[1:], e[:-1]
    return np.column_stack((e0, e0**2, e0*e1, e0**2*e1, e0*e1**2))


def sensitivity(e):
    e0, e1 = e[1:], e[:-1]
    return np.column_stack((
        np.ones_like(e0), 2*e0, e0 + e1,
        2*e0*e1 + e0**2, e1**2 + 2*e0*e1,
    )).mean(axis=0)


def exact_longrun(B):
    B = B - B.mean(axis=0)
    n = len(B)
    F = B.T @ B / n
    for lag in (1, 2):
        G = B[lag:].T @ B[:-lag] / n
        F += G + G.T
    return F


def exact_formula(b):
    n = (b**20 + 13*b**18 - 6*b**17 + 33*b**16 - 22*b**15
         + 117*b**14 + 30*b**13 + 221*b**12 - 200*b**11
         - 41*b**10 - 200*b**9 + 221*b**8 + 30*b**7 + 117*b**6
         - 22*b**5 + 33*b**4 - 6*b**3 + 13*b**2 + 1)
    d = (2*b**20 + 35*b**18 - 12*b**17 + 98*b**16 - 68*b**15
         + 283*b**14 + 22*b**13 + 538*b**12 - 478*b**11
         - 49*b**10 - 478*b**9 + 538*b**8 + 22*b**7 + 283*b**6
         - 68*b**5 + 98*b**4 - 12*b**3 + 35*b**2 + 2)
    return n / d


def run(draws):
    rows = []
    for b in (0.0, 0.4, 0.8):
        rng = np.random.default_rng(271828 + stable_offset(("gdep-mc", b)))
        eta = rng.exponential(1.0, draws + 2) - 1.0
        e = eta[1:] + b * eta[:-1]
        B = basis(e)
        d = sensitivity(e)
        F = exact_longrun(B)
        nvar = 1.0 / (d @ np.linalg.solve(F, d))
        mc = nvar / (1.0 + b) ** 2
        exact = exact_formula(b)
        rows.append((b, draws, mc, exact, abs(mc - exact)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2_000_000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rows = run(args.draws)
    print(f"{'b':>4} {'draws':>10} {'MC':>10} {'exact':>10} {'abs diff':>10}")
    for row in rows:
        print(f"{row[0]:4.1f} {row[1]:10d} {row[2]:10.6f} {row[3]:10.6f} {row[4]:10.6f}")
    max_diff = max(row[4] for row in rows)
    assert max_diff < 0.01, f"MC consistency gate failed: {max_diff:.6f}"
    print(f"GDEP MC CONSISTENCY PASS: max abs difference={max_diff:.6f}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("b", "draws", "gdep_mc", "gdep_exact", "abs_difference"))
            writer.writerows(rows)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
