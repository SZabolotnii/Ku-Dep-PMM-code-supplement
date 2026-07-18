#!/usr/bin/env python3
"""Common-random-numbers sensitivity of dep-PMM to the Bartlett bandwidth."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from phaseB_grid import (BETA_TRUE, basis_spec, dep_slope, gen_eps,
                         gen_eps_fast_ar, ols_slope, pmm2_iid_slope)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "bandwidth_sensitivity.csv"
N = 500
REPS = 1000
BANDWIDTHS = (2, 4, 8, 12)


def run_design(dep: str, par: float, seed: int) -> list[dict[str, float | str | int]]:
    rng = np.random.default_rng(seed)
    t = np.arange(1, N + 1)
    # Center exactly because these experiments use the no-intercept slope form.
    x = 2.0 * (t - t.mean()) / N
    spec = basis_spec((1,))
    estimates = np.empty((REPS, 2 + len(BANDWIDTHS)))
    for rep in range(REPS):
        eps = (gen_eps_fast_ar(rng, N, par, "exp") if dep == "ar"
               else gen_eps(rng, N, dep, par, "exp"))
        y = BETA_TRUE * x + eps
        estimates[rep, 0] = ols_slope(x, y)
        estimates[rep, 1] = pmm2_iid_slope(x, y)
        for column, bandwidth in enumerate(BANDWIDTHS, start=2):
            estimates[rep, column] = dep_slope(
                x, y, spec, 1, bandwidth, trust_radius=0.5,
                max_departure=5.0)

    nvar = N * estimates.var(axis=0, ddof=1)
    rows: list[dict[str, float | str | int]] = []
    for column, bandwidth in enumerate(BANDWIDTHS, start=2):
        rows.append({
            "dep": dep,
            "parameter": par,
            "n": N,
            "reps": REPS,
            "bandwidth": bandwidth,
            "n_var_ols": nvar[0],
            "n_var_pmm2_iid": nvar[1],
            "n_var_dep_nw": nvar[column],
            "rel_dep_to_ols": nvar[column] / nvar[0],
            "rel_dep_to_pmm2": nvar[column] / nvar[1],
            "bias_dep_nw": estimates[:, column].mean() - BETA_TRUE,
        })
    return rows


def main() -> None:
    rows = run_design("ma", 0.8, 20260718)
    rows += run_design("ar", 0.8, 20260719)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["dep"], f"L={row['bandwidth']:>2}",
              f"dep/OLS={row['rel_dep_to_ols']:.3f}",
              f"dep/PMM2={row['rel_dep_to_pmm2']:.3f}",
              f"bias={row['bias_dep_nw']:.4f}")
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
