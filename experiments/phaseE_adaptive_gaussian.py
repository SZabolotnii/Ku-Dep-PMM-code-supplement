"""WP-E1/WP-E2 empirical checks for the flagship dep-PMM manuscript.

WP-E1 adds a feasible kernel-score benchmark to representative Phase-B cells.
The benchmark uses the *known simulation filter* to recover innovations, while
the innovation density score is estimated from OLS residual innovations by
two-fold cross-fitted Gaussian KDE.  It is therefore an intentionally generous
benchmark for dep-PMM, not an implementation of the full Drost--Klaassen--
Werker construction.  The distinction matters especially for shifted
Exponential innovations: their moving support makes regular location-score
efficiency comparisons invalid, so those rows are labelled ``nonregular``.

WP-E2 directly checks Gaussian neutrality.  It compares local and lag-augmented
dep-PMM spaces under Gaussian MA(1)/AR(1) errors.  The relevant claim is that
cross-lag polynomial moments add no oracle information beyond the local space;
it is not a claim that OLS is globally efficient under correlated Gaussian
errors.

The script writes per-replication estimates, summaries, and a JSON manifest.
All random seeds are explicit and independent of Python's randomized ``hash``.

Run from experiments/ (flat-package import convention):

    python3 phaseE_adaptive_gaussian.py smoke
    python3 phaseE_adaptive_gaussian.py adaptive
    python3 phaseE_adaptive_gaussian.py gaussian
    python3 phaseE_adaptive_gaussian.py all
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from phaseB_grid import (
    BETA_TRUE,
    NW_L,
    basis_spec,
    build_oracle,
    dep_slope,
    gen_eps,
    gen_eps_fast_ar,
    ols_slope,
    pmm2_iid_slope,
)


LOCAL_SPEC = [(1, 0, 0), (2, 0, 0)]
FULL_SPEC = basis_spec((1,))
DEFAULT_OUTPUT = Path("../results/wp_e1_e2")


@dataclass(frozen=True)
class Cell:
    tag: str
    dep: str
    par: float
    innov: str
    n: int
    seed: int


ADAPTIVE_CELLS = (
    Cell("ma_b0_exp_n500", "ma", 0.0, "exp", 500, 41001),
    Cell("ma_b04_exp_n500", "ma", 0.4, "exp", 500, 41002),
    Cell("ma_b08_exp_n200", "ma", 0.8, "exp", 200, 41003),
    Cell("ma_b08_exp_n500", "ma", 0.8, "exp", 500, 41004),
    Cell("ma_b08_exp_n1000", "ma", 0.8, "exp", 1000, 41005),
    Cell("ma_b0_gamma4_n500", "ma", 0.0, "gamma4", 500, 41006),
    Cell("ma_b04_gamma4_n500", "ma", 0.4, "gamma4", 500, 41007),
    Cell("ma_b08_gamma4_n200", "ma", 0.8, "gamma4", 200, 41008),
    Cell("ma_b08_gamma4_n500", "ma", 0.8, "gamma4", 500, 41009),
    Cell("ma_b08_gamma4_n1000", "ma", 0.8, "gamma4", 1000, 41010),
    Cell("ar_p04_exp_n500", "ar", 0.4, "exp", 500, 41011),
    Cell("ar_p08_exp_n200", "ar", 0.8, "exp", 200, 41012),
    Cell("ar_p08_exp_n500", "ar", 0.8, "exp", 500, 41013),
    Cell("ar_p08_exp_n1000", "ar", 0.8, "exp", 1000, 41014),
)

GAUSSIAN_CELLS = (
    Cell("gauss_ma_b04_n200", "ma", 0.4, "gaussian", 200, 42001),
    Cell("gauss_ma_b04_n1000", "ma", 0.4, "gaussian", 1000, 42002),
    Cell("gauss_ma_b08_n200", "ma", 0.8, "gaussian", 200, 42003),
    Cell("gauss_ma_b08_n1000", "ma", 0.8, "gaussian", 1000, 42004),
    Cell("gauss_ar_p04_n200", "ar", 0.4, "gaussian", 200, 42005),
    Cell("gauss_ar_p04_n1000", "ar", 0.4, "gaussian", 1000, 42006),
    Cell("gauss_ar_p08_n200", "ar", 0.8, "gaussian", 200, 42007),
    Cell("gauss_ar_p08_n1000", "ar", 0.8, "gaussian", 1000, 42008),
)


def gaussian_errors(rng: np.random.Generator, n: int, dep: str, par: float):
    """Gaussian MA(1)/AR(1) with the same normalization as Phase B."""
    if dep == "ma":
        eta = rng.normal(size=n + 1)
        return eta[1:] + par * eta[:-1]
    if dep == "ar":
        burn = 300
        eta = rng.normal(size=n + burn)
        e = np.empty(n + burn)
        prev = 0.0
        for t in range(n + burn):
            prev = par * prev + eta[t]
            e[t] = prev
        return e[burn:]
    raise ValueError(dep)


def generate_errors(rng: np.random.Generator, cell: Cell):
    if cell.innov == "gaussian":
        return gaussian_errors(rng, cell.n, cell.dep, cell.par)
    if cell.dep == "ar":
        return gen_eps_fast_ar(rng, cell.n, cell.par, cell.innov)
    return gen_eps(rng, cell.n, cell.dep, cell.par, cell.innov)


def inverse_filter(z: np.ndarray, dep: str, par: float):
    """Apply the known inverse AR/MA filter and return usable observations."""
    if dep == "ar":
        return z[1:] - par * z[:-1], 1
    if dep == "ma":
        out = np.empty_like(z, dtype=float)
        out[0] = z[0]
        for t in range(1, len(z)):
            out[t] = z[t] - par * out[t - 1]
        # Conditional inverse filtering keeps the initialized observation.
        # Discarding the full state-decay horizon (about 60 points at b=.8)
        # created a material and unnecessary information loss at n=200/1000.
        # The O(1) initialization error is asymptotically negligible and is
        # part of the feasible conditional-likelihood comparison.
        burn = 0
        return out[burn:], burn
    raise ValueError(dep)


def robust_scale(z: np.ndarray):
    sd = float(np.std(z, ddof=1))
    q25, q75 = np.quantile(z, (0.25, 0.75))
    iqr_scale = float((q75 - q25) / 1.349)
    candidates = [v for v in (sd, iqr_scale) if np.isfinite(v) and v > 1e-10]
    return min(candidates) if candidates else 1.0


def kde_score(train: np.ndarray, evaluate: np.ndarray):
    """Gaussian KDE location score -f'/f, evaluated out of sample.

    A binned convolution avoids an O(n^2) kernel matrix in every MC replicate.
    The score is clipped only in very low-density regions; this stabilizes the
    feasible benchmark without hiding its substantial small-sample variance.
    """
    train = np.asarray(train, dtype=float)
    evaluate = np.asarray(evaluate, dtype=float)
    scale = robust_scale(train)
    # Density derivatives need more smoothing than density estimation itself.
    # A 1.25 multiplier was fixed before the publication MC; it is not tuned by
    # DGP/cell and materially reduces the n=200 derivative noise.
    h = max(1.25 * scale * len(train) ** (-0.2), 1e-3 * scale)
    lo = min(float(train.min()), float(evaluate.min())) - 4.5 * h
    hi = max(float(train.max()), float(evaluate.max())) + 4.5 * h
    grid_n = 512 if len(train) <= 600 else 768
    edges = np.linspace(lo, hi, grid_n + 1)
    dx = edges[1] - edges[0]
    centers = (edges[:-1] + edges[1:]) / 2
    hist, _ = np.histogram(train, bins=edges)

    radius = max(3, int(np.ceil(4.5 * h / dx)))
    u = np.arange(-radius, radius + 1, dtype=float) * dx
    kernel = np.exp(-0.5 * (u / h) ** 2)
    derivative = -(u / h**2) * kernel
    density = np.convolve(hist, kernel, mode="same")
    density_derivative = np.convolve(hist, derivative, mode="same")

    f = np.interp(evaluate, centers, density)
    fp = np.interp(evaluate, centers, density_derivative)
    floor = max(float(density.max()) * 1e-4, 1e-12)
    score = -fp / np.maximum(f, floor)
    clip = 6.0 / max(scale, 1e-12)
    return np.clip(score, -clip, clip), h


def adaptive_kernel_slope(x: np.ndarray, y: np.ndarray, dep: str, par: float):
    """Two-fold cross-fitted one-step kernel-score slope estimator.

    Dependence filtering is oracle-known by design; density/score estimation is
    feasible.  This isolates the finite-sample price of the nonparametric score
    and supplies the generous reference column requested in WP-E1.
    """
    xw, burn_x = inverse_filter(x, dep, par)
    yw, burn_y = inverse_filter(y, dep, par)
    if burn_x != burn_y:
        raise RuntimeError("filter alignment failure")
    beta0 = ols_slope(xw, yw)
    residual = yw - beta0 * xw
    m = len(residual)
    # Alternating *blocks* keep both folds balanced over the deterministic
    # trend, unlike a first-half/second-half split whose fold-specific score
    # centering error is mechanically correlated with x.  Blocks (rather than
    # odd/even observations) also limit direct train/evaluation dependence.
    block = max(8, min(25, m // 12))
    fold = (np.arange(m) // block) % 2
    left = fold == 0
    right = ~left
    score = np.empty(m)
    score[left], h_right = kde_score(residual[right], residual[left])
    score[right], h_left = kde_score(residual[left], residual[right])
    # The population density score has mean zero.  Enforcing that identity
    # removes a pure nuisance direction introduced by finite-sample KDE error.
    score -= score.mean()

    information = float(np.mean(score**2))
    denom = information * float(xw @ xw)
    if not np.isfinite(denom) or denom < 1e-10:
        return beta0, False, 0.5 * (h_left + h_right)
    beta = beta0 + float(xw @ score) / denom
    if not np.isfinite(beta) or abs(beta - beta0) > 5.0:
        return beta0, False, 0.5 * (h_left + h_right)
    return beta, True, 0.5 * (h_left + h_right)


def build_oracle_for_cell(rng: np.random.Generator, cell: Cell, spec):
    if cell.innov != "gaussian":
        return build_oracle(rng, cell.dep, cell.par, cell.innov, spec, 1)

    # build_oracle only exposes the Phase-B innovation menu; reproduce its
    # moment/covariance construction for the Gaussian-neutrality control.
    from phaseB_grid import basis_raw

    oracle_n = 1_500_000
    e = gaussian_errors(rng, oracle_n, cell.dep, cell.par)
    Braw = basis_raw(e, spec, 1)
    mu = Braw.mean(axis=0)
    Bc = Braw - mu
    n = len(Bc)
    gammas = [Bc.T @ Bc / n]
    for lag in range(1, 13):
        gammas.append(Bc[lag:].T @ Bc[:-lag] / n)
    A = np.empty(len(spec))
    C = np.empty(len(spec))
    e0 = e[1:]
    for j, (p, q, lag) in enumerate(spec):
        el = e[1 - lag:len(e) - lag] if q else None
        A[j] = p * np.mean((e0 ** (p - 1)) * (el ** q if q else 1.0))
        C[j] = q * np.mean((e0**p) * (el ** (q - 1))) if q else 0.0
    return mu, gammas, A, C


def summarize(tag, n, names, estimates, extra=None):
    nv = n * estimates.var(axis=0, ddof=1)
    means = estimates.mean(axis=0)
    out = {"tag": tag, "n": n, "n_var_ols": float(nv[0])}
    for j, name in enumerate(names):
        out[f"n_var_{name}"] = float(nv[j])
        out[f"rel_{name}"] = float(nv[j] / nv[0])
        out[f"bias_{name}"] = float(means[j] - BETA_TRUE)
    if extra:
        out.update(extra)
    return out


def run_adaptive(cells, reps, output_dir):
    names = ("ols", "pmm2_iid", "dep_nw", "dep_oracle", "adaptive_kernel")
    summaries, rows = [], []
    oracle_cache = {}
    for cell in cells:
        rng = np.random.default_rng(cell.seed)
        key = (cell.dep, cell.par, cell.innov)
        if key not in oracle_cache:
            oracle_cache[key] = build_oracle_for_cell(rng, cell, FULL_SPEC)
        oracle = oracle_cache[key]
        t = np.arange(1, cell.n + 1)
        x = 2.0 * (t / cell.n - 0.5)
        est = np.empty((reps, len(names)))
        adaptive_ok = np.empty(reps, dtype=bool)
        bandwidths = np.empty(reps)
        for rep in range(reps):
            eps = generate_errors(rng, cell)
            y = BETA_TRUE * x + eps
            adaptive, ok, bandwidth = adaptive_kernel_slope(
                x, y, cell.dep, cell.par
            )
            est[rep] = (
                ols_slope(x, y),
                pmm2_iid_slope(x, y),
                dep_slope(x, y, FULL_SPEC, 1, NW_L[cell.dep]),
                dep_slope(x, y, FULL_SPEC, 1, NW_L[cell.dep], oracle=oracle),
                adaptive,
            )
            adaptive_ok[rep] = ok
            bandwidths[rep] = bandwidth
            row = {"wp": "E1", "tag": cell.tag, "rep": rep + 1}
            row.update({name: float(est[rep, j]) for j, name in enumerate(names)})
            row["adaptive_ok"] = int(ok)
            row["bandwidth"] = float(bandwidth)
            rows.append(row)

        summary = summarize(
            cell.tag,
            cell.n,
            names,
            est,
            {
                "dep": cell.dep,
                "par": cell.par,
                "innov": cell.innov,
                "reps": reps,
                "adaptive_ok_rate": float(adaptive_ok.mean()),
                "bandwidth_mean": float(bandwidths.mean()),
                "score_bound_status": (
                    "nonregular_moving_support" if cell.innov == "exp"
                    else "regular_kernel_benchmark"
                ),
            },
        )
        g_dep = summary["rel_dep_nw"]
        g_ad = summary["rel_adaptive_kernel"]
        summary["dep_information_fraction_of_adaptive"] = float(g_ad / g_dep)
        summaries.append(summary)
        print(
            f"{cell.tag:<24} nV={summary['n_var_ols']:.3f} "
            f"iid={summary['rel_pmm2_iid']:.3f} "
            f"dep={g_dep:.3f} orc={summary['rel_dep_oracle']:.3f} "
            f"adapt={g_ad:.3f} info_frac={g_ad/g_dep:.3f} "
            f"ok={summary['adaptive_ok_rate']:.3f}"
        )

    write_rows(output_dir / "wp_e1_adaptive_replications.csv", rows)
    write_rows(output_dir / "wp_e1_adaptive_summary.csv", summaries)
    return summaries


def run_gaussian(cells, reps, output_dir):
    names = (
        "ols",
        "pmm2_iid",
        "dep_local_nw",
        "dep_full_nw",
        "dep_local_oracle",
        "dep_full_oracle",
    )
    summaries, rows = [], []
    oracle_cache = {}
    for cell in cells:
        rng = np.random.default_rng(cell.seed)
        key = (cell.dep, cell.par)
        if key not in oracle_cache:
            oracle_cache[key] = (
                build_oracle_for_cell(rng, cell, LOCAL_SPEC),
                build_oracle_for_cell(rng, cell, FULL_SPEC),
            )
        oracle_local, oracle_full = oracle_cache[key]
        t = np.arange(1, cell.n + 1)
        x = 2.0 * (t / cell.n - 0.5)
        est = np.empty((reps, len(names)))
        for rep in range(reps):
            eps = generate_errors(rng, cell)
            y = BETA_TRUE * x + eps
            est[rep] = (
                ols_slope(x, y),
                pmm2_iid_slope(x, y),
                dep_slope(x, y, LOCAL_SPEC, 1, NW_L[cell.dep]),
                dep_slope(x, y, FULL_SPEC, 1, NW_L[cell.dep]),
                dep_slope(x, y, LOCAL_SPEC, 1, NW_L[cell.dep], oracle=oracle_local),
                dep_slope(x, y, FULL_SPEC, 1, NW_L[cell.dep], oracle=oracle_full),
            )
            row = {"wp": "E2", "tag": cell.tag, "rep": rep + 1}
            row.update({name: float(est[rep, j]) for j, name in enumerate(names)})
            rows.append(row)

        summary = summarize(
            cell.tag,
            cell.n,
            names,
            est,
            {"dep": cell.dep, "par": cell.par, "innov": "gaussian", "reps": reps},
        )
        summary["plugin_full_over_local"] = float(
            summary["n_var_dep_full_nw"] / summary["n_var_dep_local_nw"]
        )
        summary["oracle_full_over_local"] = float(
            summary["n_var_dep_full_oracle"] / summary["n_var_dep_local_oracle"]
        )
        summaries.append(summary)
        print(
            f"{cell.tag:<24} nV={summary['n_var_ols']:.3f} "
            f"localNW={summary['rel_dep_local_nw']:.3f} "
            f"fullNW={summary['rel_dep_full_nw']:.3f} "
            f"full/local={summary['plugin_full_over_local']:.3f} "
            f"oracle full/local={summary['oracle_full_over_local']:.3f}"
        )

    # Gate the theorem-facing claim on the large-n oracle cells.  The plug-in
    # comparison is reported but deliberately not asserted: finite-sample
    # nuisance estimation can make an enlarged basis worse.
    large = [s for s in summaries if s["n"] >= 1000]
    worst = max(abs(s["oracle_full_over_local"] - 1.0) for s in large)
    assert worst < 0.05, f"Gaussian oracle neutrality failed: max deviation={worst:.3f}"
    print(f"WP-E2 GATE PASS: max n=1000 oracle |full/local - 1| = {worst:.3f}")

    write_rows(output_dir / "wp_e2_gaussian_replications.csv", rows)
    write_rows(output_dir / "wp_e2_gaussian_summary.csv", summaries)
    return summaries


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_manifest(output_dir, mode, reps, adaptive_cells, gaussian_cells):
    manifest = {
        "script": "experiments/phaseE_adaptive_gaussian.py",
        "mode": mode,
        "reps_per_cell": reps,
        "beta_true": BETA_TRUE,
        "adaptive_design": (
            "known MA/AR inverse filter plus two-fold cross-fitted Gaussian KDE score"
        ),
        "adaptive_interpretation": (
            "generous feasible-score benchmark, not a full DKW estimator; shifted "
            "Exponential rows are nonregular moving-support sensitivity checks"
        ),
        "gaussian_gate": "n=1000 oracle abs(full/local - 1) < 0.05",
        "oracle_lag_horizon": 64,
        "adaptive_cells": [asdict(c) for c in adaptive_cells],
        "gaussian_cells": [asdict(c) for c in gaussian_cells],
        "numpy_version": np.__version__,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "adaptive", "gaussian", "all"))
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "smoke":
        reps = args.reps or 20
        adaptive_cells = (ADAPTIVE_CELLS[2], ADAPTIVE_CELLS[8])
        gaussian_cells = (GAUSSIAN_CELLS[0], GAUSSIAN_CELLS[1])
    else:
        reps = args.reps or 1000
        adaptive_cells = ADAPTIVE_CELLS if args.mode in ("adaptive", "all") else ()
        gaussian_cells = GAUSSIAN_CELLS if args.mode in ("gaussian", "all") else ()

    if adaptive_cells:
        run_adaptive(adaptive_cells, reps, args.output_dir)
    if gaussian_cells:
        run_gaussian(gaussian_cells, reps, args.output_dir)
    write_manifest(args.output_dir, args.mode, reps, adaptive_cells, gaussian_cells)


if __name__ == "__main__":
    main()
