# Phase C: dep-PMM on REAL Phase 2/3 pipeline residuals (semi-real MC).
#
# Data: study/phase2_opmm/data/processed_data.csv (monthly, 1997-2024).
# Pipeline models are AR(1): y_t = a + b*y_{t-1} + e_t. Phase 3 audit found
# residual autocorrelation (ACF1 ~ 0.23, Ljung-Box p ~ 2e-5) and dispatch
# found strong skewness (c3 = 1.3-2.6) -> exactly the dep-PMM sweet spot.
#
# Design (fixed-x, endogeneity-free efficiency testbed):
#   x_t = real lagged series (fixed across reps), beta_true = OLS fit on
#   real data; y*_t = a + b*x_t + e*_t with e* = circular block bootstrap
#   (block=12) of centered real residuals -> preserves marginal shape AND
#   short-range dependence. Estimators: OLS, PMM2-iid, dep-NW, dep-PW,
#   pseudo-oracle (F/mu/sens from one giant bootstrap series).
# Note: applying dep-PMM to the pipeline's own recursive AR (lagged-y
# endogeneity under dependent errors) is a separate question, flagged in
# RESULTS. Read-only w.r.t. study/; scripts live in exploration/.
#
# Usage: python3 phaseC_real_residuals.py {screen|mc1|mc2}
import sys
import numpy as np

from phaseB_grid import (basis_spec, basis_raw, sens_raw, nw_longrun,
                         ols_slope as _slope_only,  # noqa: F401 (naming)
                         pmm2_iid_slope)  # reuse where possible
from phaseB_prewhiten import var1_gammas

import os
# Self-contained: data copied into ../data/. Falls back to the original
# _Baseline-paper location if run outside this project tree.
CSV = os.path.join(os.path.dirname(__file__), "..", "data", "processed_data.csv")
if not os.path.exists(CSV):
    CSV = ("/Users/docua/Project/Research/_Baseline-paper/"
           "study/phase2_opmm/data/processed_data.csv")
SERIES = ["CCC_Yield", "BB_Yield", "B_Yield", "BBB_Yield", "Log_VIX"]
# Extended panel (2026-07-18): credit spreads are a stronger sweet spot than
# yields (c3 1.75-3.51, ACF1 0.18-0.30); AAA_Yield and Spread_5Y_3M are
# near-Gaussian controls exercising the safe-fallback corollary on real data.
EXTRA = ["AAA_Spread", "AA_Spread", "A_Spread", "BBB_Spread", "BB_Spread",
         "B_Spread", "CCC_Spread", "AAA_Yield", "Spread_5Y_3M"]
BLOCK = 12
REPS = 1500
NW_LAG = 6
SPEC = basis_spec((1,))
M = 1


def load(series):
    import csv
    with open(CSV) as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(r[series]) for r in rows])
    return y


def ols_ar1(y):
    yl, yc = y[:-1], y[1:]
    X = np.column_stack([np.ones(len(yl)), yl])
    beta, *_ = np.linalg.lstsq(X, yc, rcond=None)
    resid = yc - X @ beta
    return beta, X, yc, resid


def acf(e, L=5):
    ec = e - e.mean()
    v = ec @ ec
    return np.array([(ec[l:] @ ec[:-l]) / v for l in range(1, L + 1)])


def block_boot(r, e, n, block=BLOCK):
    nb = int(np.ceil(n / block))
    starts = r.integers(0, len(e), nb)
    idx = (starts[:, None] + np.arange(block)[None, :]) % len(e)
    return e[idx].ravel()[:n]


# ---- 2-parameter (intercept+slope) fitters, x fixed exogenous ----

def fit_ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def fit_pmm2_iid(X, y, nr=40):
    b = fit_ols(X, y)
    e = y - X @ b
    m2, m3, m4 = np.mean(e**2), np.mean(e**3), np.mean(e**4)
    den = m4 - m2**2
    if den <= 0:
        return b
    k2 = -m3 / den
    for _ in range(nr):
        e = y - X @ b
        Z = e + k2 * (e**2 - m2)
        w = 1 + 2 * k2 * e
        J = X.T @ (w[:, None] * X)
        try:
            step = np.linalg.solve(J, X.T @ Z)
        except np.linalg.LinAlgError:
            return b
        if not np.all(np.isfinite(step)) or np.abs(step).max() > 1e3:
            return fit_ols(X, y)
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    return b


def _dep_weights(e, x, mode, pseudo=None):
    """h, mu, denom-matrix pieces for 2-param dep fit; slope-focused basis
    weighted per parameter column of X: use U_j per parameter via x-col."""
    Braw = basis_raw(e, SPEC, M)
    mu = pseudo["mu"] if pseudo else Braw.mean(axis=0)
    Bc = Braw - mu
    x0 = x[M:]
    U = x0[:, None] * Bc
    if pseudo:
        Gams = pseudo["Gams"]
        n1 = len(x0)
        F = (x0 @ x0) / n1 * Gams[0].copy()
        for l in range(1, len(Gams)):
            if l >= n1:
                break
            c = (x0[l:] @ x0[:-l]) / n1
            F += c * (Gams[l] + Gams[l].T)
    elif mode == "pw":
        Gams = var1_gammas(Bc, L=30)
        if Gams is None:
            F = nw_longrun(U, NW_LAG)
        else:
            n1 = len(x0)
            F = (x0 @ x0) / n1 * Gams[0].copy()
            for l in range(1, len(Gams)):
                if l >= n1:
                    break
                c = (x0[l:] @ x0[:-l]) / n1
                F += c * (Gams[l] + Gams[l].T)
    else:
        F = nw_longrun(U, NW_LAG)
    bs = (x0[:, None] * sens_raw(e, x, SPEC, M)).mean(axis=0)
    try:
        h = np.linalg.solve(F, bs)
    except np.linalg.LinAlgError:
        return None
    return h, mu, bs


def fit_dep(X, y, mode="nw", pseudo=None, nr=12,
            trust_radius=0.5, max_departure=5.0):
    """Slope via dep score on DEMEANED-x-weighted basis (correct slope
    score when the model has an intercept); intercept via mean equation."""
    b_start = fit_ols(X, y)
    b = b_start.copy()
    xd = X[:, 1] - X[:, 1].mean()
    e = y - X @ b
    W = _dep_weights(e, xd, mode, pseudo)
    if W is None:
        return b
    h, mu, bs = W
    den = h @ bs
    if not np.isfinite(den) or abs(den) < 1e-12:
        return b_start
    x0 = xd[M:]
    for _ in range(nr):
        e = y - X @ b
        g = ((x0[:, None] * (basis_raw(e, SPEC, M) - mu)) @ h).mean()
        raw_step = g / den
        if not np.isfinite(raw_step):
            return b_start
        step = np.clip(raw_step, -trust_radius, trust_radius)
        candidate = b + np.array([0.0, step])
        if (not np.all(np.isfinite(candidate))
                or abs(candidate[1] - b_start[1]) > max_departure):
            return b_start
        b = candidate
        e = y - X @ b
        b = b + np.array([e.mean(), 0.0])           # intercept via mean eq
        if not np.all(np.isfinite(b)):
            return b_start
        if abs(step) < 1e-10:
            break
    return b


def build_pseudo_oracle(r, e_resid, x_real, big=400_000):
    e_big = block_boot(r, e_resid - e_resid.mean(), big)
    Braw = basis_raw(e_big, SPEC, M)
    mu = Braw.mean(axis=0)
    Bc = Braw - mu
    n = len(Bc)
    Gams = [Bc.T @ Bc / n]
    for l in range(1, 25):
        Gams.append(Bc[l:].T @ Bc[:-l] / n)
    return dict(mu=mu, Gams=Gams)


def screen():
    print(f"{'series':<12}{'n':>5}{'c3':>7}{'c4':>8}{'ACF1':>7}{'ACF2':>7}"
          f"{'ACF3':>7}{'g2_marg':>8}")
    for s in SERIES + EXTRA:
        y = load(s)
        beta, X, yc, e = ols_ar1(y)
        ec = e - e.mean()
        m2 = np.mean(ec**2)
        c3 = np.mean(ec**3) / m2**1.5
        c4 = np.mean(ec**4) / m2**2 - 3
        a = acf(ec)
        print(f"{s:<12}{len(e):>5}{c3:>7.2f}{c4:>8.2f}{a[0]:>7.3f}"
              f"{a[1]:>7.3f}{a[2]:>7.3f}{1 - c3**2/(2+c4):>8.3f}")


def mc(series_list, seed=31):
    rng = np.random.default_rng(seed)
    print(f"{'series':<12}{'nV_ols':>9}{'iid':>7}{'dep_NW':>8}{'dep_PW':>8}"
          f"{'orac*':>7}{'|bias|max':>10}")
    for s in series_list:
        y = load(s)
        beta_true, X, _, e = ols_ar1(y)
        e = e - e.mean()
        n = len(e)
        pseudo = build_pseudo_oracle(rng, e, X[:, 1])
        est = np.empty((REPS, 5, 2))
        for i in range(REPS):
            ystar = X @ beta_true + block_boot(rng, e, n)
            est[i, 0] = fit_ols(X, ystar)
            est[i, 1] = fit_pmm2_iid(X, ystar)
            est[i, 2] = fit_dep(X, ystar, "nw")
            est[i, 3] = fit_dep(X, ystar, "pw")
            est[i, 4] = fit_dep(X, ystar, "nw", pseudo=pseudo)
        nv = n * est[:, :, 1].var(axis=0, ddof=1)      # slope variance
        bias = np.abs(est.mean(axis=0) - beta_true[None, :]).max()
        print(f"{s:<12}{nv[0]:>9.4f}{nv[1]/nv[0]:>7.3f}{nv[2]/nv[0]:>8.3f}"
              f"{nv[3]/nv[0]:>8.3f}{nv[4]/nv[0]:>7.3f}{bias:>10.4f}")


def mc_full(series_list, seed=31, out_csv=None):
    """Full panel run: raw and 1%-trimmed n*Var for every estimator, plus
    residual screening stats, written to CSV for the manuscript tables.
    Trimming (symmetric 1%/99% quantiles of the slope error) separates rare
    weight-estimation failures from the bulk efficiency, mirroring the
    safety-phase diagnostics."""
    import csv as _csv
    rng = np.random.default_rng(seed)
    names = ["ols", "pmm2_iid", "dep_nw", "dep_pw", "oracle"]
    rows_out = []
    for s in series_list:
        y = load(s)
        beta_true, X, _, e = ols_ar1(y)
        e = e - e.mean()
        n = len(e)
        m2 = np.mean(e**2)
        c3 = np.mean(e**3) / m2**1.5
        c4 = np.mean(e**4) / m2**2 - 3
        acf1 = acf(e)[0]
        pseudo = build_pseudo_oracle(rng, e, X[:, 1])
        est = np.empty((REPS, 5, 2))
        for i in range(REPS):
            ystar = X @ beta_true + block_boot(rng, e, n)
            est[i, 0] = fit_ols(X, ystar)
            est[i, 1] = fit_pmm2_iid(X, ystar)
            est[i, 2] = fit_dep(X, ystar, "nw")
            est[i, 3] = fit_dep(X, ystar, "pw")
            est[i, 4] = fit_dep(X, ystar, "nw", pseudo=pseudo)
        rec = {"series": s, "n": n, "c3": round(c3, 3), "c4": round(c4, 3),
               "acf1": round(acf1, 4)}
        err = est[:, :, 1] - beta_true[1]
        raw = n * err.var(axis=0, ddof=1)
        trim = np.empty(5)
        for j in range(5):
            lo, hi = np.quantile(err[:, j], [0.01, 0.99])
            keep = err[:, j][(err[:, j] >= lo) & (err[:, j] <= hi)]
            trim[j] = n * keep.var(ddof=1)
        for j, name in enumerate(names):
            rec[f"nvar_raw_{name}"] = round(raw[j], 5)
            rec[f"nvar_trim_{name}"] = round(trim[j], 5)
        rec["bias_max"] = round(np.abs(est.mean(axis=0)
                                       - beta_true[None, :]).max(), 5)
        rows_out.append(rec)
        print(f"{s:<14} raw_dep/ols {raw[2]/raw[0]:.3f}"
              f"  trim_dep/ols {trim[2]/trim[0]:.3f}")
    if out_csv:
        with open(out_csv, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
        print(f"wrote {out_csv}")


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "screen"
    if g == "screen":
        screen()
    elif g == "mc1":
        mc(SERIES[:3])
    elif g == "mc2":
        mc(SERIES[3:])
    elif g == "mc3":
        mc(EXTRA)
    elif g == "mc_full":
        out = os.path.join(os.path.dirname(__file__), "..", "results",
                           "phaseC_extended.csv")
        mc_full(SERIES + EXTRA, out_csv=out)
