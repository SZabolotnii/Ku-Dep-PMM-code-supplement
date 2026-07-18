# Phase D2: fix the symmetric-case comparison. Serhii's correction —
# PMM3 exists precisely for SYMMETRIC non-Gaussian laws (exploits kurtosis
# gamma4 via the odd cube term eps^3 in the score eps*(kappa - eps^2)).
# In phaseD my symmetric baseline was only median/LAD; that was sloppy.
# Proper symmetric competitors:
#   ols        reference
#   median/LAD robust, uses sign(eps) only
#   dep_pow3   dep-PMM with a PMM3-style ODD power basis {eps, eps^3,
#              cross-lags} -> exploits kurtosis; DEGRADES when 4th/6th
#              moments diverge (heavy tails)
#   mle_t      MLE with Student-t score (oracle df) = efficiency benchmark
#              for symmetric heavy tails (redescending psi = (df+1)eps/(df+eps^2))
#   dep_trig   CF/trig basis (bounded -> finite even at infinite variance)
#
# Question: on symmetric laws with a TAIL GRADIENT, does dep_trig (or pow3)
# beat median, and how close to the MLE-t efficiency benchmark? Where does
# the power PMM3 basis break (moments), and does trig survive there?
#
# Laws (symmetric, unit-IQR): generalized Gaussian with shape 4 (platykurtic,
#   all moments finite), t8 (all needed moments finite), t4 (E eps^4
#   borderline/infinite), and t2 (E eps^2 infinite -> PMM3 breaks).
import sys
import numpy as np

from phaseB_grid import stable_offset

B = 0.5
BETA_TRUE = 1.5
REPS = 2000
NW_LAG = 4


def innov(r, name, size):
    if name == "gg4":
        # Density proportional to exp(-|z|^4).  If W~Gamma(1/4,1),
        # a random sign times W^(1/4) has this law.
        z = r.choice((-1.0, 1.0), size=size) * r.gamma(0.25, 1.0, size) ** 0.25
        z = z - np.median(z)
        return z / np.subtract(*np.percentile(z, [75, 25]))
    df = {"t8": 8, "t4": 4, "t2": 2}[name]
    z = r.standard_t(df, size)
    z = z - np.median(z)
    return z / np.subtract(*np.percentile(z, [75, 25]))


def gen_eps(r, n, name):
    e = innov(r, name, n + 1)
    return e[1:] + B * e[:-1]


def make_x(n):
    t = np.arange(1, n + 1)
    return 2.0 * (t / n - 0.5)


def ols_slope(x, y):
    xd = x - x.mean()
    return (xd @ y) / (xd @ xd)


def lad_slope(x, y, iters=40):
    xd = x - x.mean()
    b = ols_slope(x, y)
    a = y.mean() - b * x.mean()
    for _ in range(iters):
        r = y - (a + b * x)
        w = 1.0 / np.maximum(np.abs(r), 1e-6)
        sw = w.sum()
        a = (w @ (y - b * x)) / sw
        xw = w * xd
        den = xw @ xd
        if abs(den) < 1e-12:
            break
        b = b + (xw @ (y - a - b * x)) / den
    return b


def mle_t_slope(x, y, df, iters=50):
    """IRLS for Student-t regression (oracle df): redescending t-score.
    Efficiency benchmark for symmetric heavy tails."""
    xd = x - x.mean()
    b = ols_slope(x, y)
    a = np.median(y - b * x)
    s = np.subtract(*np.percentile(y - (a + b*x), [75, 25])) / 1.35 + 1e-6
    for _ in range(iters):
        r = (y - (a + b * x)) / s
        w = (df + 1.0) / (df + r**2)          # t-score weights
        sw = w.sum()
        a = (w @ (y - b * x)) / sw
        xw = w * xd
        den = xw @ xd
        if abs(den) < 1e-12:
            break
        b = b + (xw @ (y - a - b * x)) / den
    return b


# ---- PMM3-style ODD power basis (exploits kurtosis of symmetric laws) ----

def basis_pow3(e):
    e0, e1 = e[1:], e[:-1]
    return np.column_stack([e0, e0**3, e0*e1, e0**3*e1, e0*e1**3])


def sens_pow3(e, x):
    e0, e1 = e[1:], e[:-1]
    x0, x1 = x[1:], x[:-1]
    return np.column_stack([
        x0, 3*x0*e0**2, x0*e1 + x1*e0,
        3*x0*e0**2*e1 + x1*e0**3, x0*e1**3 + 3*x1*e0*e1**2,
    ])


def basis_trig(e, us):
    e0, e1 = e[1:], e[:-1]
    cols = []
    for u in us:
        cols += [np.cos(u*e0), np.sin(u*e0),
                 np.cos(u*e0)*np.cos(u*e1), np.sin(u*e0)*np.sin(u*e1)]
    return np.column_stack(cols)


def sens_trig(e, x, us):
    e0, e1 = e[1:], e[:-1]
    x0, x1 = x[1:], x[:-1]
    cols = []
    for u in us:
        c0, s0 = np.cos(u*e0), np.sin(u*e0)
        c1, s1 = np.cos(u*e1), np.sin(u*e1)
        cols.append(-u*s0*x0); cols.append(u*c0*x0)
        cols.append(-(u*s0*x0*c1 + u*c0*s1*x1))
        cols.append(u*c0*x0*s1 + u*s0*c1*x1)
    return np.column_stack(cols)


def nw(U, L=NW_LAG):
    Uc = U - U.mean(axis=0)
    n = len(Uc)
    F = Uc.T @ Uc / n
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Uc[l:].T @ Uc[:-l] / n
        F += w * (G + G.T)
    return F


def dep_fit(x, y, kind, us=None, nr=12, ridge=1e-8):
    b_start = ols_slope(x, y)
    b = b_start
    xd = x - x.mean()
    for _ in range(nr):
        e = y - b * x
        if kind == "pow3":
            Braw, Sraw = basis_pow3(e), sens_pow3(e, x)
        else:
            Braw, Sraw = basis_trig(e, us), sens_trig(e, x, us)
        mu = Braw.mean(axis=0)
        x0 = xd[1:]
        F = nw(x0[:, None] * (Braw - mu)) + ridge*np.eye(Braw.shape[1])
        d = (x0[:, None] * Sraw).mean(axis=0)
        try:
            h = np.linalg.solve(F, d)
        except np.linalg.LinAlgError:
            return b
        den = h @ d
        if not np.isfinite(den) or abs(den) < 1e-12:
            return b_start
        g = ((x0[:, None] * (Braw - mu)) @ h).mean()
        raw_step = g / den
        if not np.isfinite(raw_step):
            return b_start
        step = np.clip(raw_step, -0.5, 0.5)
        candidate = b + step
        if not np.isfinite(candidate) or abs(candidate - b_start) > 5.0:
            return b_start
        b = candidate
        if abs(step) < 1e-10:
            break
    return b


def run(name, n, us, reps=REPS):
    r = np.random.default_rng(7070 + stable_offset(name, 9999))
    df = {"t8": 8, "t4": 4, "t2": 2}.get(name)
    labels = (["ols", "median/LAD", "dep_pow3"] if name == "gg4" else
              ["ols", "median/LAD", "dep_pow3", "MLE-t(oracle)", "dep_trig"])
    est = np.full((reps, len(labels)), np.nan)
    for i in range(reps):
        x = make_x(n)
        y = BETA_TRUE * x + gen_eps(r, n, name)
        est[i, 0] = ols_slope(x, y)
        est[i, 1] = lad_slope(x, y)
        est[i, 2] = dep_fit(x, y, "pow3")
        if name != "gg4":
            est[i, 3] = mle_t_slope(x, y, df)
            est[i, 4] = dep_fit(x, y, "trig", us=us)
    law_desc = "generalized Gaussian shape=4" if name == "gg4" else f"df={df}"
    print(f"\n=== {name} ({law_desc}), n={n}, MA(1) b={B}, reps={reps} ===")
    print(f"  {'est':<15}{'IQR':>9}{'MAD':>9}{'eff vs LAD':>12}{'%blow':>8}")
    lad_iqr = np.subtract(*np.percentile(est[np.isfinite(est[:,1]),1],[75,25]))
    for k, lab in enumerate(labels):
        e = est[:, k]; fin = e[np.isfinite(e)]
        iqr = np.subtract(*np.percentile(fin, [75, 25]))
        mad = np.median(np.abs(fin - BETA_TRUE))
        blow = 100*np.mean(np.abs(e - BETA_TRUE) > 1)
        print(f"  {lab:<15}{iqr:>9.4f}{mad:>9.4f}{(lad_iqr/iqr):>12.3f}"
              f"{blow:>7.1f}%")


if __name__ == "__main__":
    US = (0.5, 1.0, 2.0)
    print(f"trig frequency grid u = {US}  (eff vs LAD >1 means tighter than median)")
    group = sys.argv[1] if len(sys.argv) > 1 else "all"
    if group in ("platykurtic", "all"):
        run("gg4", 1000, US, reps=1000)
    if group in ("tails", "all"):
        for law in ["t8", "t4", "t2"]:
            run(law, 300, US)
