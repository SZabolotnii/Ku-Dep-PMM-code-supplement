# Phase B grid: map the numerical gain of dep-PMM2 across the design space.
#
# Questions the grid answers:
#   Q1  how does the dep-increment (dep_plug vs pmm2_iid) scale with
#       dependence strength?  (MA(1) b = 0 / 0.4 / 0.8)
#   Q2  moderate vs strong innovation skewness (Gamma(4): c3=1 vs Exp: c3=2)
#   Q3  AR(1) longer memory: does a lag-1 basis suffice, or is lag-(1,2)
#       needed?  (phi = 0.4 / 0.8, exp innovations)
#   Q4  plug-in cost vs oracle ceiling at n=200/500/1000
#   Q5  control: iid random regressor -> dependence should not matter,
#       increment ~ 0 (sanity of the whole story)
#
# Usage: python3 phaseB_grid.py {ma|ar|extra}
import sys
import hashlib
import numpy as np

REPS = 1500
N_DEFAULT = 500
NW_L = {"ma": 4, "ar": 8}
ORACLE_N = 1_500_000
BETA_TRUE = 1.5


def stable_offset(value, modulus=100_000):
    """Process-independent integer offset for reproducible named scenarios."""
    payload = repr(value).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % modulus


# ---------- innovations and error processes ----------

def innov(r, name, size):
    if name == "exp":
        return r.exponential(1.0, size) - 1.0            # c3=2, c4=6
    if name == "gamma4":
        return r.gamma(4.0, 1.0, size) - 4.0             # c3=1, c4=1.5
    raise ValueError(name)


def gen_eps(r, n, dep, par, innov_name):
    if dep == "ma":
        eta = innov(r, innov_name, n + 1)
        return eta[1:] + par * eta[:-1]
    if dep == "ar":
        burn = 300
        eta = innov(r, innov_name, n + burn)
        e = np.empty(n + burn)
        e[0] = eta[0]
        for t in range(1, n + burn):
            e[t] = par * e[t - 1] + eta[t]
        return e[burn:]
    raise ValueError(dep)


def gen_eps_fast_ar(r, n, par, innov_name):
    # vectorized AR(1) via lfilter-style cumulative trick
    burn = 300
    eta = innov(r, innov_name, n + burn)
    # e_t = sum_{j} par^j eta_{t-j}; use scipy-free recursion in blocks
    e = np.empty(n + burn)
    prev = 0.0
    for t in range(n + burn):
        prev = par * prev + eta[t]
        e[t] = prev
    return e[burn:]


# ---------- basis machinery (generic lags) ----------

def basis_spec(lags):
    spec = [(1, 0, 0), (2, 0, 0)]
    for l in lags:
        spec += [(1, 1, l), (2, 1, l), (1, 2, l)]
    return spec


def basis_raw(e, spec, M):
    cols = []
    for (p, q, l) in spec:
        c = e[M:] ** p
        if q:
            c = c * e[M - l:len(e) - l] ** q
        cols.append(c)
    return np.column_stack(cols)


def sens_raw(e, x, spec, M):
    cols = []
    x0 = x[M:]
    for (p, q, l) in spec:
        e0 = e[M:]
        el = e[M - l:len(e) - l] if q else None
        xl = x[M - l:len(x) - l] if q else None
        term = p * (e0 ** (p - 1)) * (el ** q if q else 1.0) * x0
        if q:
            term = term + q * (e0 ** p) * (el ** (q - 1)) * xl
        cols.append(term)
    return np.column_stack(cols)


def nw_longrun(U, L):
    Uc = U - U.mean(axis=0)
    n = len(Uc)
    F = Uc.T @ Uc / n
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Uc[l:].T @ Uc[:-l] / n
        F += w * (G + G.T)
    return F


# ---------- estimators ----------

def ols_slope(x, y):
    return (x @ y) / (x @ x)


def pmm2_iid_slope(x, y, nr=40):
    b = ols_slope(x, y)
    e = y - b * x
    m2, m3, m4 = np.mean(e**2), np.mean(e**3), np.mean(e**4)
    den = m4 - m2**2
    if den <= 0:
        return b
    k2 = -m3 / den
    for _ in range(nr):
        e = y - b * x
        g = x @ (e + k2 * (e**2 - m2))
        J = x @ (x * (1 + 2*k2*e))
        if abs(J) < 1e-12:
            return b
        step = g / J
        b += step
        if abs(step) < 1e-10:
            break
    return b


def pmm2_iid_guarded_slope(x, y, nr=40, trust_radius=0.5,
                           max_departure=5.0):
    """PMM2-iid with the same trust-region/fallback policy as dep-PMM."""
    b_start = ols_slope(x, y)
    b = b_start
    e = y - b * x
    m2, m3, m4 = np.mean(e**2), np.mean(e**3), np.mean(e**4)
    den = m4 - m2**2
    if not np.isfinite(den) or den <= 0:
        return b_start
    k2 = -m3 / den
    for _ in range(nr):
        e = y - b * x
        g = x @ (e + k2 * (e**2 - m2))
        J = x @ (x * (1 + 2*k2*e))
        if not np.isfinite(g) or not np.isfinite(J) or abs(J) < 1e-12:
            return b_start
        raw_step = g / J
        if not np.isfinite(raw_step):
            return b_start
        step = np.clip(raw_step, -trust_radius, trust_radius)
        candidate = b + step
        if (not np.isfinite(candidate)
                or abs(candidate - b_start) > max_departure):
            return b_start
        b = candidate
        if abs(step) < 1e-10:
            break
    return b


def dep_slope(x, y, spec, M, nw_l, oracle=None, nr=10,
              trust_radius=0.5, max_departure=5.0):
    b_start = ols_slope(x, y)
    b = b_start
    e = y - b * x
    x0 = x[M:]
    if oracle is None:
        Braw = basis_raw(e, spec, M)
        mu = Braw.mean(axis=0)
        U = x0[:, None] * (Braw - mu)
        F = nw_longrun(U, nw_l)
        bs = (x0[:, None] * sens_raw(e, x, spec, M)).mean(axis=0)
    else:
        mu, Gam, A, C = oracle
        n1 = len(x0)
        F = (x0 @ x0) / n1 * Gam[0].copy()
        for l in range(1, len(Gam)):
            c = (x0[l:] @ x0[:-l]) / n1
            F += c * (Gam[l] + Gam[l].T)
        bs = np.empty(len(spec))
        for j, (p, q, l) in enumerate(spec):
            xx = (x0 @ x0) / n1
            xl = (x[M:] @ x[M - l:len(x) - l]) / n1 if q else 0.0
            bs[j] = A[j] * xx + C[j] * xl
    try:
        h = np.linalg.solve(F, bs)
    except np.linalg.LinAlgError:
        return b
    den = h @ bs
    if not np.isfinite(den) or abs(den) < 1e-12:
        return b_start
    for _ in range(nr):
        e = y - b * x
        g = ((x0[:, None] * (basis_raw(e, spec, M) - mu)) @ h).mean()
        raw_step = g / den
        if not np.isfinite(raw_step):
            return b_start
        step = np.clip(raw_step, -trust_radius, trust_radius)
        candidate = b + step
        if (not np.isfinite(candidate)
                or abs(candidate - b_start) > max_departure):
            return b_start
        b = candidate
        if abs(step) < 1e-10:
            break
    return b


def build_oracle(rng, dep, par, innov_name, spec, M, Lor=64):
    if dep == "ar":
        e = gen_eps_fast_ar(rng, ORACLE_N, par, innov_name)
    else:
        e = gen_eps(rng, ORACLE_N, dep, par, innov_name)
    Braw = basis_raw(e, spec, M)
    mu = Braw.mean(axis=0)
    Bc = Braw - mu
    n = len(Bc)
    Gam = [Bc.T @ Bc / n]
    for l in range(1, Lor + 1):
        Gam.append(Bc[l:].T @ Bc[:-l] / n)
    A = np.empty(len(spec))
    C = np.empty(len(spec))
    for j, (p, q, l) in enumerate(spec):
        e0 = e[M:]
        el = e[M - l:len(e) - l] if q else None
        A[j] = p * np.mean((e0 ** (p - 1)) * (el ** q if q else 1.0))
        C[j] = q * np.mean((e0 ** p) * (el ** (q - 1))) if q else 0.0
    return (mu, Gam, A, C)


# ---------- runner ----------

def run_config(tag, dep, par, innov_name, n, lags, x_mode="trend",
               reps=REPS, seed=99):
    rng = np.random.default_rng(seed + stable_offset(tag))
    spec = basis_spec(lags)
    M = max(lags)
    orc = build_oracle(rng, dep, par, innov_name, spec, M)
    nw_l = NW_L[dep]
    if x_mode == "trend":
        t = np.arange(1, n + 1)
        x_fixed = 2.0 * (t / n - 0.5)
    est = np.empty((reps, 4))
    for i in range(reps):
        x = (x_fixed if x_mode == "trend" else rng.normal(0, 1, n))
        eps = (gen_eps_fast_ar(rng, n, par, innov_name) if dep == "ar"
               else gen_eps(rng, n, dep, par, innov_name))
        y = BETA_TRUE * x + eps
        est[i] = (ols_slope(x, y),
                  pmm2_iid_slope(x, y),
                  dep_slope(x, y, spec, M, nw_l),
                  dep_slope(x, y, spec, M, nw_l, oracle=orc))
    nv = n * est.var(axis=0, ddof=1)
    bias = np.abs(est.mean(axis=0) - BETA_TRUE).max()
    print(f"{tag:<26}{nv[0]:>8.2f}{nv[1]/nv[0]:>8.3f}{nv[2]/nv[0]:>8.3f}"
          f"{nv[3]/nv[0]:>8.3f}{nv[2]/nv[1]:>8.3f}{bias:>8.3f}")


HDR = (f"{'config':<26}{'nV_ols':>8}{'iid':>8}{'dep':>8}"
       f"{'orac':>8}{'dep/iid':>8}{'|bias|':>8}")

if __name__ == "__main__":
    group = sys.argv[1]
    print(HDR)
    if group == "ma":
        for innov_name in ("exp", "gamma4"):
            for b in (0.0, 0.4, 0.8):
                run_config(f"MA b={b} {innov_name} n=500",
                           "ma", b, innov_name, N_DEFAULT, lags=(1,))
    elif group == "ar":
        for phi in (0.4, 0.8):
            for lags in ((1,), (1, 2)):
                run_config(f"AR phi={phi} exp L{lags} n=500",
                           "ar", phi, "exp", N_DEFAULT, lags=lags)
    elif group == "extra":
        run_config("MA b=0.8 exp n=200", "ma", 0.8, "exp", 200, (1,))
        run_config("MA b=0.8 exp n=1000", "ma", 0.8, "exp", 1000, (1,))
        run_config("MA b=0.8 exp iid-x n=500", "ma", 0.8, "exp",
                   N_DEFAULT, (1,), x_mode="iidx")
