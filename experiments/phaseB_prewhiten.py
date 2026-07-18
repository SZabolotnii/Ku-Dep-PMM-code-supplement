# Phase B prewhitening: close the plug-in -> oracle gap for long-memory errors.
#
# Problem localized by the grid: for AR(0.8) errors at n=500 the plain
# Newey-West estimate of the long-run basis covariance F is too noisy/biased,
# so plug-in dep-PMM2 captures only half of the oracle increment
# (0.686 vs 0.462 relative to OLS).
#
# Fix under test (Andrews-Monahan style, adapted to per-lag assembly):
#   1) fit VAR(1) on the centered basis series  B_t = b_t - mu:
#        B_t = A B_{t-1} + v_t
#   2) Sigma_v from VAR residuals; solve discrete Lyapunov
#        Gamma_0 = A Gamma_0 A' + Sigma_v
#   3) model-implied lag covariances Gamma_l = A^l Gamma_0
#   4) assemble F with the same x-weights as the oracle:
#        F = sum_l w_x(l) * (Gamma_l + Gamma_l')
# This replaces kernel truncation with parametric smoothing of the correlant
# structure; spectral radius of A clipped at 0.97 for stability.
#
# Estimators compared: ols, pmm2_iid, dep_plain (NW), dep_pw (this), oracle.
import numpy as np

from phaseB_grid import (basis_spec, basis_raw, sens_raw, nw_longrun,
                         ols_slope, pmm2_iid_slope, dep_slope, build_oracle,
                         gen_eps, gen_eps_fast_ar, stable_offset,
                         BETA_TRUE, NW_L)

REPS = 1500
L_ASSEMBLE = 30


def var1_gammas(Bc, L=L_ASSEMBLE):
    """VAR(1)-implied lag covariances of the centered basis series."""
    Y, X = Bc[1:], Bc[:-1]
    G0 = X.T @ X / len(X)
    G1 = Y.T @ X / len(X)
    try:
        A = np.linalg.solve(G0.T, G1.T).T
    except np.linalg.LinAlgError:
        return None
    ev = np.max(np.abs(np.linalg.eigvals(A)))
    if ev >= 0.97:
        A = A * (0.97 / ev)
    v = Y - X @ A.T
    Sv = v.T @ v / len(v)
    # Lyapunov: vec(Gamma0) = (I - kron(A,A))^{-1} vec(Sv)
    k = A.shape[0]
    M = np.eye(k * k) - np.kron(A, A)
    try:
        g0 = np.linalg.solve(M, Sv.ravel())
    except np.linalg.LinAlgError:
        return None
    Gam0 = g0.reshape(k, k)
    Gam0 = (Gam0 + Gam0.T) / 2
    Gams = [Gam0]
    Al = np.eye(k)
    for _ in range(1, L + 1):
        Al = A @ Al
        Gams.append(Al @ Gam0)
    return Gams


def dep_slope_pw(x, y, spec, M, nr=10,
                 trust_radius=0.5, max_departure=5.0):
    b_start = ols_slope(x, y)
    b = b_start
    e = y - b * x
    x0 = x[M:]
    Braw = basis_raw(e, spec, M)
    mu = Braw.mean(axis=0)
    Bc = Braw - mu
    Gams = var1_gammas(Bc)
    if Gams is None:
        return dep_slope(x, y, spec, M, NW_L["ar"])
    n1 = len(x0)
    F = (x0 @ x0) / n1 * Gams[0].copy()
    for l in range(1, len(Gams)):
        if l >= n1:
            break
        c = (x0[l:] @ x0[:-l]) / n1
        F += c * (Gams[l] + Gams[l].T)
    bs = (x0[:, None] * sens_raw(e, x, spec, M)).mean(axis=0)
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


def run(tag, dep, par, n, reps=REPS, seed=555):
    rng = np.random.default_rng(seed + stable_offset(tag))
    spec = basis_spec((1,))
    M = 1
    orc = build_oracle(rng, dep, par, "exp", spec, M)
    t = np.arange(1, n + 1)
    x = 2.0 * (t / n - 0.5)
    est = np.empty((reps, 5))
    for i in range(reps):
        eps = (gen_eps_fast_ar(rng, n, par, "exp") if dep == "ar"
               else gen_eps(rng, n, dep, par, "exp"))
        y = BETA_TRUE * x + eps
        est[i] = (ols_slope(x, y),
                  pmm2_iid_slope(x, y),
                  dep_slope(x, y, spec, M, NW_L[dep]),
                  dep_slope_pw(x, y, spec, M),
                  dep_slope(x, y, spec, M, NW_L[dep], oracle=orc))
    nv = n * est.var(axis=0, ddof=1)
    bias = np.abs(est.mean(axis=0) - BETA_TRUE).max()
    print(f"{tag:<22}{nv[0]:>8.2f}{nv[1]/nv[0]:>8.3f}{nv[2]/nv[0]:>8.3f}"
          f"{nv[3]/nv[0]:>8.3f}{nv[4]/nv[0]:>8.3f}{bias:>8.3f}")


if __name__ == "__main__":
    import sys
    group = sys.argv[1] if len(sys.argv) > 1 else "main"
    print(f"{'config':<22}{'nV_ols':>8}{'iid':>8}{'dep_NW':>8}"
          f"{'dep_PW':>8}{'orac':>8}{'|bias|':>8}")
    if group == "main":
        run("AR phi=0.8 n=500", "ar", 0.8, 500)
        run("AR phi=0.8 n=200", "ar", 0.8, 200)
    else:
        run("AR phi=0.8 n=1000", "ar", 0.8, 1000)
        run("AR phi=0.4 n=500", "ar", 0.4, 500)
        run("MA b=0.8  n=500", "ma", 0.8, 500)
