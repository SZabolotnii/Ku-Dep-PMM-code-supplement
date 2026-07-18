"""Exact WP-T2 long-run series for lag-augmented dep-PMM under AR(1).

Model
-----
``eps_t = rho * eps_{t-1} + eta_t``, ``|rho| < 1``, with independent,
centered innovations having moments ``m2,...,m6``.  The estimating basis is

``eps_t, eps_t^2-E eps_t^2, eps_t eps_{t-1}-E[...],``
``eps_t^2 eps_{t-1}-E[...], eps_t eps_{t-1}^2-E[...]``.

Although the long-run covariance contains infinitely many ``Gamma_l``, no
uncontrolled truncation is required for this cubic basis.  Conditional
expectations close on the three-dimensional space

    phi_k(x) = x^k - E eps^k,  k=1,2,3.

If ``T`` is the AR(1) transition operator on this space and ``C`` contains
the conditional-basis coefficients, then

    sum_{l>=1} Gamma_l = E[B_0 phi(eps_0)^T] (I-T)^(-1) C.

The module also exposes finite-L sums and their *exact residual tail* for the
fallback/diagnostic requested by the manuscript spec.

Usage (run from ``theory/``):

    python3 ar1_gdep_series.py verify
    python3 ar1_gdep_series.py table
    python3 ar1_gdep_series.py mc
"""

from functools import lru_cache
import sys

import sympy as sp


rho = sp.Symbol("rho", real=True)
m = {0: sp.Integer(1), 1: sp.Integer(0)}
for _k in range(2, 7):
    m[_k] = sp.Symbol(f"m{_k}", real=True)

x, u, z = sp.symbols("x u z", real=True)

EXP_M = {m[2]: 1, m[3]: 2, m[4]: 9, m[5]: 44, m[6]: 265}


@lru_cache(maxsize=1)
def stationary_moments():
    """Stationary centered/raw moments M_0,...,M_6 of eps_t exactly.

    The mean is zero, hence these raw moments are also centered moments.
    The recursion follows from ``eps = rho*eps + eta`` with independent
    copies on the right-hand side.
    """
    M = {0: sp.Integer(1), 1: sp.Integer(0)}
    for k in range(2, 7):
        rhs = sum(
            sp.binomial(k, j) * rho**j * M[j] * m[k - j]
            for j in range(k)
        )
        M[k] = sp.factor(rhs / (1 - rho**k))
    return M


def _expect_independent(expr, variables):
    """Expectation over independent stationary ``x`` and innovation ``u``."""
    M = stationary_moments()
    poly = sp.Poly(sp.expand(expr), *variables)
    total = sp.Integer(0)
    for powers, coeff in poly.terms():
        term = coeff
        for variable, power in zip(variables, powers):
            term *= M[power] if variable == x else m[power]
        total += term
    return sp.factor(total)


def _expect_u(expr):
    poly = sp.Poly(sp.expand(expr), u)
    return sp.factor(sum(coeff * m[powers[0]]
                         for powers, coeff in poly.terms()))


@lru_cache(maxsize=1)
def basis_components():
    """Return centered B_0 expressions, their means, Gamma_0, and d."""
    M = stationary_moments()
    e0, em1 = rho * x + u, x
    raw = [
        e0,
        e0**2,
        e0 * em1,
        e0**2 * em1,
        e0 * em1**2,
    ]
    means = [_expect_independent(expr, (x, u)) for expr in raw]
    B0 = [sp.expand(expr - mean) for expr, mean in zip(raw, means)]
    gamma0 = sp.Matrix(
        5, 5,
        lambda i, j: _expect_independent(B0[i] * B0[j], (x, u)),
    )
    cov1 = rho * M[2]
    d = sp.Matrix([1, 0, 0, M[2] + 2 * cov1, M[2] + 2 * cov1])
    return B0, means, gamma0, d


@lru_cache(maxsize=1)
def transition_objects():
    """Return transition matrix T and conditional coefficient matrix C."""
    M = stationary_moments()
    _, means, _, _ = basis_components()

    # q_j(z) = E[B_{1,j} | eps_0=z].  Subsequent lags apply P repeatedly.
    future_raw = [
        rho * z + u,
        (rho * z + u) ** 2,
        (rho * z + u) * z,
        (rho * z + u) ** 2 * z,
        (rho * z + u) * z**2,
    ]
    q = [sp.expand(_expect_u(expr - means[j]))
         for j, expr in enumerate(future_raw)]

    C = sp.Matrix(
        3, 5,
        lambda k, j: sp.Poly(q[j], z).coeff_monomial(z ** (k + 1)),
    )

    # Columns encode P phi_k in the centered basis phi_1,...,phi_3.
    T = sp.zeros(3, 3)
    for k in range(1, 4):
        transitioned = sp.expand(_expect_u((rho * z + u) ** k) - M[k])
        for power in range(1, 4):
            T[power - 1, k - 1] = sp.Poly(
                transitioned, z
            ).coeff_monomial(z**power)

    # Exact centering checks: no hidden constant component is discarded.
    for j in range(5):
        reconstructed = sum(C[k, j] * (z ** (k + 1) - M[k + 1])
                            for k in range(3))
        assert sp.simplify(q[j] - reconstructed) == 0
    return T, C


def _tail_from_coefficients(coefficients):
    """Map conditional polynomial coefficients to sum Gamma_l matrix."""
    M = stationary_moments()
    B0, _, _, _ = basis_components()
    e0 = rho * x + u
    H = [
        sp.expand(sum(coefficients[k, j] * (z ** (k + 1) - M[k + 1])
                      for k in range(3)))
        for j in range(5)
    ]
    return sp.Matrix(
        5, 5,
        lambda i, j: _expect_independent(
            B0[i] * H[j].subs(z, e0), (x, u)
        ),
    )


@lru_cache(maxsize=1)
def positive_lag_sum_exact():
    """Return ``sum_{l=1}^infinity Gamma_l`` via the exact resolvent."""
    T, C = transition_objects()
    coefficients = (sp.eye(3) - T).inv() * C
    return _tail_from_coefficients(coefficients)


@lru_cache(maxsize=None)
def positive_lag_sum_truncated(L):
    """Return ``sum_{l=1}^L Gamma_l``; ``L=0`` returns zero."""
    if L < 0:
        raise ValueError("L must be nonnegative")
    T, C = transition_objects()
    coefficients = sp.zeros(3, 5)
    power = sp.eye(3)
    for _ in range(L):
        coefficients += power * C
        power = power * T
    return _tail_from_coefficients(coefficients)


@lru_cache(maxsize=None)
def positive_lag_tail_after(L):
    """Return ``sum_{l=L+1}^infinity Gamma_l`` exactly."""
    if L < 0:
        raise ValueError("L must be nonnegative")
    T, C = transition_objects()
    coefficients = T**L * (sp.eye(3) - T).inv() * C
    return _tail_from_coefficients(coefficients)


@lru_cache(maxsize=None)
def longrun_F(L=None):
    """Exact long-run F; if L is an integer, use lags 0,...,L only."""
    _, _, gamma0, _ = basis_components()
    exact_tail = positive_lag_sum_exact()
    F_exact = gamma0 + exact_tail + exact_tail.T
    if L is None:
        return F_exact.applyfunc(sp.factor)
    omitted = positive_lag_tail_after(L)
    return F_exact - omitted - omitted.T


def exact_tail_after(L):
    """Return the exact omitted symmetric tail after truncation at lag L."""
    tail = positive_lag_tail_after(L)
    return tail + tail.T


def innovation_lrv():
    """Long-run variance of eps_t: m2/(1-rho)^2."""
    return m[2] / (1 - rho) ** 2


def g_dep(moment_subs=None, L=None):
    """Relative asymptotic variance, exact or truncated at lag ``L``."""
    F = longrun_F(L)
    d = basis_components()[3]
    lrv = innovation_lrv()
    if moment_subs:
        F, d, lrv = F.subs(moment_subs), d.subs(moment_subs), lrv.subs(moment_subs)
    det_f = F.det(method="domain-ge")
    info_num = (d.T * F.adjugate(method="domain-ge") * d)[0]
    return sp.factor(det_f / (lrv * info_num))


def g_dep_at(substitutions, L=None):
    """Evaluate g after substitution, before determinant expansion.

    This is algebraically identical to ``g_dep(...).subs(...)`` but is much
    faster for a long finite truncation because powers of ``rho`` are reduced
    to rational numbers before the 5x5 determinant is formed.
    """
    F = longrun_F(L).subs(substitutions)
    d = basis_components()[3].subs(substitutions)
    lrv = innovation_lrv().subs(substitutions)
    det_f = F.det(method="domain-ge")
    info_num = (d.T * F.adjugate(method="domain-ge") * d)[0]
    return sp.factor(det_f / (lrv * info_num))


def g2_iid():
    return sp.cancel(1 - m[3] ** 2 /
                     (m[2] * (m[4] - m[2] ** 2)))


def verify():
    """Exact AR(1)-series gates and controlled-truncation checks."""
    M = stationary_moments()
    T, C = transition_objects()
    assert sp.simplify(M[2] - m[2] / (1 - rho**2)) == 0
    assert T.eigenvals() == {rho: 1, rho**2: 1, rho**3: 1}
    assert sp.simplify((sp.eye(3) - T) *
                       ((sp.eye(3) - T).inv() * C) - C) == sp.zeros(3, 5)
    print("T2-G1 PASS: stationary moments M2..M6 and the cubic transition "
          "resolvent are exact; eigenvalues are rho, rho^2, rho^3.")

    g_exact = g_dep(EXP_M)
    expected = sp.factor(
        (9*rho**11 + 27*rho**10 + 45*rho**9 + 29*rho**8
         - 30*rho**7 - 64*rho**6 - 67*rho**5 - 57*rho**4
         - 34*rho**3 - 16*rho**2 - 3*rho - 1)
        /
        (27*rho**11 + 81*rho**10 + 135*rho**9 + 85*rho**8
         - 96*rho**7 - 200*rho**6 - 206*rho**5 - 168*rho**4
         - 95*rho**3 - 41*rho**2 - 6*rho - 2)
    )
    assert sp.cancel(g_exact - expected) == 0
    assert sp.cancel(g_exact.subs(rho, 0) - sp.Rational(1, 2)) == 0
    # The rho=0 identity is also checked before fixing the innovation law.
    assert sp.cancel(g_dep().subs(rho, 0) - g2_iid()) == 0
    print("T2-G2 PASS: the AR(1)-Exp closed form is exact; rho=0 reduces "
          "to classical g2 both for Exp and general m2..m6.")

    # Exact rather than heuristic tail control.  The finite-L result plus
    # this residual equals the resolvent result identically.
    for L in (0, 1, 4, 12):
        residual = exact_tail_after(L)
        assert sp.simplify(longrun_F(L) + residual - longrun_F()) == sp.zeros(5)
        assert sp.simplify(positive_lag_sum_truncated(L) +
                           positive_lag_tail_after(L) -
                           positive_lag_sum_exact()) == sp.zeros(5)
    sub08 = EXP_M | {rho: sp.Rational(4, 5)}
    g08 = float(g_exact.subs(rho, sp.Rational(4, 5)))
    g08_l12 = float(g_dep_at(sub08, L=12))
    g08_l64 = float(g_dep_at(sub08, L=64))
    assert abs(g08_l12 - g08) > 0.05
    assert abs(g08_l64 - g08) < 1e-5
    print("T2-G3 PASS: finite-L fallback carries an exact omitted-tail "
          "matrix; at rho=0.8, L=12 is rejected while L=64 agrees "
          "with the resolvent to <1e-5 in g_dep.")

    # Numerical SPD and convergence checks at the two manuscript AR cells.
    import numpy as np
    for rr in (sp.Rational(2, 5), sp.Rational(4, 5)):
        sub = EXP_M | {rho: rr}
        F_num = np.array(longrun_F().subs(sub), dtype=float)
        eig_min = float(np.linalg.eigvalsh(F_num).min())
        assert eig_min > 1e-10
        gd = float(g_exact.subs(rho, rr))
        assert 0 < gd < 1
    print("T2-G4 PASS: exact F is SPD and 0 < g_dep < 1 at "
          "rho in {0.4,0.8} for Exp innovations.")


def print_table():
    g_exact = g_dep(EXP_M)
    print(f"{'rho':>4} {'g_exact':>10} {'g_L12':>10} {'|Delta g|':>12} "
          f"{'max|Ftail12|':>14}")
    for rr in (sp.Rational(1, 5), sp.Rational(2, 5),
               sp.Rational(3, 5), sp.Rational(4, 5)):
        sub = EXP_M | {rho: rr}
        ge = float(g_exact.subs(rho, rr))
        gt = float(g_dep_at(sub, L=12))
        tail = exact_tail_after(12).subs(sub)
        tail_max = max(abs(float(v)) for v in tail)
        print(f"{float(rr):4.1f} {ge:10.6f} {gt:10.6f} "
              f"{abs(ge-gt):12.3e} {tail_max:14.3e}")


def monte_carlo_check(n=500_000, seed=20260718):
    """Independent numeric check of exact F and g for AR(1)-Exp."""
    import numpy as np

    print(f"direct MC check: n={n}, seed={seed}")
    rng = np.random.default_rng(seed)
    for rr in (0.4, 0.8):
        burn = 2_000
        eta = rng.exponential(1.0, n + burn) - 1.0
        eps = np.empty(n + burn)
        eps[0] = 0.0
        for t in range(1, n + burn):
            eps[t] = rr * eps[t - 1] + eta[t]
        e = eps[burn:]
        e0, em1 = e[1:], e[:-1]
        raw = np.column_stack((e0, e0**2, e0*em1,
                               e0**2*em1, e0*em1**2))
        B = raw - raw.mean(axis=0)
        # A long finite sum is used only for this independent numeric check.
        L = 200
        F_mc = B.T @ B / len(B)
        for lag in range(1, L + 1):
            G = B[:-lag].T @ B[lag:] / len(B)
            F_mc += G + G.T
        sub = EXP_M | {rho: sp.Float(rr, 30)}
        F_exact = np.array(longrun_F().subs(sub), dtype=float)
        rel = np.linalg.norm(F_mc - F_exact) / np.linalg.norm(F_exact)
        d = np.array(basis_components()[3].subs(sub), dtype=float).ravel()
        lrv = float(innovation_lrv().subs(sub))
        g_mc = 1.0 / (lrv * (d @ np.linalg.solve(F_mc, d)))
        g_exact = float(g_dep(EXP_M).subs(rho, rr))
        print(f"rho={rr:.1f}: rel_F_error={rel:.3%}, "
              f"g_MC={g_mc:.4f}, g_exact={g_exact:.4f}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if stage == "verify":
        verify()
    elif stage == "table":
        print_table()
    elif stage == "mc":
        n_arg = int(sys.argv[2]) if len(sys.argv) > 2 else 500_000
        monte_carlo_check(n=n_arg)
    else:
        raise SystemExit("usage: ar1_gdep_series.py {verify|table|mc [n]}")
