"""Exact WP-T1 formula for lag-augmented dep-PMM under MA(1) errors.

The innovation law enters only through its centered moments ``m2,...,m6``.
For

    eps_t = eta_t + b eta_{t-1}

and the five-function basis used in :mod:`phaseB_gdep_closed_form`, this
module constructs the long-run covariance ``F`` and sensitivity ``d`` over
``Q[b,m2,...,m6]``.  The exact relative asymptotic variance is

    g_dep = det(F) / (LRV(eps) * d.T * adj(F) * d),

where ``LRV(eps) = m2 * (1+b)**2``.  This determinant representation avoids
an opaque symbolic 5x5 inverse and is valid for every admissible innovation
moment tuple for which ``F`` is nonsingular.

Usage (run from ``theory/``):

    python3 ma1_general_moments.py verify
    python3 ma1_general_moments.py table
    python3 ma1_general_moments.py coefficients

``coefficients`` emits the 11 independent coefficients of each palindromic
degree-20 polynomial in the reduced rational form.  Thus the full symbolic
formula is reproducible without storing a 17 kB expanded expression by hand.
"""

from functools import lru_cache
import math
import sys

import sympy as sp

from phaseB_gdep_closed_form import EXP_M, b, longrun_F, m, sens


BASIS_INDEX = (0, 1, 2, 3, 4)


@lru_cache(maxsize=1)
def exact_components():
    """Return ``(F, d, det(F), d.T*adj(F)*d, LRV)`` exactly."""
    F = longrun_F(BASIS_INDEX)
    d = sens(None)
    det_f = sp.expand(F.det(method="domain-ge"))
    info_num = sp.expand((d.T * F.adjugate(method="domain-ge") * d)[0])
    lrv = m[2] * (1 + b) ** 2
    return F, d, det_f, info_num, lrv


@lru_cache(maxsize=1)
def g_dep_general():
    """Reduced exact rational ``g_dep(b; m2,...,m6)``."""
    _, _, det_f, info_num, lrv = exact_components()
    return sp.cancel(det_f / (lrv * info_num))


def local_g2():
    """Classical iid PMM2 factor in centered-moment notation."""
    return sp.cancel(
        1 - m[3] ** 2 / (m[2] * (m[4] - m[2] ** 2))
    )


def gamma_centered_moments(shape):
    """Centered moments 2..6 of Gamma(shape, scale=1)."""
    k = sp.sympify(shape)
    return {
        m[2]: k,
        m[3]: 2 * k,
        m[4]: 3 * k**2 + 6 * k,
        m[5]: 20 * k**2 + 24 * k,
        m[6]: 15 * k**3 + 130 * k**2 + 120 * k,
    }


def lognormal_centered_moments(sigma):
    """Centered moments 2..6 of LogNormal(0, sigma^2), evaluated numerically."""
    s2 = float(sigma) ** 2
    raw = {k: math.exp(0.5 * k * k * s2) for k in range(7)}
    mean = raw[1]
    out = {}
    for order in range(2, 7):
        central = sum(
            math.comb(order, j) * (-mean) ** (order - j) * raw[j]
            for j in range(order + 1)
        )
        out[m[order]] = sp.Float(central, 30)
    return out


def _is_palindromic(poly):
    degree = poly.degree()
    return all(
        sp.expand(poly.nth(k) - poly.nth(degree - k)) == 0
        for k in range(degree + 1)
    )


def verify():
    """Exact WP-T1 gates; raises immediately on any failed identity."""
    F, d, det_f, info_num, lrv = exact_components()
    g = g_dep_general()
    num, den = (sp.Poly(sp.expand(x), b) for x in sp.fraction(g))

    assert F.shape == (5, 5) and d.shape == (5, 1)
    assert sp.simplify(F - F.T) == sp.zeros(5)
    assert sp.degree(det_f, b) == 22
    assert sp.degree(info_num, b) == 20
    assert num.degree() == den.degree() == 20
    assert _is_palindromic(num) and _is_palindromic(den)
    print("T1-G1 PASS: general-moment g_dep is an exact 20/20 rational "
          "function of b; numerator and denominator are palindromic.")

    iid_identity = sp.cancel(g.subs(b, 0) - local_g2())
    assert iid_identity == 0
    print("T1-G2 PASS: b=0 reduces exactly to classical "
          "g2 = 1 - m3^2/[m2(m4-m2^2)].")

    reciprocal = sp.cancel(g - g.subs(b, 1 / b))
    assert reciprocal == 0
    print("T1-G3 PASS: g_dep(b;m2..m6) = g_dep(1/b;m2..m6) exactly.")

    g_exp = sp.cancel(g.subs(EXP_M))
    assert g_exp.subs(b, 0) == sp.Rational(1, 2)
    assert abs(float(g_exp.subs(b, sp.Rational(4, 5))) - 0.421) < 0.02
    # Cross-check determinant/adjugate form against a direct solve at a
    # nontrivial rational point and non-Exp innovation law.
    sub = gamma_centered_moments(4) | {b: sp.Rational(3, 5)}
    Fp, dp = F.subs(sub), d.subs(sub)
    direct = sp.cancel((1 / lrv.subs(sub)) /
                       ((dp.T * Fp.inv() * dp)[0]))
    assert sp.cancel(g.subs(sub) - direct) == 0
    print("T1-G4 PASS: Exp gates and an independent Gamma(4), b=3/5 "
          "direct-inverse cross-check agree exactly.")


def print_coefficients():
    """Print the compact palindromic coefficient representation."""
    num_expr, den_expr = sp.fraction(g_dep_general())
    for label, expr in (("N", num_expr), ("D", den_expr)):
        poly = sp.Poly(sp.expand(expr), b)
        print(f"{label}(b) = sum_{{k=0}}^20 {label}_k b^k, "
              f"{label}_{{20-k}}={label}_k")
        for k in range(11):
            print(f"{label}_{k} = {sp.factor(poly.nth(k))}")


def print_table():
    """Evaluate the same exact formula for representative innovation laws."""
    g = g_dep_general()
    laws = (
        ("Exp = Gamma(1)", gamma_centered_moments(1)),
        ("Gamma(4)", gamma_centered_moments(4)),
        ("Lognormal sigma=0.5", lognormal_centered_moments(0.5)),
    )
    print(f"{'innovation':<24} {'b':>4} {'g_dep':>10}")
    for name, moments in laws:
        for bb in (0, sp.Rational(2, 5), sp.Rational(4, 5)):
            value = float(sp.N(g.subs(moments).subs(b, bb), 16))
            print(f"{name:<24} {float(bb):4.1f} {value:10.6f}")


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if stage == "verify":
        verify()
    elif stage == "table":
        print_table()
    elif stage == "coefficients":
        print_coefficients()
    else:
        raise SystemExit("usage: ma1_general_moments.py "
                         "{verify|table|coefficients}")
