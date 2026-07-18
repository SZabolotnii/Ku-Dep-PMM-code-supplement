# Closed-form g_dep for MA(1) errors via exact symbolic long-run correlants.
#
# Model: location theta, eps_t = eta_t + b*eta_{t-1}, eta iid centered with
# central moments m2..m6. Basis (true-moment centered):
#   B1 = eps_t
#   B2 = eps_t^2 - E eps^2
#   B3 = eps_t*eps_{t-1} - E[..]
#   B4 = eps_t^2*eps_{t-1} - E[..]
#   B5 = eps_t*eps_{t-1}^2 - E[..]
# Window of B_t is {eta_t, eta_{t-1}, eta_{t-2}} -> Gamma_l = 0 for |l| > 2,
# so F = Gamma_0 + sum_{l=1,2} (Gamma_l + Gamma_l^T) is an EXACT finite sum.
#
# Outputs:
#   J_lin, J_local({B1,B2}), J_full (5-basis) via Theorem 1;
#   g_dep(b) = sigma_opt^2 / LRV for Exp(1) innovations as an explicit
#   rational function of b; suboptimality of frozen iid-PMM2 weights.
# Gates:
#   G1 (Corollary 3, machine-proved symbolically for this basis):
#      at b=0 with GENERAL m2..m6, J_full == J_local exactly.
#   G2: b=0 Exp => g_dep == 1/2 == classical PMM2 g2 for Exp.
#   G3: b=0.8 Exp => matches MC oracle from phaseB_depmm_poc.py
#      (n*var 1.363, g_dep 0.421) within MC tolerance.
import sympy as sp

# ---------- symbolic moment engine ----------
N_ETA = 7  # eta_{t-2} .. eta_{t+4} enough for l = 0..2 windows
eta = sp.symbols(f"e0:{N_ETA}")  # e0 = eta_{t-2}, index shift +2
b = sp.Symbol("b")
m = {0: sp.Integer(1), 1: sp.Integer(0)}
for k in range(2, 7):
    m[k] = sp.Symbol(f"m{k}")


def E(expr):
    """Expectation of a polynomial in independent centered eta's."""
    expr = sp.expand(expr)
    total = sp.Integer(0)
    for term, coeff in expr.as_coefficients_dict().items():
        f = coeff
        for s, p in term.as_powers_dict().items():
            if s in eta:
                f *= m[int(p)]
            else:
                f *= s ** p
        total += f
    return sp.expand(total)


def eps(t):  # t = 0 means time t; index into eta with shift +2
    return eta[t + 2] + b * eta[t + 1]


def basis(t):
    raw = [
        eps(t),
        eps(t) ** 2,
        eps(t) * eps(t - 1),
        eps(t) ** 2 * eps(t - 1),
        eps(t) * eps(t - 1) ** 2,
    ]
    return [r - E(r) for r in raw]


def longrun_F(idx, pre=None):
    """pre: substitution dict applied entrywise BEFORE inversion (speed)."""
    B0 = basis(0)
    F = sp.zeros(len(idx), len(idx))
    for l in range(0, 3):
        Bl = basis(l)
        G = sp.Matrix(len(idx), len(idx),
                      lambda i, j: E(B0[idx[i]] * Bl[idx[j]]))
        F += G if l == 0 else (G + G.T)
    if pre:
        F = F.subs(pre)
    return sp.Matrix(len(idx), len(idx),
                     lambda i, j: sp.cancel(F[i, j]))


def sens(idx):
    """d_j = E[-dB_j/dtheta]; location model: d eps/d theta = -1 for every
    eps factor, so -d(prod)/dtheta = sum over factors of (d/d eps)(prod)."""
    e0, e1 = eps(0), eps(-1)
    d = [sp.Integer(1),
         E(2 * e0),
         E(e0 + e1),
         E(2 * e0 * e1 + e0 ** 2),
         E(e1 ** 2 + 2 * e0 * e1)]
    return sp.Matrix(d)


def J(idx, pre=None):
    F = longrun_F(idx, pre)
    d = sp.Matrix([sens(None)[i] for i in idx])
    if pre:
        d = d.subs(pre)
    w = F.LUsolve(d)
    return sp.cancel((d.T * w)[0, 0])


EXP_M = {m[2]: 1, m[3]: 2, m[4]: 9, m[5]: 44, m[6]: 265}

if __name__ == "__main__":
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"

    LRV = sp.expand(E((eps(0) + eps(1) + eps(2)) * eps(1)))
    print("LRV =", sp.factor(LRV), flush=True)  # expect m2*(1+b)^2

    if stage in ("all", "g1"):
        # ---- Gate G1: Corollary 3 machine-proof (general m2..m6, b=0) ----
        J_local_0 = J([0, 1], pre={b: 0})
        print("  [J_local at b=0 done]", flush=True)
        J_full_0 = J([0, 1, 2, 3, 4], pre={b: 0})
        print("  [J_full at b=0 done]", flush=True)
        diff0 = sp.simplify(J_full_0 - J_local_0)
        assert diff0 == 0, f"G1 FAILED: lag increment at b=0 is {diff0}"
        print("G1 PASS: b=0, general m2..m6 -> lag increment == 0 "
              "symbolically (Corollary 3 machine-proved for this basis).",
              flush=True)

    if stage in ("all", "exp"):
        # ---- Exp innovations: closed-form g_dep(b), rational in b ----
        # Direct 5x5 LUsolve over Q(b) swells; instead: entries of F and d
        # are POLYNOMIALS in b, so J_full = num(b)/det(b) with polynomial
        # num, det. Recover both by exact Lagrange interpolation from
        # pointwise rational solves (Schwartz-Zippel-safe: degrees << #points).
        J_lin = J([0], pre=EXP_M)
        J_loc = J([0, 1], pre=EXP_M)
        print("  [J_lin, J_local done]", flush=True)

        idx = [0, 1, 2, 3, 4]
        F_poly = longrun_F(idx, pre=EXP_M).applyfunc(sp.expand)
        d_poly = sp.Matrix([sens(None)[i] for i in idx]).subs(EXP_M)
        pts = [sp.Rational(k, 3) for k in range(1, 40)]
        det_vals, num_vals = [], []
        for p in pts:
            Fp = F_poly.subs(b, p)
            dp = d_poly.subs(b, p)
            det_p = Fp.det()
            w = Fp.LUsolve(dp)
            J_p = (dp.T * w)[0, 0]
            det_vals.append(det_p)
            num_vals.append(sp.nsimplify(J_p * det_p))
        x = b
        det_poly = sp.expand(sp.interpolate(list(zip(pts, det_vals)), x))
        num_poly = sp.expand(sp.interpolate(list(zip(pts, num_vals)), x))
        J_full = sp.cancel(num_poly / det_poly)
        print("  [J_full done via exact interpolation, "
              f"deg det={sp.degree(det_poly, b)}, "
              f"deg num={sp.degree(num_poly, b)}]", flush=True)
        g_dep_exp = sp.cancel(J_lin / J_full)
        g_loc_exp = sp.cancel(J_lin / J_loc)
        print("\ng_dep(b) [Exp innovations, location] =", flush=True)
        sp.pprint(sp.factor(g_dep_exp))

        g0 = sp.cancel(g_dep_exp.subs(b, 0))
        assert g0 == sp.Rational(1, 2), f"G2 FAILED: g_dep(0) = {g0}"
        print("\nG2 PASS: g_dep(0) = 1/2 = classical PMM2 g2(Exp).")

        val = float(g_dep_exp.subs(b, sp.Rational(4, 5)))
        lrv08 = float(sp.factor(LRV).subs(EXP_M).subs(b, sp.Rational(4, 5)))
        print(f"\nb=0.8: g_dep = {val:.4f}, implied n*var = {val*lrv08:.3f} "
              f"(MC oracle: 0.421, 1.363)")
        assert abs(val - 0.421) < 0.02, "G3 FAILED vs MC oracle"
        print("G3 PASS within MC tolerance.")

        print("\n b     g_local  g_dep   (Exp innovations, location)")
        for bb in (0, 0.2, 0.4, 0.6, 0.8, 1.0):
            gl = float(g_loc_exp.subs(b, sp.nsimplify(bb)))
            gd = float(g_dep_exp.subs(b, sp.nsimplify(bb)))
            print(f"{bb:4.1f}   {gl:6.3f}  {gd:6.3f}")
