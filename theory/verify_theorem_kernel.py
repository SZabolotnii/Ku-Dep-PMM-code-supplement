# Exact-arithmetic verification of the kernel identity of Theorem 1
# (THEOREM_LAG_MONOTONICITY.md):
#
#   d'^T F'^{-1} d'  =  d1^T F11^{-1} d1  +  dt2^T S^{-1} dt2        (*)
#   S   = F22 - F21 F11^{-1} F12,   dt2 = d2 - F21 F11^{-1} d1
#
# over random RATIONAL SPD matrices with fractions.Fraction (no floats).
# The identity is a polynomial identity in the entries (after clearing
# denominators); exact validation at many random rational points is a
# Schwartz-Zippel-style proof. Also checks the scalar recursion step
# (k=1) and the equality criterion (iii).
from fractions import Fraction
import random

random.seed(20260717)


def rand_frac(lo=-6, hi=6, den=7):
    return Fraction(random.randint(lo, hi), random.randint(1, den))


def rand_spd(n):
    """A^T A + I with random rational A -> SPD with rational entries."""
    A = [[rand_frac() for _ in range(n)] for _ in range(n)]
    M = [[sum(A[k][i] * A[k][j] for k in range(n)) + (1 if i == j else 0)
          for j in range(n)] for i in range(n)]
    return M


def mat_vec(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


def solve(M, b):
    """Exact Gaussian elimination M x = b (M square, rational, invertible)."""
    n = len(M)
    A = [row[:] + [b[i]] for i, row in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[p] = A[p], A[c]
        piv = A[c][c]
        A[c] = [x / piv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [A[r][j] - f * A[c][j] for j in range(n + 1)]
    return [A[i][n] for i in range(n)]


def quad(M, v):
    """v^T M^{-1} v exactly."""
    return sum(vi * xi for vi, xi in zip(v, solve(M, v)))


def check_instance(m, k):
    n = m + k
    Fp = rand_spd(n)
    dp = [rand_frac() for _ in range(n)]
    F11 = [row[:m] for row in Fp[:m]]
    F12 = [row[m:] for row in Fp[:m]]
    F21 = [row[:m] for row in Fp[m:]]
    F22 = [row[m:] for row in Fp[m:]]
    d1, d2 = dp[:m], dp[m:]

    lhs = quad(Fp, dp)

    # S = F22 - F21 F11^{-1} F12 ; dt2 = d2 - F21 F11^{-1} d1
    Finv_cols = [solve(F11, [F12[i][j] for i in range(m)]) for j in range(k)]
    S = [[F22[i][j] - sum(F21[i][l] * Finv_cols[j][l] for l in range(m))
          for j in range(k)] for i in range(k)]
    w = solve(F11, d1)
    dt2 = [d2[i] - sum(F21[i][l] * w[l] for l in range(m)) for i in range(k)]

    rhs = quad(F11, d1) + quad(S, dt2)
    assert lhs == rhs, f"identity (*) FAILED at (m,k)=({m},{k})"
    assert quad(S, dt2) >= 0, "increment negative?!"

    # equality criterion (iii): force dt2 = 0 by setting d2 := F21 F11^{-1} d1
    d2_eq = [sum(F21[i][l] * w[l] for l in range(m)) for i in range(k)]
    dp_eq = d1 + d2_eq
    assert quad(Fp, dp_eq) == quad(F11, d1), "equality criterion FAILED"


def check_scalar_step():
    """k=1 recursion: J' = J + (d2 - f21^T F11^{-1} d1)^2 / (f22 - f21^T F11^{-1} f21)."""
    for _ in range(100):
        m = random.randint(1, 4)
        check_instance(m, 1)


if __name__ == "__main__":
    trials = 0
    for m in (1, 2, 3, 4):
        for k in (1, 2, 3):
            for _ in range(200 // (m + k)):
                check_instance(m, k)
                trials += 1
    check_scalar_step()
    print(f"OK: identity (*), nonnegativity, and equality criterion verified "
          f"exactly on {trials + 100} random rational SPD instances "
          f"(m<=4, k<=3). No floating point involved.")
