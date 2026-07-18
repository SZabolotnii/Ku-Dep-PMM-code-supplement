# Regression-protected ablation (formalizes sec. 6.3 of the 2026-07-17 audit
# DEP_PMM_CORRELATED_PAPER_PATP_COMPARISON): decompose the dep-PMM2 gain into
#   (a) HAC/long-run reweighting of the LOCAL basis {e, e^2}   (what the
#       Palahin-school 2016/2021 line optimizes, translated to our setting)
#   (b) CROSS-LAG basis expansion {e*e_1, e^2*e_1, e*e_1^2}    (our addition)
#
# DGP: MA(1)-Exp b=0.8, trend regressor, n=1000 (audit's scenario).
# Assertion gates encode the audit's qualitative claim: the increment over
# PMM2-iid comes (almost) entirely from (b), not (a), in this DGP.
import numpy as np

from phaseB_grid import (basis_spec, ols_slope, pmm2_iid_slope, dep_slope,
                         build_oracle, gen_eps, BETA_TRUE)

LOCAL_SPEC = [(1, 0, 0), (2, 0, 0)]          # {e, e^2}
FULL_SPEC = basis_spec((1,))                  # + cross-lag monomials
REPS = 1500
N = 1000


def run():
    rng = np.random.default_rng(2027)
    orc_loc = build_oracle(rng, "ma", 0.8, "exp", LOCAL_SPEC, 1)
    orc_full = build_oracle(rng, "ma", 0.8, "exp", FULL_SPEC, 1)
    t = np.arange(1, N + 1)
    x = 2.0 * (t / N - 0.5)
    est = np.empty((REPS, 6))
    for i in range(REPS):
        y = BETA_TRUE * x + gen_eps(rng, N, "ma", 0.8, "exp")
        est[i] = (
            ols_slope(x, y),
            pmm2_iid_slope(x, y),
            dep_slope(x, y, LOCAL_SPEC, 1, 4),                    # local NW
            dep_slope(x, y, FULL_SPEC, 1, 4),                     # full NW
            dep_slope(x, y, LOCAL_SPEC, 1, 4, oracle=orc_loc),    # local orac
            dep_slope(x, y, FULL_SPEC, 1, 4, oracle=orc_full),    # full orac
        )
    nv = N * est.var(axis=0, ddof=1)
    names = ["ols", "pmm2_iid", "dep_local_NW", "dep_full_NW",
             "dep_local_orac", "dep_full_orac"]
    print(f"{'est':<16}{'n*var':>8}{'/ols':>8}")
    for k, nm in enumerate(names):
        print(f"{nm:<16}{nv[k]:>8.3f}{nv[k]/nv[0]:>8.3f}")

    r = {nm: nv[k] for k, nm in enumerate(names)}
    # Gates (audit sec. 6.3): local reweighting adds little; cross-lag adds a lot
    local_gain = 1 - r["dep_local_orac"] / r["pmm2_iid"]
    crosslag_gain = 1 - r["dep_full_orac"] / r["dep_local_orac"]
    assert abs(local_gain) < 0.08, f"local reweighting gain {local_gain:.3f}"
    assert crosslag_gain > 0.15, f"cross-lag gain {crosslag_gain:.3f}"
    assert r["dep_full_NW"] < 0.90 * r["pmm2_iid"], "full-NW must beat iid"
    print(f"\nGATES PASS: local-reweight gain {local_gain*100:.1f}% (~0), "
          f"cross-lag gain {crosslag_gain*100:.1f}% (dominant)")


if __name__ == "__main__":
    run()
