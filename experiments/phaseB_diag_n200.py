import numpy as np
from phaseB_grid import (basis_spec, ols_slope, pmm2_iid_slope,
                         pmm2_iid_guarded_slope, dep_slope,
                         gen_eps_fast_ar, BETA_TRUE, NW_L)
from phaseB_prewhiten import dep_slope_pw

rng = np.random.default_rng(777)
n, reps = 200, 3000
spec, M = basis_spec((1,)), 1
t = np.arange(1, n + 1); x = 2.0*(t/n - 0.5)
est = np.empty((reps, 5))
for i in range(reps):
    y = BETA_TRUE*x + gen_eps_fast_ar(rng, n, 0.8, "exp")
    est[i] = (ols_slope(x, y), pmm2_iid_slope(x, y),
              pmm2_iid_guarded_slope(x, y),
              dep_slope(x, y, spec, M, NW_L["ar"]), dep_slope_pw(x, y, spec, M))
names = ["ols", "iid_raw", "iid_guard", "dep_NW", "dep_PW"]
q = np.percentile(est, [1, 25, 50, 75, 99], axis=0)
err = est - BETA_TRUE
print(f"{'est':<8}{'n*var':>9}{'n*var(tr1%)':>12}{'IQR':>8}{'P(|err|>1)':>11}")
for k, nm in enumerate(names):
    e = est[:, k]
    lo, hi = np.percentile(e, [1, 99])
    tr = e[(e >= lo) & (e <= hi)]
    print(f"{nm:<8}{n*e.var(ddof=1):>9.2f}{n*tr.var(ddof=1):>12.2f}"
          f"{q[3,k]-q[1,k]:>8.3f}{np.mean(np.abs(err[:,k])>1):>11.4f}")
