# Ku-Dep-PMM code supplement

Reproducible code and data for *Lag-augmented HAC-weighted polynomial
estimating functions for regression with dependent non-Gaussian errors*.

This container is deliberately code-only: it excludes the manuscript,
internal planning notes, and submission correspondence. The processed monthly
series used by the fixed-design residual bootstrap are included in `data/`.

## Environment

Python 3.10 or newer is recommended. Install `requirements.txt`, then run:

```bash
python run_verification.py
```

The verification runner executes the exact Schur, MA(1), AR(1), adaptive-score,
Gaussian-neutrality, and ablation gates. Experiment scripts are flat modules;
run them from `experiments/`, as documented in their module headers. Full
Monte Carlo replications and SHA-256 hashes are under `results/wp_e1_e2/`.

The fourteen-series semi-real residual panel of the manuscript (Section 8)
is reproduced by `python phaseC_real_residuals.py mc_full` from
`experiments/`; it writes `results/phaseC_extended.csv` with raw and
1%-trimmed normalized slope variances for every estimator (seed 31,
1500 replications per series).

The Lean file contains the scalar one-addition Schur kernel and requires a
separate Lean 4/mathlib project to compile.

## License

MIT. See `LICENSE`.
