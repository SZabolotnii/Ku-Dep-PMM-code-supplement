"""Independent artifact-level verification for WP-E1/WP-E2 outputs.

Run from experiments/ after ``phaseE_adaptive_gaussian.py all``:

    python3 verify_wp_e1_e2.py ../results/wp_e1_e2
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def numeric(row, key):
    return float(row[key])


def check(condition, label, detail):
    state = "PASS" if condition else "FAIL"
    print(f"[{state}] {label}: {detail}")
    if not condition:
        raise AssertionError(f"{label}: {detail}")


def main(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    e1_summary = read_csv(root / "wp_e1_adaptive_summary.csv")
    e1_rep = read_csv(root / "wp_e1_adaptive_replications.csv")
    e2_summary = read_csv(root / "wp_e2_gaussian_summary.csv")
    e2_rep = read_csv(root / "wp_e2_gaussian_replications.csv")
    reps = int(manifest["reps_per_cell"])

    check(len(e1_summary) == 14, "WP-E1 cell count", f"{len(e1_summary)} == 14")
    check(len(e2_summary) == 8, "WP-E2 cell count", f"{len(e2_summary)} == 8")
    count_e1 = Counter(r["tag"] for r in e1_rep)
    count_e2 = Counter(r["tag"] for r in e2_rep)
    check(
        set(count_e1.values()) == {reps},
        "WP-E1 replication count",
        f"all {len(count_e1)} cells have {reps} rows",
    )
    check(
        set(count_e2.values()) == {reps},
        "WP-E2 replication count",
        f"all {len(count_e2)} cells have {reps} rows",
    )

    e1_est = np.array(
        [
            [numeric(r, k) for k in ("ols", "pmm2_iid", "dep_nw", "dep_oracle", "adaptive_kernel")]
            for r in e1_rep
        ]
    )
    e2_est = np.array(
        [
            [
                numeric(r, k)
                for k in (
                    "ols",
                    "pmm2_iid",
                    "dep_local_nw",
                    "dep_full_nw",
                    "dep_local_oracle",
                    "dep_full_oracle",
                )
            ]
            for r in e2_rep
        ]
    )
    check(np.isfinite(e1_est).all(), "WP-E1 finite estimates", f"shape={e1_est.shape}")
    check(np.isfinite(e2_est).all(), "WP-E2 finite estimates", f"shape={e2_est.shape}")

    min_ok = min(numeric(r, "adaptive_ok_rate") for r in e1_summary)
    check(min_ok >= 0.99, "WP-E1 adaptive stability", f"min ok rate={min_ok:.3f}")

    regular = [
        r
        for r in e1_summary
        if r["innov"] == "gamma4" and int(r["n"]) >= 500
    ]
    fractions = [numeric(r, "dep_information_fraction_of_adaptive") for r in regular]
    check(
        min(fractions) >= 0.85 and max(fractions) <= 1.02,
        "WP-E1 regular information fraction",
        f"range={min(fractions):.3f}..{max(fractions):.3f}",
    )
    gamma_n200 = next(r for r in e1_summary if r["tag"] == "ma_b08_gamma4_n200")
    check(
        numeric(gamma_n200, "rel_adaptive_kernel") > numeric(gamma_n200, "rel_dep_nw"),
        "WP-E1 small-n plug-in penalty",
        (
            f"adaptive={numeric(gamma_n200, 'rel_adaptive_kernel'):.3f} > "
            f"dep={numeric(gamma_n200, 'rel_dep_nw'):.3f}"
        ),
    )

    oracle_dev = max(abs(numeric(r, "oracle_full_over_local") - 1.0) for r in e2_summary)
    check(
        oracle_dev < 0.01,
        "WP-E2 Gaussian oracle neutrality",
        f"max |full/local-1|={oracle_dev:.4f}",
    )
    plugin_large = [
        numeric(r, "plugin_full_over_local") for r in e2_summary if int(r["n"]) >= 1000
    ]
    check(
        max(plugin_large) < 1.10,
        "WP-E2 large-n plug-in cost",
        f"full/local range={min(plugin_large):.3f}..{max(plugin_large):.3f}",
    )

    # The naive PMM2-iid AR(.8), n=200 cell is the already-documented NR
    # explosion control, not a stable estimator to which a mean-bias gate can
    # be applied.  Keep it as an explicit safety reproduction and gate the
    # estimators under study separately.
    unstable = next(r for r in e1_summary if r["tag"] == "ar_p08_exp_n200")
    check(
        numeric(unstable, "rel_pmm2_iid") > 10.0,
        "Known naive-PMM2 safety failure reproduced",
        f"relative variance={numeric(unstable, 'rel_pmm2_iid'):.1f}",
    )
    max_bias = max(
        abs(numeric(row, key))
        for row in e1_summary + e2_summary
        for key in row
        if key.startswith("bias_") and key != "bias_pmm2_iid"
    )
    check(max_bias < 0.08, "Common bias gate", f"max |bias|={max_bias:.4f}")
    print("WP-E1/WP-E2 ARTIFACT VERIFICATION PASS")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../results/wp_e1_e2")
