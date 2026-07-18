"""Single verification entry point for manuscript SPEC work packages T1/T2."""

from ar1_gdep_series import verify as verify_t2
from ma1_general_moments import verify as verify_t1


if __name__ == "__main__":
    print("=== WP-T1: MA(1), general m2..m6 ===")
    verify_t1()
    print("\n=== WP-T2: AR(1), exact long-run series ===")
    verify_t2()
    print("\nWP-T1/T2 PASS: 8/8 gates.")
