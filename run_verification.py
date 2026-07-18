#!/usr/bin/env python3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
commands = [
    (ROOT / "theory", [sys.executable, "verify_theorem_kernel.py"]),
    (ROOT / "theory", [sys.executable, "phaseB_gdep_closed_form.py", "g1"]),
    (ROOT / "theory", [sys.executable, "verify_wp_t1_t2.py"]),
    (ROOT / "experiments", [sys.executable, "verify_wp_e1_e2.py", "../results/wp_e1_e2"]),
    (ROOT / "experiments", [sys.executable, "phaseB_ablation.py"]),
]
for cwd, command in commands:
    print("+", " ".join(command), "(cwd=", cwd, ")", flush=True)
    subprocess.run(command, cwd=cwd, check=True)
print("ALL CODE-SUPPLEMENT VERIFICATION GATES PASS")
