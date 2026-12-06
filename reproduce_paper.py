#!/usr/bin/env python3
"""Reproduce the results and figures of the paper from the input data.

Runs the scripts in scripts/ in order, each in its own process, and stops at the first error.
The polystyrene data are not redistributed: place data/ps285k.txt first (see data/README.md).

  python reproduce_paper.py            # everything (about 20 min on 4 cores)
  python reproduce_paper.py --quick    # real data and figures only; the synthetic study and the
                                       # robustness checks are read from the archived results/
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    ("get_data.py", "blood data of Skalak et al. (download)", False),
    ("real_data.py", "polystyrene and blood: fits, maps, profiles, comparisons, flow bands", False),
    ("figure_data.py", "extra arrays for the figures", False),
    ("synthetic_study.py", "2400 synthetic data sets", True),
    ("robustness_checks.py", "brute-force check, unbounded LM, bootstrap, coverage, flow-band check", True),
    ("truncation_study.py", "truncation test: low-rate points removed one at a time", True),
    ("make_figures.py", "figures/fig1-fig7", False),
    ("graphical_abstract.py", "figures/graphical_abstract", False),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the synthetic study and the robustness checks")
    args = ap.parse_args()
    if not (ROOT / "data" / "ps285k.txt").exists():
        sys.exit("data/ps285k.txt is missing; see data/README.md for the source of the polystyrene data.")
    for script, what, long in STAGES:
        if script == "get_data.py" and (ROOT / "data" / "skalak1981_blood.txt").exists():
            print(f"[skip] {script}: data/skalak1981_blood.txt is present")
            continue
        if long and args.quick:
            print(f"[skip] {script}: --quick, archived results are used")
            continue
        print(f"[run ] {script}: {what}", flush=True)
        t0 = time.time()
        subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)
        print(f"       done in {time.time() - t0:.0f} s", flush=True)
    print(f"\nResults in {ROOT / 'results'}, figures in {ROOT / 'figures'}")
