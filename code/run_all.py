"""Reproduce every result in the report from the raw CSVs.

    python run_all.py

Runs the five analysis scripts in order, then regenerates the LaTeX tables.
Outputs land in ../output/tables, ../output/figures and ../report/tables.
Compile the report afterwards with:

    cd ../report && pdflatex report.tex && pdflatex report.tex
"""

from __future__ import annotations

import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = [
    "part1_hedgefunds.py",
    "part2_momentum.py",
    "part3_replication.py",
    "part4_retirement.py",
    "part5_windfall.py",
    "make_tables.py",
]

if __name__ == "__main__":
    sys.path.insert(0, HERE)
    os.chdir(HERE)
    for s in SCRIPTS:
        print("\n" + "=" * 70 + f"\n  {s}\n" + "=" * 70)
        t0 = time.time()
        try:
            runpy.run_path(os.path.join(HERE, s), run_name="__main__")
        except SystemExit as e:
            if e.code:
                raise SystemExit("%s failed" % s)
        print(f"  -> done in {time.time() - t0:.1f}s")
    print("\nAll scripts completed.")
