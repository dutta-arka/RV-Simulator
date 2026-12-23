#!/usr/bin/env python3
"""
Standalone entry point matching the original ``generator_simulation.py`` CLI interface
while delegating to the clean ``src/rv_simulator`` package.

Examples:
  python3 generator_simulation.py -file examples/sample_spectra/spectrum.csv -num_obs 3 -vel_list "[100,200,300]"
  python3 generator_simulation.py -mode auto -observed_spectrum obs.fits -fts_file custom.fits -num_obs 3 -vel_list "[100,200,300]"
  python3 generator_simulation.py -mode manual -orders_file my_orders.txt -fts_file custom.fits -num_obs 3 -vel_list "[100,200,300]"
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from rv_simulator.cli import main  # noqa: E402


if __name__ == "__main__":
    main()
