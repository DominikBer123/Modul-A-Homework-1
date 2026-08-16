"""
Example: Calling ping station functions and displaying measurements
------------------------------------------------------------------
Run this script to see how to use the ping station functions.
The ping_station_*.py (or compiled .pyc) files must be in the same folder.

Run:
    python example_measurements.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt

from ping_station_1         import ping_station_1
from ping_station_2         import ping_station_2
from ping_station_3         import ping_station_3
from ping_station_1_unknown import ping_station_1_unknown
from ping_station_2_unknown import ping_station_2_unknown
from ping_station_3_unknown import ping_station_3_unknown

# ── 1. Single measurements ────────────────────────────────────────────
d1 = ping_station_1()
d2 = ping_station_2()
d3 = ping_station_3()

print("=== Single measurements (known base stations) ===")
print(f"  Station 1 (at [-1,  1]): d = {d1:.4f} m")
print(f"  Station 2 (at [ 5, 10]): d = {d2:.4f} m")
print(f"  Station 3 (at [-2,  7]): d = {d3:.4f} m")

# ── 2. Unknown base stations ──────────────────────────────────────────
# No argument → distance from the base station to the fixed first phone
d1u = ping_station_1_unknown()
d2u = ping_station_2_unknown()
d3u = ping_station_3_unknown()

print("\n=== Single measurements (unknown base stations, first phone) ===")
print(f"  Unknown station 1: d = {d1u:.4f} m")
print(f"  Unknown station 2: d = {d2u:.4f} m")
print(f"  Unknown station 3: d = {d3u:.4f} m")

# With [x, y] → distance from the base station to the chosen position
query_pos = [1.5, -2.0]
d1q = ping_station_1_unknown(query_pos)
print(f"\n  Unknown station 1 queried at {query_pos}: d = {d1q:.4f} m")

