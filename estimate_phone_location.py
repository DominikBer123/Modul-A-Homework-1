"""
Estimate lost phone location using Levenberg-Marquardt
------------------------------------------------------
Known base station coordinates:
  Station 1: [-1,  1]
  Station 2: [ 5, 10]
  Station 3: [-2,  7]

Run:
    python estimate_phone_location.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

from ping_station_1 import ping_station_1
from ping_station_2 import ping_station_2
from ping_station_3 import ping_station_3

# ── 1. Collect N measurements and compute mean distances ──────────────
N = 1000

BASE_STATIONS = np.array([
    [-1.0,  1.0],   # Station 1
    [ 5.0, 10.0],   # Station 2
    [-2.0,  7.0],   # Station 3
])

print(f"Collecting {N} measurements from each station...")

d1_raw = np.array([ping_station_1() for _ in range(N)])
d2_raw = np.array([ping_station_2() for _ in range(N)])
d3_raw = np.array([ping_station_3() for _ in range(N)])

d_mean = np.array([d1_raw.mean(), d2_raw.mean(), d3_raw.mean()])

print("Mean distances:")
print(f"  Station 1: {d_mean[0]:.4f} m  (std: {d1_raw.std():.4f})")
print(f"  Station 2: {d_mean[1]:.4f} m  (std: {d2_raw.std():.4f})")
print(f"  Station 3: {d_mean[2]:.4f} m  (std: {d3_raw.std():.4f})")

# ── 2. Define residual function for Levenberg-Marquardt ───────────────
# Weights = 1 / noise_std  (stations with less noise contribute more)
#   Station 1: noise_std = 0.13 * 1.2 = 0.156
#   Station 2: noise_std = 0.32 * 1.2 = 0.384
#   Station 3: noise_std = 0.74 * 1.2 = 0.888
NOISE_STD = np.array([0.13 * 1.2, 0.32 * 1.2, 0.74 * 1.2])
WEIGHTS   = 1.0 / NOISE_STD

# Weighted residual i = w_i * (predicted_distance_i - measured_distance_i)
def residuals(p):
    return WEIGHTS * np.array([
        np.linalg.norm(p - bs) - d
        for bs, d in zip(BASE_STATIONS, d_mean)
    ])

# ── 3. Run Levenberg-Marquardt optimisation ───────────────────────────
p0 = np.array([-10.0, 0.0])   # initial guess (centre of arena)

result = least_squares(
    residuals,
    p0,
    method='lm',             # Levenberg-Marquardt
    ftol=1e-9,
    xtol=1e-9,
    gtol=1e-9,
    max_nfev=500,
    verbose=2,               # print iteration progress
)

p_est = result.x

# ── 4. Display results ────────────────────────────────────────────────
print("\n=== Levenberg-Marquardt result ===")
print(f"  Estimated phone position: [{p_est[0]:.4f}, {p_est[1]:.4f}]")
print(f"  Cost (0.5 * sum of squared residuals): {result.cost:.6f}")
print(f"  Optimality: {result.optimality:.2e}")
print(f"  Exit message: {result.message}")

# ── 5. Visualise ──────────────────────────────────────────────────────
theta = np.linspace(0, 2 * np.pi, 360)
colors = ['tab:red', 'tab:green', 'tab:blue']
labels = ['Station 1', 'Station 2', 'Station 3']

fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect('equal')
ax.grid(True)

for k, (bs, d, color, label) in enumerate(zip(BASE_STATIONS, d_mean, colors, labels)):
    # Distance circle
    cx = bs[0] + d * np.cos(theta)
    cy = bs[1] + d * np.sin(theta)
    ax.plot(cx, cy, '--', color=color, linewidth=1.2, label=f'{label} circle')
    # Base station marker
    ax.plot(bs[0], bs[1], 's', color=color, markersize=10,
            markerfacecolor=color, label=label)

# Estimated position
ax.plot(p_est[0], p_est[1], 'k*', markersize=16, markerfacecolor='yellow',
        markeredgewidth=1.5,
        label=f'Estimate [{p_est[0]:.2f}, {p_est[1]:.2f}]')

ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title(f'Phone Location Estimate via Levenberg-Marquardt  (N={N})')
ax.legend(loc='best')
ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)
plt.tight_layout()
plt.show()
