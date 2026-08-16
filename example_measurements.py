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

# print("=== Single measurements (known base stations) ===")
# print(f"  Station 1 (at [-1,  1]): d = {d1:.4f} m")
# print(f"  Station 2 (at [ 5, 10]): d = {d2:.4f} m")
# print(f"  Station 3 (at [-2,  7]): d = {d3:.4f} m")

# # ── 2. Unknown base stations ──────────────────────────────────────────
# # No argument → distance from the base station to the fixed first phone
# d1u = ping_station_1_unknown()
# d2u = ping_station_2_unknown()
# d3u = ping_station_3_unknown()

# print("\n=== Single measurements (unknown base stations, first phone) ===")
# print(f"  Unknown station 1: d = {d1u:.4f} m")
# print(f"  Unknown station 2: d = {d2u:.4f} m")
# print(f"  Unknown station 3: d = {d3u:.4f} m")

# # With [x, y] → distance from the base station to the chosen position
# query_pos = [1.5, -2.0]
# d1q = ping_station_1_unknown(query_pos)
# print(f"\n  Unknown station 1 queried at {query_pos}: d = {d1q:.4f} m")


def Get_data_for_station(samples, position, station):
    if station == 0:
        d1_raw = np.array([ping_station_1_unknown(position[0]) for _ in range(samples)])
        d2_raw = np.array([ping_station_1_unknown(position[1]) for _ in range(samples)])
        d3_raw = np.array([ping_station_1_unknown(position[2]) for _ in range(samples)])
    elif station == 1:        
        d1_raw = np.array([ping_station_2_unknown(position[0]) for _ in range(samples)])
        d2_raw = np.array([ping_station_2_unknown(position[1]) for _ in range(samples)])
        d3_raw = np.array([ping_station_2_unknown(position[2]) for _ in range(samples)])
    elif station == 2:
        d1_raw = np.array([ping_station_3_unknown(position[0]) for _ in range(samples)])
        d2_raw = np.array([ping_station_3_unknown(position[1]) for _ in range(samples)])
        d3_raw = np.array([ping_station_3_unknown(position[2]) for _ in range(samples)])
    else:
        return 0
    
    d_mean = np.array([d1_raw.mean(), d2_raw.mean(), d3_raw.mean()])
    d_STD = np.array([d1_raw.std(), d2_raw.std(), d3_raw.std()])

    return d1_raw, d2_raw, d3_raw, d_mean, d_STD


def residual(p_estimate, stationID, positions, d_mean):
    return np.linalg.norm(p_estimate - positions[stationID]) - d_mean[stationID]

def residual_gradient(p_estimate, positions, stationID):
    x_i, y_i = positions[stationID]
    x_estimate, y_estimate = p_estimate

    delta_x = (x_estimate - x_i) / np.linalg.norm(p_estimate - positions[stationID])
    delta_y = (y_estimate - y_i) / np.linalg.norm(p_estimate - positions[stationID])
    return np.array([delta_x, delta_y])


def Jacobian_and_Residual(p_estimate, positions, d_mean):
    number_of_stations = len(positions)
    R = np.zeros(number_of_stations)    # we only have the residual values for every station [3,1] 
    J = np.zeros((number_of_stations, 2))    # we have dr/dx and dr/dy [3,2]
    
    for i in range(number_of_stations):
        delta_x, delta_y = residual_gradient(p_estimate, positions=positions, stationID=i)
        J[i] = [delta_x, delta_y] 
        R[i] = residual(p_estimate, stationID=i, positions=positions, d_mean=d_mean)
    return J, R


def WLS_LM_method(p0, positions, d_mean, weights, iterations=500, lamb=1e-2):
    P = np.copy(p0).astype(float)
    I = np.eye(2)

    history = [P]

    for iteration in range(iterations):
        J, R = Jacobian_and_Residual(P, positions, d_mean)
        current_cost = R.T @ weights @ R

        A = J.T @ weights @ J + lamb * I
        B = J.T @ weights @ R
        delta_P = -np.linalg.solve(A, B)

        P_trial = P + delta_P

        _, R_trial = Jacobian_and_Residual(P_trial, positions, d_mean)

        new_cost = R_trial.T @ weights @ R_trial

        if new_cost < current_cost:
            P = P_trial
            lamb = lamb / 2.0
            history.append(P)
        else:
            lamb = lamb * 2.0

        #print(f"iter={iteration:2d}, P={P}, cost={current_cost:.6f}, lambda={lamb:.6f}")
        if np.linalg.norm(delta_P) < 1e-8:
            print("Final iteration: " + str(iteration))
            break
        
        #print(R.shape, J.shape)

    return P, history, iteration


def LS_LM_method(p0, positions, d_mean, iterations=500, lamb=1e-2):
    P = np.copy(p0).astype(float)
    I = np.eye(2)

    history = [P]

    for iteration in range(iterations):
        J, R = Jacobian_and_Residual(P, positions=positions, d_mean=d_mean)
        current_cost = R.T @ R

        A = J.T @ J + lamb * I
        B = J.T @ R
        delta_P = -np.linalg.solve(A, B)

        P_trial = P + delta_P

        _, R_trial = Jacobian_and_Residual(P_trial, positions=positions, d_mean=d_mean)

        new_cost = R_trial.T @ R_trial

        if new_cost < current_cost:
            P = P_trial
            lamb = lamb / 2.0
            history.append(P)
        else:
            lamb = lamb * 2.0

        #print(f"iter={iteration:2d}, P={P}, cost={current_cost:.6f}, lambda={lamb:.6f}")

        if np.linalg.norm(delta_P) < 1e-8:
            print("Final iteration: " + str(iteration))
            break
        # print("====================")
        # print(R)
        # print("====================")
    
    return P, history, iteration




# INITIAL PREDISTION VALUE
N = 500

PHONE_POS = np.array(([5,5],[-5,1],[1,-7]))
STSTION_ESTIMATES = np.array(([0.0, 0.0],[0,0],[0,0])) 
BASE_STATIONS = np.zeros((3, 2))   # 3 stations, each (x,y)

for i in range(3):
    print("Station " + str(i+1))
    p0 = STSTION_ESTIMATES[i]  # initial guess (centre of arena)
    d1_raw, d2_raw, d3_raw, d_mean, d_STD = Get_data_for_station(N, position=PHONE_POS, station=i)
    p_est, history, iteration = LS_LM_method(p0, PHONE_POS, d_mean)
    print("Stattion "+ str(i+1)+" location:", p_est)
    print("\n")
    BASE_STATIONS[i] = p_est



    # ── 5. LM trajectory plot (same style as main plot) ───────────────────
    theta = np.linspace(0, 2 * np.pi, 360)
    colors = ['tab:red', 'tab:green', 'tab:blue']
    labels = ['Known phone 1', 'Known phone 2', 'Known phone 3']

    history = np.array(history)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect('equal')
    ax.grid(True)

    # --- same circles and stations ---
    for k, (bs, d, color, label) in enumerate(zip(PHONE_POS, d_mean, colors, labels)):
        cx = bs[0] + d * np.cos(theta)
        cy = bs[1] + d * np.sin(theta)
        ax.plot(cx, cy, '--', color=color, linewidth=1.2, label=f'{label} circle')

        ax.plot(bs[0], bs[1], 's', color=color, markersize=10,
                markerfacecolor=color, label=label)

    # --- LM path ---
    if len(history) > 1:
        ax.plot(history[:, 0], history[:, 1],
                'm-o', linewidth=2, markersize=5,
                label='LM path')

    # --- start point ---
    ax.plot(history[0, 0], history[0, 1],
            'go', markersize=10, label='Start')

    # --- final estimate ---
    ax.plot(p_est[0], p_est[1],
            'k*', markersize=16, markerfacecolor='yellow',
            markeredgewidth=1.5,
            label=f'Station [{p_est[0]:.2f}, {p_est[1]:.2f}]')

    # --- labels and formatting ---
    ax.set_xlabel('x (m)')
    ax.set_ylabel('y (m)')
    ax.set_title(f'LM Convergence Path  (N={N})')

    ax.set_xlim(-12, 12)
    ax.set_ylim(-12, 12)

    handles, labels_unique = ax.get_legend_handles_labels()
    unique = dict(zip(labels_unique, handles))
    ax.legend(unique.values(), unique.keys(), loc='best')

    plt.tight_layout()
    plt.show()

# print(BASE_STATIONS)



# LOOKING FOR THE UNKNOWN PHONE LOCATION
d1_raw = np.array([ping_station_1_unknown() for _ in range(N)])
d2_raw = np.array([ping_station_2_unknown() for _ in range(N)])
d3_raw = np.array([ping_station_3_unknown() for _ in range(N)])

d_mean = np.array([d1_raw.mean(), d2_raw.mean(), d3_raw.mean()])

print("Mean distances for unknown phone with ", str(N) ," samples:")
print(f"  Station 1: {d_mean[0]:.4f} m  (std: {d1_raw.std():.4f})")
print(f"  Station 2: {d_mean[1]:.4f} m  (std: {d2_raw.std():.4f})")
print(f"  Station 3: {d_mean[2]:.4f} m  (std: {d3_raw.std():.4f})")

# STANDARD DIVIATION FOR EVERY STARTION + WEIGHTS
NOISE_STD = np.array([d1_raw.std(), d2_raw.std(), d3_raw.std()])
WEIGHTS = np.diag(1.0 / (NOISE_STD**2))


# INITIAL PREDISTION VALUE
p0 = np.array([2.0, -2.0])   # initial guess (centre of arena)

#p_est, history, iteration = WLS_LM_method(p0, BASE_STATIONS, d_mean, WEIGHTS)
p_est, history, iteration = WLS_LM_method(p0, BASE_STATIONS, d_mean, weights=WEIGHTS)



# ── 4. Display results ────────────────────────────────────────────────
print("\n=== Levenberg-Marquardt result with weights ===")
print(f"  Estimated phone position: [{p_est[0]:.4f}, {p_est[1]:.4f}]")



# ── 5. LM trajectory plot (same style as main plot) ───────────────────
theta = np.linspace(0, 2 * np.pi, 360)
colors = ['tab:red', 'tab:green', 'tab:blue']
labels = ['Station 1', 'Station 2', 'Station 3']
history = np.array(history)

fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect('equal')
ax.grid(True)

# --- same circles and stations ---
for k, (bs, d, color, label) in enumerate(zip(BASE_STATIONS, d_mean, colors, labels)):
    cx = bs[0] + d * np.cos(theta)
    cy = bs[1] + d * np.sin(theta)
    ax.plot(cx, cy, '--', color=color, linewidth=1.2, label=f'{label} circle')

    ax.plot(bs[0], bs[1], 's', color=color, markersize=10,
            markerfacecolor=color, label=label)

# --- LM path ---
if len(history) > 1:
    ax.plot(history[:, 0], history[:, 1],
            'm-o', linewidth=2, markersize=5,
            label='LM path')

# --- start point ---
ax.plot(history[0, 0], history[0, 1],
        'go', markersize=10, label='Start')

# --- final estimate ---
ax.plot(p_est[0], p_est[1],
        'k*', markersize=16, markerfacecolor='yellow',
        markeredgewidth=1.5,
        label=f'Final [{p_est[0]:.2f}, {p_est[1]:.2f}]')

# --- labels and formatting ---
ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.set_title(f'LM Convergence Path  (N={N})')

ax.set_xlim(-12, 12)
ax.set_ylim(-12, 12)

handles, labels_unique = ax.get_legend_handles_labels()
unique = dict(zip(labels_unique, handles))
ax.legend(unique.values(), unique.keys(), loc='best')

plt.tight_layout()
plt.show()