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
import autograd.numpy as anp
from autograd import jacobian

from ping_station_1 import ping_station_1
from ping_station_2 import ping_station_2
from ping_station_3 import ping_station_3

# ── 1. Collect N measurements and compute mean distances ──────────────
N = 500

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

# STANDARD DIVIATION FOR EVERY STARTION + WEIGHTS
NOISE_STD = np.array([d1_raw.std(), d2_raw.std(), d3_raw.std()])
WEIGHTS = np.diag(1.0 / (NOISE_STD**2))


BASE_STATIONS_AG = anp.array(BASE_STATIONS)
d_mean_AG = anp.array(d_mean)



def residual_vector(p):
    return anp.array([
        anp.sqrt(anp.sum((p - bs)**2)) - d
        for bs, d in zip(BASE_STATIONS_AG, d_mean_AG)
    ])

jacobian_fun = jacobian(residual_vector)


def residual(p_estimate,stationID):
    return np.linalg.norm(p_estimate - BASE_STATIONS[stationID]) - d_mean[stationID]

def residual_gradient(p_estimate,stationID):
    x_i, y_i =  BASE_STATIONS[stationID]
    x_estimate, y_estimate = p_estimate

    delta_x = (x_estimate - x_i)/ np.linalg.norm(p_estimate-BASE_STATIONS[stationID])
    delta_y = (y_estimate - y_i)/ np.linalg.norm(p_estimate-BASE_STATIONS[stationID])
    return np.array([delta_x,delta_y])


def Jacobian_and_Residual(p_estimate):
    number_of_stations = len(BASE_STATIONS)
    R = np.zeros(number_of_stations)    # we only have the residual values for every station [3,1] 
    J = np.zeros((number_of_stations, 2))    # we have dr/dx and dr/dy [3,2]
    
    for i in range(number_of_stations):
        delta_x, delta_y = residual_gradient(p_estimate, i)
        J[i] = [delta_x, delta_y] 
        R[i]=residual(p_estimate,i)
    return J, R

def WLS_LM_method(p0, iterations=500, lamb=1e-2):
    P = np.copy(p0).astype(float)
    I = np.eye(2)

    history = [P]

    for iteration in range(iterations):
        R = np.array(residual_vector(P))
        J = np.array(jacobian_fun(P))
        current_cost = R.T @ WEIGHTS @ R

        A = J.T @ WEIGHTS @ J + lamb * I
        B = J.T @ WEIGHTS @ R
        delta_P = -np.linalg.solve(A, B) # we used this to notate Ax=B, we could have used inv nupy function but it is more cimpute intensee and prone to small errors when converting

        P_trial = P + delta_P # calculates the new [x,y] koordinates

        _, R_trial = Jacobian_and_Residual(P_trial)


        new_cost = R_trial.T @ WEIGHTS @ R_trial #This is the new cost function for that we can use to evaluate everything

        # here we compare the cot function pre and post calculation to see if we get a better result. If not then it is what it is and we can get stuck in a local minimum.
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
        
        #print(P)

    return P, history,iteration

def LS_LM_method(p0, iterations=500, lamb=1e-2):
    P = np.copy(p0).astype(float)
    I = np.eye(2)

    history = [P]

    for iteration in range(iterations):
        #J, R = Jacobian_and_Residual(P)
        R = np.array(residual_vector(P))
        J = np.array(jacobian_fun(P))
        current_cost = R.T @ R

        A = J.T @ J + lamb * I
        B = J.T @ R
        delta_P = -np.linalg.solve(A, B) # we used this to notate Ax=B, we could have used inv nupy function but it is more cimpute intensee and prone to small errors when converting

        P_trial = P + delta_P # calculates the new [x,y] koordinates

        _, R_trial = Jacobian_and_Residual(P_trial)


        new_cost = R_trial.T @ R_trial #This is the new cost function, that we can use to evaluate everything

        # here we compare the cot function pre and post calculation to see if we get a better result. If not then it is what it is and we can get stuck in a local minimum.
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
        
        #print(P)

    return P, history,iteration



# INITIAL PREDISTION VALUE
p0 = np.array([5.0, 5.0])   # initial guess (centre of arena)

p_est, history, iteration = WLS_LM_method(p0)


# ── 4. Display results ────────────────────────────────────────────────
print("\n=== Levenberg-Marquardt result with weights ===")
print(f"  Estimated phone position: [{p_est[0]:.4f}, {p_est[1]:.4f}]")

#===============================================================
# p0 = np.array([5.0, 5.0])   # initial guess (centre of arena)
# p_est, history, iteration = LS_LM_method(p0)
# # ── 4. Display results ────────────────────────────────────────────────
# print("\n=== Levenberg-Marquardt result with weights ===")
# print(f"  Estimated phone position: [{p_est[0]:.4f}, {p_est[1]:.4f}]")
#===============================================================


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




