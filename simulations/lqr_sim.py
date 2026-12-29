import numpy as np
from tqdm import tqdm 

from pyquaternion import Quaternion 
import control as ct  
from scipy.integrate import solve_ivp

from core.craft import Craft 
from core.environment import Environment
from core.disturbances import sine_bias
from core.dynamics import state_derivative_fb
from core.plotting import plot_attitude, plot_omega, plot_torque, animate

import matplotlib.pyplot as plt


def setup():

    #define craft...
    craft = Craft(
            q_axis=np.eye(3),
            q_angle=np.array([0.1, 0.2, 0.3]),  # Initial tilt
            initial_omega=np.array([0.05, -0.08, 0.03]), # Starting at rest
            inertia_matrix=np.diag([10.0, 15.0, 20.0]),
            shape_vector=(0.3, 0.2, 0.5),
        )
    

    #define disturbances...
    dist_table = sine_bias(
        n_samples=3000,
        dt=0.01,
        amplitudes=[[0.5], [0.5], [0.5]],  # 0.5 Nm push
        frequencies=[[50.0], [35.0], [52.0]], # Oscillation speed
        phases=[[0.0], [0.0], [0.0]],
        bias=[0.2, 0.2, 0.2],              # Constant wind
    )


    #define target states (waypoints) ...
    x_start = craft.x0[[1,2,3,4,5,6]].copy()

    q_transition =  Quaternion([0.80, 0.05, 0.25, 0.30])
    x_transition = np.concatenate([q_transition.elements[1:], [0.0, 0.0, 0.0]])
    
    q_belly = Quaternion(axis=[0, 1, 0], angle=np.pi/2)
    x_belly = np.concatenate([q_belly.elements[1:], [0.0, 0.0, 0.0]])

    q_upright = Quaternion(axis=[0, 0, 1], angle=0.0)
    x_upright = np.concatenate([q_upright.elements[1:], [0.0, 0.0, 0.0]])

    t_start = 0.0
    t_transition = 5.0
    t_belly = 10.0      # Command: flip to belly
    t_upright = 20.0   # Command: flip upright
    t_end = 30.0

    waypoints = [
        (t_start, x_start),
        (t_transition, x_transition),
        (t_belly, x_belly),
        (t_upright, x_upright),
    ]
    
    return craft, dist_table, waypoints


def get_target(t, waypoints):
    current = waypoints[0][1]
    for t_wp, x_wp in waypoints:
        if t <= t_wp:
            break
        current = x_wp 

    return current 


def get_disturbance(t, dt, u_dist_table):
    """Interpolate the disturbance table for the current time."""
    idx = int(t / dt)
    if idx >= len(u_dist_table[0]):
        return u_dist_table[:, -1]
    
    return u_dist_table[:, idx]


def get_linear_model(craft):
    J_inv = craft.J_inv

    A_sys = np.block([
        [np.zeros((3, 3)), 0.5 * np.eye(3)],
        [np.zeros((3, 3)), np.zeros((3, 3))]
    ])

    B_sys = np.block([
        [np.zeros((3, 3))],
        [J_inv]
    ])

    Q = np.diag([1000.0, 1000.0, 1000.0, 100.0, 100.0, 100.0])  # Penalize state error
    R = np.diag([0.1, 0.1, 0.1])                  # Penalize control effort

    sys = ct.ss(A_sys, B_sys, np.eye(6), np.zeros((6, 3)))

    # Compute the LQR gain matrix K
    K, S, E = ct.lqr(sys, Q, R)

    return A_sys, B_sys, K


def expand_to_7state(x_hist_6):
    """Recover qw from the 3-vector and return a (N, 7) state history.

    qw is computed as sqrt(1 - |qv|^2) and sign-corrected for continuity.
    """
    n = x_hist_6.shape[0]
    x_hist_7 = np.zeros((n, 7))
    x_hist_7[:, 1:4] = x_hist_6[:, :3]
    x_hist_7[:, 4:7] = x_hist_6[:, 3:]

    qw = np.sqrt(np.maximum(1.0 - np.sum(x_hist_6[:, :3]**2, axis=1), 0.0))

    # Sign continuity: flip qw if it crosses zero relative to the previous sample
    for i in range(1, n):
        if qw[i] * qw[i-1] < 0:
            qw[i] = -qw[i]

    x_hist_7[:, 0] = qw
    return x_hist_7


def loop(craft, A_sys, B_sys, K, dist_table, waypoints, dt = 0.01, duration = 30.0):
    
    steps = int(duration/dt)
    x = craft.x0[[1, 2, 3, 4, 5, 6]].copy()

    t_hist, x_hist, u_hist, target_hist = [], [], [], [] 

    for i in tqdm(range(steps), desc="Simulating LQR Response"):
        t_now = i * dt 
        target = get_target(t_now, waypoints)
        
        target_adj = target.copy() 
        if np.dot(x[:3], target[:3]) < 0:
            target_adj[:3] = -target[:3]

        u_ctrl = -K @ (x - target_adj) 
        u_dist = get_disturbance(t_now, dt, dist_table)

        # 5. Log
        t_hist.append(t_now)
        x_hist.append(x.copy())
        u_hist.append(u_ctrl.copy())
        target_hist.append(target.copy())

        sol = solve_ivp(
            lambda t, x_in: state_derivative_fb(x_in, K, target_adj, u_dist, A_sys, B_sys),
            (t_now, t_now + dt),
            x,
            method='RK45'
        )

        x = sol.y[:, -1]

    return (np.array(t_hist), np.array(x_hist), np.array(u_hist), np.array(target_hist))

def main():
    craft, dist_table, waypoints = setup()
    A_sys, B_sys, K = get_linear_model(craft)

    t_hist, x_hist_6, u_hist, target_hist = loop(
        craft, A_sys, B_sys, K, dist_table, waypoints,
        dt=0.01, duration=30.0
    )

    x_hist_7 = expand_to_7state(x_hist_6)

    q_transition =  Quaternion([0.80, 0.05, 0.25, 0.30])
    x_transition = np.concatenate([q_transition.elements[1:], [0.0, 0.0, 0.0]])

    idx = int(6.0 / 0.01)
    print("LQR  qv:", x_hist_6[idx, :3], "  ω:", x_hist_6[idx, 3:6], "  target qv:", x_transition[:3])

    plot_attitude(t_hist, x_hist_7)
    plot_omega(t_hist, x_hist_7)
    plot_torque(t_hist, u_hist)
    anim = animate(t_hist, x_hist_7, craft.shape_vector, "LQR Belly flop Response", max_frames=500)

    plt.show(block=True)


if __name__ == "__main__":
    main()















