import numpy as np 
from tqdm import tqdm 

from pyquaternion import Quaternion 
import do_mpc 
import casadi as ca 

from core.craft import Craft 
from core.disturbances import sine_bias 
from core.plotting import plot_attitude, plot_omega, plot_torque, animate 
from core.dynamics import build_mpc_model

import matplotlib.pyplot as plt 

def setup():

    craft = Craft(
    q_axis=np.eye(3),
    q_angle=np.array([0.1, 0.2, 0.3]), 
    initial_omega=np.array([0.05, -0.08, 0.03]),
    inertia_matrix=np.diag([10.0, 15.0, 20.0]),
    shape_vector=(0.3, 0.2, 0.5), 
    )

    dist_table = sine_bias(
        n_samples=3000,
        dt=0.01,
        amplitudes=[[0.5], [0.5], [0.5]],  # 0.5 Nm push
        frequencies=[[50.0], [35.0], [52.0]], # Oscillation speed
        phases=[[0.0], [0.0], [0.0]],
        bias=[0.2, 0.2, 0.2],              # Constant wind
    )

    x_start = craft.x0.copy()

    q_transition = Quaternion([0.80, 0.05, 0.25, 0.30]).normalised
    x_transition = np.concatenate([q_transition.elements, [0.0, 0.0, 0.0]])

    q_belly = Quaternion(axis=[0, 1, 0], angle=np.pi/2)
    x_belly = np.concatenate([q_belly.elements, [0.0, 0.0, 0.0]])

    q_upright = Quaternion(axis=[0, 0, 1], angle=0.0)
    x_upright = np.concatenate([q_upright.elements, [0.0, 0.0, 0.0]])

    t_start = 0.0
    t_transition = 5.0
    t_belly = 10.0
    t_upright = 20.0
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


def get_disturbance(t, dt, table):
    table = np.asarray(table)
    idx = int(float(np.asarray(t).flatten()[0]) / dt)
    idx = max(0, min(idx, table.shape[1] - 1))
    return table[:, idx].astype(float).flatten()


def build_mpc(model, waypoints, dist_table, state_holder,
              n_horizon=100, t_step=0.01,
              q_diag=None, r_diag=None, u_bound=10.0):
    if q_diag is None:
        q_diag = [0.0, 10000.0, 10000.0, 10000.0, 1000.0, 1000.0, 1000.0]
    if r_diag is None:
        r_diag = [1.0, 1.0, 1.0]

    Q = np.diag(q_diag)
    R = np.diag(r_diag)

    mpc = do_mpc.controller.MPC(model)
    mpc.settings.n_horizon = n_horizon
    mpc.settings.t_step = t_step 

    x_vec = ca.vertcat(model.x['q'], model.x['omega'])
    err = x_vec - model.tvp['x_target']

    mterm = ca.mtimes(err.T, ca.mtimes(Q, err))

    u_vec = ca.vertcat(model.u['u'])
    lterm = mterm + ca.mtimes(u_vec.T, ca.mtimes(R, u_vec))

    mpc.bounds['lower', '_u', 'u'] = -u_bound
    mpc.bounds['upper', '_u', 'u'] =  u_bound

    mpc.set_objective(mterm = mterm, lterm = lterm)
    mpc.settings.nlpsol_opts = {'ipopt.print_level': 0, 'print_time': 0}

    tvp_template = mpc.get_tvp_template()

    def tvp_fun(t_now):
        x0_now = state_holder['x0']
        for k in range(mpc.settings.n_horizon):
            t_k = t_now + k * t_step

            tgt = get_target(t_k, waypoints).copy()
            if np.dot(x0_now[:4], tgt[:4]) < 0:
                tgt[:4] = -tgt[:4]
            for i in range(7):
                tvp_template['_tvp', k, 'x_target', i] = float(tgt[i])

            dist = get_disturbance(t_k, t_step, dist_table)
            for i in range(3):
                tvp_template['_tvp', k, 'u_dist', i] = float(dist[i])

        return tvp_template

    mpc.set_tvp_fun(tvp_fun)
    mpc.set_rterm(u=0.0)
    mpc.setup()

    return mpc


def build_simulator(model, waypoints, dist_table, t_step = 0.01):
    simulator = do_mpc.simulator.Simulator(model)
    simulator.settings.t_step = t_step 

    sim_tvp_template = simulator.get_tvp_template() 

    def sim_tvp_fun(t_now):
        tgt = get_target(t_now, waypoints)
        for i in range(7):
            sim_tvp_template['x_target', i] = float(tgt[i])

        dist = get_disturbance(t_now, t_step, dist_table)
        for i in range(3):
            sim_tvp_template['u_dist', i] = float(dist[i])

        return sim_tvp_template


    simulator.set_tvp_fun(sim_tvp_fun)
    simulator.setup()

    return simulator


def loop(craft, mpc, simulator, waypoints, state_holder, dt = 0.01, duration = 30.0):
    steps = int(duration/dt)
    x = craft.x0.copy()

    state_holder['x0'] = x.copy()
    mpc.x0 = x.reshape(-1, 1)
    mpc.set_initial_guess() 

    simulator.x0 = x.reshape(-1, 1)
    simulator.set_initial_guess()

    t_hist, x_hist, u_hist = [], [], []

    for i in tqdm(range(steps), desc="Simulating MPC Response"):
        t_now = i * dt 

        state_holder['x0'] = x.copy() 

        u_k = mpc.make_step(x.reshape(-1, 1))
        x = simulator.make_step(u_k).flatten()

        t_hist.append(t_now)
        x_hist.append(x.copy())
        u_hist.append(u_k.flatten())

    return np.array(t_hist), np.array(x_hist), np.array(u_hist)

def main():
    craft, dist_table, waypoints = setup()

    model = build_mpc_model(craft)

    state_holder = {'x0': craft.x0.copy()}
    mpc = build_mpc(model, waypoints, dist_table, state_holder)
    simulator = build_simulator(model, waypoints, dist_table)

    t_hist, x_hist, u_hist = loop(
        craft, mpc, simulator, waypoints, state_holder,
        dt=0.01, duration=30.0
    )

    plot_attitude(t_hist, x_hist)
    plot_omega(t_hist, x_hist)
    plot_torque(t_hist, u_hist)
    anim = animate(t_hist, x_hist, craft.shape_vector, "MPC Belly flop Response", max_frames=500)

    plt.show(block=True)


if __name__ == "__main__":
    main()
