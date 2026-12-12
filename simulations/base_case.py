import numpy as np
from tqdm import tqdm 
from core.craft import Craft 
from core.environment import Environment
from core.disturbances import sine_bias
from core.plotting import plot_attitude, plot_omega, plot_torque, animate
import matplotlib.pyplot as plt


def setup():
    craft = Craft(
        q_axis=np.eye(3),
        q_angle=np.array([0.1, 0.2, 0.3]),  # Initial tilt
        initial_omega=np.array([0.05, -0.08, 0.03]), # Starting at rest
        inertia_matrix=np.diag([10.0, 15.0, 20.0]),
        shape_vector=(0.3, 0.2, 0.5),
    )


    dist_table = sine_bias(
        n_samples=200,
        dt=0.01,
        amplitudes=[[0.05], [0.05], [0.05]], 
        frequencies=[[1.0], [1.0], [1.0]],
        phases=[[0.0], [0.0], [0.0]],
        bias=[0.01, 0.01, 0.01],
    )


    env = Environment(
        craft=craft,
        target_state=np.zeros(7), # Doesn't matter for base case
        disturbance=dist_table,
        dt=0.01
    )
    
    return env, craft, dist_table


def loop(env, duration: float) -> tuple[list, list]:
    env.reset()
    duration = 120.0 
    steps = int(duration/env.dt) 

    history_t = []
    history_x = []
    history_u = []

    print(f"Simulating {duration} seconds...")

    # Wrapped the loop with tqdm
    for i in tqdm(range(steps)):
        # Apply ZERO torque. The body is uncontrolled.
        torque=np.zeros(3)
        env.step(torque=torque)
        
        # Save the current time and state
        history_t.append(env.t)
        history_x.append(env.x)
        history_u.append(torque)

    return history_t, history_x, history_u


def main():
    print("Setup complete.")
    env, craft, dist_table = setup()
    duration = 120.0
    history_t, history_x, history_u = loop(env, duration)
    
    print("Simulation complete.")
    plot_attitude(history_t, history_x)
    plot_omega(history_t, history_x)
    plot_torque(history_t, history_u)
    anim = animate(history_t, history_x, craft.shape_vector, "Free Tumbling", max_frames=500)
    plt.show(block=True)



if __name__ == "__main__":
    main()
