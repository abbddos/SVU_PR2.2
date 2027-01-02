import numpy as np 
import gymnasium as gym 
from gymnasium import spaces 
from scipy.integrate import solve_ivp 
from . import dynamics 


class RLEnvironment(gym.Env):
    """Gymnasium-compatible environment for craft attitude control."""

    def __init__(self, craft, dist_table, dt=0.01, target = None):
        super().__init__()
        self.craft = craft 
        self.dist_table = np.asarray(dist_table, dtype = float)
        self.dt = dt 
        
        if target is None:
            self.target = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            self.target = np.asarray(target, dtype=float)

        if self.target.shape != (7,):
            raise ValueError(
                f"target must be shape (7,) = [qw, qx, qy, qz, wx, wy, wz], "
                f"got {self.target.shape}"
            )

        self.t = 0.0
        self.x = self.craft.x0.copy()

        self.observation_space = spaces.Box(
            low = -np.inf, high = np.inf, shape=(11,), dtype = np.float32
        )

        self.action_space = spaces.Box(
            low=-10.0, high=10.0, shape=(3,), dtype=np.float32
        )



    def set_target(self, target):
        """Set the target attitude (7D: quaternion + omega)."""
        target = np.asarray(target, dtype = float)
        if target.shape != (7,):
            raise ValueError(
                f"target must be shape (7,) = [qw, qx, qy, qz, wx, wy, wz], "
                f"got {target.shape}"
            )
        self.target = target



    def reset(self, seed=None, options=None):
        """Reset the environment to the craft's initial state."""
        super().reset(seed = seed)

        if options is not None and 'target' in options:
            self.set_target(options['target'])

        self.t = 0.0
        self.x = self.craft.x0.copy()

        obs= self._get_obs()
        info = {}
        return obs, info



    def _get_obs(self):
        """Build the 11D observation: [q(4), omega(3), q_target(4)]."""
        return np.concatenate([self.x[:4], self.x[4:7], self.target[:4]]).astype(np.float32)


    def _disturbance_at(self, t):
        """Disturbance torque [Nm] at time t, linearly interpolated from the table."""
        n = self.dist_table.shape[1]
        if n == 1:
            return self.dist_table[:, 0]

        idx = t/self.dt
        i = int(np.floor(idx))
        frac = idx - i 

        if i < 0:
            return self.dist_table[:, 0]
        if i >= n - 1:
            return self.dist_table[:, -1]
        return (1 - frac) * self.dist_table[:, i] + frac * self.dist_table[:, i + 1]


    def _compute_reward(self, torque):
        """Reward = negative cost.

        cost = x_err^T Q x_err  +  u^T R u
        """
        q_target = self.target[:4].copy()
        if np.dot(self.x[:4], q_target) < 0:
            q_target = -q_target

        x_err = np.concatenate([self.x[:4] - q_target, self.x[4:7] - self.target[4:7]]) 
        u = np.asarray(torque, dtype=float).flatten()

        Q = np.diag([0.0, 10000.0, 10000.0, 10000.0, 1000.0, 1000.0, 1000.0])
        R = np.diag([1.0, 1.0, 1.0])

        cost = (x_err.T @ Q @ x_err) + (u.T @ R @ u)

        return -cost


    def step(self, action):
        torque = np.asarray(action, dtype=float).flatten()

        sol = solve_ivp(
            dynamics.rhs, 
            (self.t, self.t + self.dt),
            self.x,
            args = (
                torque,
                self.craft.J,
                self.craft.J_inv,
                self._disturbance_at,
            ),
            method="RK45",
        )

        self.x = sol.y[:, -1]
        self.x[:4] /= np.linalg.norm(self.x[:4])
        self.t += self.dt 

        reward = self._compute_reward(torque)
        terminated  = False 
        truncated = self.t >= 30.0 
        obs = self._get_obs()
        info = {}
        
        return obs, reward, terminated, truncated, info


    def __repr__(self):
        return (
            f"RLEnvironment("
            f"craft={self.craft!r}, "
            f"dist_table_shape={self.dist_table.shape}, "
            f"dt={self.dt})"
        )

    def __str__(self):
        return (
            f"RLEnvironment\n"
            f"  dt (s):                    {self.dt}\n"
            f"  disturbance table shape:   {self.dist_table.shape}\n"
            f"  craft:\n{self.craft}"
        )


if __name__ == "__main__":

    from core.craft import Craft
    from core.disturbances import sine_bias


    craft = Craft(
    q_axis=np.eye(3),
    q_angle=np.array([0.1, 0.2, 0.3]),
    initial_omega=np.array([0.05, -0.08, 0.03]),
    inertia_matrix=np.diag([10.0, 15.0, 20.0]),
    shape_vector=(0.3, 0.2, 0.5),
    )

    dist_table = sine_bias(
        n_samples=3000, dt=0.01,
        amplitudes=[[0.5], [0.5], [0.5]],
        frequencies=[[50.0], [35.0], [52.0]],
        phases=[[0.0], [0.0], [0.0]],
        bias=[0.2, 0.2, 0.2],
    )

    env = RLEnvironment(craft, dist_table)
    print(repr(env))
    print(env)

