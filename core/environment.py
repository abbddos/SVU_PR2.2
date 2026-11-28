import numpy as np
from scipy.integrate import solve_ivp
from . import dynamics

class Environment:
    def __init__(self, craft, target_state, disturbance = None, dt=0.01 ):
        self.craft = craft 
        self.disturbance = disturbance 
        self.target_state = np.asarray(target_state, dtype=float)
        self.dt = dt
        self.t = 0.0
        self.x = craft.x0

        if self.target_state.shape != (7,):
            raise ValueError(
                f"target state must be shape (7,) = [qw, qx, qy, qz, wx, wy, wz], "
                f"got {self.target_state.shape}"
            )

        q_vec_sq = float(np.sum(self.target_state[:3] ** 2))
        if q_vec_sq > 1.0 + 1e-9:
            raise ValueError(
                f"target quaternion vector part has norm² = {q_vec_sq:.6f} > 1; "
                f"no valid qw exists."
            )

        if disturbance is None:
            self.disturbance = np.zeros((3, 1))
        else:
            dist = np.asarray(disturbance, dtype=float)
            if dist.ndim != 2 or dist.shape[0] != 3:
                raise ValueError(
                    f"disturbance must be shape (3, N), got {dist.shape}"
                )
            self.disturbance = dist


    def disturbance_at(self, t):
        """Disturbance torque [Nm] at time t, interpolated from the table.

        The table is indexed by column: column k corresponds to time k * dt.
        Linear interpolation between columns; zero outside the table.
        """
        n = self.disturbance.shape[1]
        if n == 1:
            return self.disturbance[:, 0]
        idx = t / self.dt
        i = int(np.floor(idx))
        frac = idx - i
        if i < 0:
            return self.disturbance[:, 0]
        if i >= n - 1:
            return self.disturbance[:, -1]
        return (1 - frac) * self.disturbance[:, i] + frac * self.disturbance[:, i + 1]


    def reset(self):
        self.t = 0.0
        self.x = self.craft.x0
        return self.x.copy()   


    def step(self, torque, dt=None):
        if dt is None:
            dt = self.dt 

        sol = solve_ivp(
            dynamics.rhs,
            (self.t, self.t + dt),
            self.x,
            args=(
                torque,
                self.craft.J,
                self.craft.J_inv,
                self.disturbance_at,
            ),
            method="RK45",
        )

        self.x = sol.y[:, -1]
        self.x[:4] /= np.linalg.norm(self.x[:4])
        self.t += dt
        return self.x.copy()


    @property
    def n_disturbance_samples(self):
        return self.disturbance.shape[1]
    

    @property
    def disturbance_duration(self):
        """Total time span covered by the disturbance table, in seconds."""
        return (self.n_disturbance_samples - 1) * self.dt


    def __repr__(self):
        return (
            f"Environment("
            f"craft= \n{self.craft!r}, "
            f"target_state={np.array2string(self.target_state, precision=4)}, "
            f"disturbance_shape={self.disturbance.shape}, "
            f"dt={self.dt})"
        )
    

    def __str__(self):
        return (
            f"Environment\n"
            f"  dt (s):                    {self.dt}\n"
            f"  target state (qv, omega):  {np.array2string(self.target_state, precision=6)}\n"
            f"  disturbance shape:         {self.disturbance.shape}  "
            f"({self.n_disturbance_samples} samples, {self.disturbance_duration:.3f} s)\n"
            f"  craft:\n{self.craft}"
        )


if __name__ == "__main__":

    from craft import Craft 

    craft = Craft(
            q_axis=np.eye(3),
            q_angle=np.array([0.1, 0.2, 0.3]),
            initial_omega=np.array([0.0, 0.1, -0.2]),
            inertia_matrix=np.diag([1.0, 2.0, 3.0]),
            shape_vector=(0.3, 0.2, 0.5),
        )
    
    env = Environment(
    craft=craft,
    target_state=np.zeros(7),
    disturbance=np.array([[0.1, 0.2], [0.0, 0.0], [0.0, 0.0]]),
    )
    
    print(env)

    
