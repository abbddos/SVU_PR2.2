import numpy as np

def quaternion_multiply(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])



def rhs(t, x, torque, J, J_inv, disturbance_at):
    q = x[:4]
    omega = x[4:7]

    tau = torque + disturbance_at(t) 
    J_omega = J @ omega 

    omega_dot = J_inv @ (tau - np.cross(omega, J_omega))

    omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
    q_dot = 0.5 * quaternion_multiply(q, omega_quat)

    return np.concatenate([q_dot, omega_dot])


def state_derivative(x, u, A, B):
    """Open-loop linear state derivative, No target tracking."""
    x_dot = A @ x + B @ u
    return x_dot 


def state_derivative_fb(x, K, target, u_dist, A, B):
    """Closed-loop linear state derivative with target tracking."""
    error = x - target
    x_dot = (A - B @ K) @ error + B @ u_dist
    return x_dot



