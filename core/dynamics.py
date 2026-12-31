import numpy as np
import do_mpc
import casadi as ca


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


def build_mpc_model(craft):

    """Build the nonlinear MPC model for the craft.

    This model describes how the craft moves: the quaternion tracks attitude,
    angular velocity tracks rotation rate, and torque (control + disturbance)
    changes the rotation. Waypoint targets and disturbances are passed in
    separately at runtime as time-varying parameters.
    """
    
    model = do_mpc.model.Model("continuous")

    q = model.set_variable(var_type="_x", var_name="q", shape= (4, 1))
    omega = model.set_variable(var_type = "_x", var_name = "omega", shape=(3, 1))
    u = model.set_variable(var_type="_u", var_name="u", shape=(3, 1))
    x_ref = model.set_variable(var_type="_tvp", var_name="x_target", shape = (7, 1))
    u_dist = model.set_variable(var_type = '_tvp', var_name="u_dist", shape = (3, 1))

    J = craft.J.copy()
    J_inv = craft.J_inv.copy()

    qw, qx, qy, qz = q[0], q[1], q[2], q[3]
    wx, wy, wz = omega[0], omega[1], omega[2]

    q_dot = 0.5 * ca.vertcat(
        -qx*wx - qy*wy - qz*wz,
         qw*wx + qy*wz - qz*wy,
         qw*wy - qx*wz + qz*wx,
         qw*wz + qx*wy - qy*wx,
    )

    Jw = ca.mtimes(J, omega)
    omega_dot = ca.mtimes(J_inv, (u + u_dist) - ca.cross(omega, Jw))

    model.set_rhs('q', q_dot)
    model.set_rhs('omega', omega_dot)

    model.setup()

    return model



