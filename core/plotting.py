import numpy as np
import matplotlib as mpl

mpl.use('TkAgg')

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pyquaternion import Quaternion
from matplotlib.animation import FuncAnimation

def plot_attitude(history_t, history_x):
    t = np.array(history_t)
    x = np.array(history_x)

    qw, qx, qy, qz = x[:, 0], x[:, 1], x[:, 2], x[:, 3]

    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Attitude (Quaternion Elements) vs Time")

    axes[0].plot(t, qw, '-k', label="qw")
    axes[0].set_ylabel("qw")
    axes[0].grid(True)

    
    axes[1].plot(t, qx, '-r', label="qx")
    axes[1].set_ylabel("qx")
    axes[1].grid(True)
    
    axes[2].plot(t, qy, '-g', label="qy")
    axes[2].set_ylabel("qy")
    axes[2].grid(True)
    
    axes[3].plot(t, qz, '-b', label="qz")
    axes[3].set_ylabel("qz")
    axes[3].set_xlabel("Time (s)")
    axes[3].grid(True)

    plt.tight_layout()
    plt.show(block=False)


def plot_omega(history_t, history_x):
    t = np.array(history_t)
    x = np.array(history_x)

    wx, wy, wz = x[:, 4], x[:, 5], x[:, 6]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("angular velocity vs Time")
    
    axes[0].plot(t, wx, '-r', label=r"$\omega_x$")
    axes[0].set_ylabel(r"$\omega_x (rad/sec)$")
    axes[0].grid(True)
        
    axes[1].plot(t, wy, '-g', label=r"$\omega_y$")
    axes[1].set_ylabel(r"$\omega_y (rad/sec)$")
    axes[1].grid(True)
        
    axes[2].plot(t, wz, '-b', label=r"$\omega_z$")
    axes[2].set_ylabel(r"$\omega_z (rad/sec)$")
    axes[2].grid(True)
        
    plt.tight_layout()
    plt.show(block=False)


def plot_torque(history_t, history_u):
    """Figure 3: Control torques vs time."""
    t = np.array(history_t)
    u = np.array(history_u)

    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    fig.suptitle("Control Torque vs Time")
    
    axes[0].plot(t, ux, '-r')
    axes[0].set_ylabel(r"$\tau_x (Nm)$")
    axes[0].grid(True)
        
    axes[1].plot(t, uy, '-g')
    axes[1].set_ylabel(r"$\tau_y (Nm)$")
    axes[1].grid(True)
        
    axes[2].plot(t, uz, '-b')
    axes[2].set_ylabel(r"$\tau_z (Nm)$")
    axes[2].set_xlabel("Time (s)") 
    axes[2].grid(True)
        
    plt.tight_layout()
    plt.show(block=False)



def animate(history_t, history_x, shape_vector, title, max_frames=500):
    """Animates the tumbling box. For now, it just draws the first frame.
    import matplotlib.pyplot as plt
    import numpy as np
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from pyquaternion import Quaternion
    """

    l, w, h = shape_vector[0], shape_vector[1], shape_vector[2]

    # Base geometry
    corners = np.array([
        [-l/2, -w/2, -h/2], [ l/2, -w/2, -h/2], [ l/2,  w/2, -h/2], [-l/2,  w/2, -h/2],
        [-l/2, -w/2,  h/2], [ l/2, -w/2,  h/2], [ l/2,  w/2,  h/2], [-l/2,  w/2,  h/2]
    ])
    faces = [
        [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
        [2, 3, 7, 6], [1, 2, 6, 5], [0, 3, 7, 4]
    ]

    # Setup plot
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_title(title)

    
    box_poly = Poly3DCollection([], facecolors='white', edgecolors='k', alpha=0.2)
    ax.add_collection3d(box_poly)

    q_x = ax.quiver(0, 0, 0, 1, 0, 0, color='red', linewidth=2, arrow_length_ratio=0.1)
    q_y = ax.quiver(0, 0, 0, 0, 1, 0, color='green', linewidth=2, arrow_length_ratio=0.1)
    q_z = ax.quiver(0, 0, 0, 0, 0, 1, color='blue', linewidth=2, arrow_length_ratio=0.1)

    traj_line, = ax.plot([], [], [], color='magenta', lw=1.5, alpha=0.8)
    
    # The update function (called every frame)
    def update(frame):
        # Play every 10th frame of the simulation to slow it down visually
        real_frame = frame * 10 
        if real_frame >= len(history_x):
            real_frame = len(history_x) - 1

        # Get the quaternion for this specific frame
        q = Quaternion(history_x[real_frame][:4])

        # Rotate corners and axes
        rotated_corners = np.array([q.rotate(pt) for pt in corners])
        x_axis = q.rotate([1, 0, 0])
        y_axis = q.rotate([0, 1, 0])
        z_axis = q.rotate([0, 0, 1])

        # 1. Update the box vertices
        poly3d = [[rotated_corners[i] for i in face] for face in faces]
        box_poly.set_verts(poly3d)

        # 2. Update the arrows
        q_x.set_segments([[[0, 0, 0], x_axis]])
        q_y.set_segments([[[0, 0, 0], y_axis]])
        q_z.set_segments([[[0, 0, 0], z_axis]])

        # Update trajectory (using corner 0 as the tracer)
        # We use a step of 10 to match the visual frames
        past_indices = range(0, real_frame + 1, 10)
        path = np.array([Quaternion(history_x[i][:4]).rotate(corners[0]) for i in past_indices])
        
        traj_line.set_data(path[:, 0], path[:, 1])
        traj_line.set_3d_properties(path[:, 2])

        # Return the updated artists
        return box_poly, q_x, q_y, q_z, traj_line

    # Create the animation (we limit to max_frames so it doesn't take forever to load)
    frames = min(max_frames, len(history_x))
    anim = FuncAnimation(fig, update, frames=500, interval=10)
    
    plt.show(block=False)
    return anim