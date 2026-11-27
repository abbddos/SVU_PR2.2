import numpy as np
from pyquaternion import Quaternion

class Craft:
    def __init__(self, q_axis, q_angle, initial_omega, inertia_matrix, shape_vector):

        q_axis = np.asarray(q_axis, dtype=float)
        q_angle = np.asarray(q_angle, dtype=float)
        initial_omega = np.asarray(initial_omega, dtype=float)
        inertia_matrix = np.asarray(inertia_matrix, dtype=float)

        if q_axis.shape != (3, 3):
            raise ValueError(f"q_axis must be (3, 3), got {q_axis.shape}")
        if q_angle.shape != (3,):
            raise ValueError(f"q_angle must be (3, 1), got {q_angle.shape}")
        if initial_omega.shape != (3,):
            raise ValueError(f"initial_omega must be (3, 1), got {initial_omega.shape}")
        if inertia_matrix.shape != (3, 3):
            raise ValueError(f"inertia_matrix must be (3, 3), got {inertia_matrix.shape}")
        if shape_vector is not None and len(shape_vector) != 3:
            raise ValueError(f"shape_vector must be length-3 or None, got {shape_vector}")

        
        self.q_axis = q_axis
        self.q_angle = q_angle
        self.initial_omega = initial_omega
        self.inertia_matrix = inertia_matrix
        self.shape_vector = shape_vector

        # One quaternion per axis-angle pair: (3,) angles -> 3 quaternions.
        self.initial_attitude = [
            Quaternion(axis=q_axis[i], angle=float(q_angle[i]))
            for i in range(3)
        ]

        # Compose the 3 rotations into a single attitude (Z * Y * X order).
        composite = Quaternion()
        for q in self.initial_attitude:
            composite = composite * q
        self.initial_state = np.concatenate(
            [composite.elements, initial_omega.flatten()]
        )

    @property
    def x0(self):
        return self.initial_state.copy()


    @property
    def J(self):
        return self.inertia_matrix

    @property
    def J_inv(self):
        return np.linalg.inv(self.inertia_matrix)

    
    def __repr__(self):
        q = self.initial_state[0:4]
        omega = self.initial_state[4:7]
        return (
            f"Craft(q={np.array2string(q, precision=4)}, "
            f"omega={np.array2string(omega, precision=4)}, "
            f"J=diag({np.diag(self.inertia_matrix).round(4).tolist()}), "
            f"shape={self.shape_vector})"
        )
    

    def __str__(self):
        return (
            f"Craft :\n"
            f"  attitude (quaternion wxyz): {np.array2string(self.initial_state[0:4], precision=6)}\n"
            f"  angular velocity (rad/s):   {np.array2string(self.initial_state[4:7], precision=6)}\n"
            f"  inertia matrix (kg·m²):\n{np.array2string(self.inertia_matrix, precision=6, prefix='    ')}\n"
            f"  shape (l, w, h) m:          {self.shape_vector}"
        )


    def __eq__(self, other):
        if not isinstance(other, Craft):
            return NotImplemented
        return (
            np.array_equal(self.inertia_matrix, other.inertia_matrix)
            and np.array_equal(self.initial_state, other.initial_state)
            and self.shape_vector == other.shape_vector
        )



#Quick Test
if __name__ == "__main__":
    craft = Craft(
        q_axis=np.eye(3),
        q_angle=np.array([0.1, 0.2, 0.3]),
        initial_omega=np.array([0.0, 0.1, -0.2]),
        inertia_matrix=np.diag([1.0, 2.0, 3.0]),
        shape_vector=(0.3, 0.2, 0.5),
    )

    print(craft.x0)