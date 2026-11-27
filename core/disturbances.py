import numpy as np 

def sine_bias(n_samples, dt, amplitudes, frequencies, phases, bias):
    """ Generate a 3-axis disturbance torque table as a sum of sines plus a constant bias.

            Parameters
            ----------
            n_samples : int
                Number of timesteps in the generated table. The returned array has
                shape (3, n_samples), one column per sample.
            dt : float
                Timestep between samples, in seconds. Sample k corresponds to
                time t = k * dt.
            amplitudes : array-like, shape (3, k)
                Sine amplitudes per axis, in Nm. Row i holds the k amplitudes for
                axis i (x, y, z). For example, amplitudes[0] = [0.01, 0.005] means
                the x-axis disturbance is a sum of two sine components with
                amplitudes 0.01 Nm and 0.005 Nm.
            frequencies : array-like, shape (3, k)
                Angular frequencies per axis, in rad/s. Row i holds the k frequencies
                for axis i. frequencies[i, j] pairs with amplitudes[i, j].
            phases : array-like, shape (3, k)
                Phase offsets per axis, in radians. Row i holds the k phases for
                axis i. phases[i, j] pairs with amplitudes[i, j].
            bias : array-like, shape (3,)
                Constant offset per axis, in Nm. Added to every sample of that axis,
                regardless of the sine components.

            Returns
            -------
            out : np.ndarray, shape (3, n_samples)
                Disturbance torque table in Nm. Column k is the torque at
                time t = k * dt, with rows (x, y, z) in the body frame.

            Mathematical form
            -----------------
            For each axis i in {0, 1, 2} and each sample time t = k * dt:

                out[i, k] = bias[i] + sum_j amplitudes[i, j] * sin(frequencies[i, j] * t + phases[i, j])

            That is, each axis carries its own sum of sine waves with its own
            amplitudes, frequencies, and phases, and all axes share the same
            constant bias added on top.

            Why this model
            --------------
            This is the "unified disturbance model" called for in the PR2 project
            brief: a sum of sines plus a bias. Its purpose is to give all three
            controllers (LQR, MPC, RL) the same disturbance input during comparison,
            so that any difference in performance is attributable to the controller
            and not to different disturbances.

            The sum of sines approximates low-frequency oscillatory torques such as
            aerodynamic imbalance, gravity-gradient effects (for a slowly tumbling
            body), or magnetic torques from Earth's field. The bias models a constant
            systematic offset such as a misaligned thruster or center-of-mass offset.

            Parameter shapes
            ----------------
            The function requires amplitudes, frequencies, and phases to have the
            exact same shape (3, k). k is the number of sine components per axis.
            To model a single sine wave on all axes, pass k = 1. To model two
            components on all axes, pass k = 2. To model different numbers of
            components on different axes, pad the shorter rows with zero-amplitude
            components (frequency and phase can be anything for a zero amplitude).

            The bias is always a (3,) array, one constant per axis.

            Examples
            --------
            Disturbance-free table:

                >>> zero = sine_bias(1000, 0.01,
                ...                  amplitudes=[[0.0], [0.0], [0.0]],
                ...                  frequencies=[[0.0], [0.0], [0.0]],
                ...                  phases=[[0.0], [0.0], [0.0]],
                ...                  bias=[0.0, 0.0, 0.0])
                >>> zero.shape
                (3, 1000)

            A single sine wave (0.01 Nm, 0.5 rad/s) plus a 0.001 Nm bias on all axes:

                >>> t = sine_bias(1000, 0.01,
                ...               amplitudes=[[0.01], [0.01], [0.01]],
                ...               frequencies=[[0.5], [0.5], [0.5]],
                ...               phases=[[0.0], [0.0], [0.0]],
                ...               bias=[0.001, 0.001, 0.001])
                >>> t.shape
                (3, 1000)
    """

    amplitudes = np.atleast_2d(amplitudes)
    frequencies = np.atleast_2d(frequencies)
    phases = np.atleast_2d(phases)
    bias = np.asarray(bias, dtype=float).ravel()

    if bias.shape != (3,):
        raise ValueError(f"bias must be (3,), got {bias.shape}")
    if amplitudes.shape[0] != 3 or frequencies.shape[0] != 3 or phases.shape[0] != 3:
        raise ValueError("amplitudes, frequencies, phases must each have 3 rows")
    if not (amplitudes.shape == frequencies.shape == phases.shape):
        raise ValueError("amplitudes, frequencies, phases must have matching shapes")

    t = np.arange(n_samples) * dt 
    out = np.tile(bias[:, None], (1, n_samples))
    for i in range(3):
        for j in range(amplitudes.shape[1]):
            out[i] += amplitudes[i,j] * np.sin(
                frequencies[i,j] * t + phases[i,j]
            )

    return out


def zero(n_samples):
    """A disturbance-free table (3, n_samples)."""
    return np.zeros((3, n_samples))


if __name__ == "__main__":
    t = sine_bias(
        n_samples=1000, dt=0.01,
        amplitudes=[
            [0.01, 0.005, 0.002],
            [0.01, 0.005, 0.002],
            [0.01, 0.005, 0.002],
        ],
        frequencies=[
            [0.1, 0.5, 0.2],
            [0.1, 0.5, 0.2 ],
            [0.1, 0.5, 0.2],
        ],
        phases=[
            [0.0, 0.1, 0.2],
            [0.0, 0.1, 0.2],
            [0.0, 0.1, 0.2],
        ],
        bias=[0.001, 0.001, 0.001],
    )
   
    print(t.shape)         # (3, 1000)
    print(t[:, 0])         # [0.001 0.001 0.001]
    print(t.shape)         # (3, 1000)
    print(t[:, 0])         # [0.001 0.001 0.001] (sin(0) = 0)