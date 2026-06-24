import numpy as np


def generate_chirp(n_samples: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate a clean 2D chirp point cloud.

    Returns
    -------
    signal : (n_samples, 2) — point cloud [x(t), y(t)]
    theta  : (n_samples,)   — instantaneous phase (radians, monotone increasing)
    """
    t = np.linspace(0, 2, n_samples)
    f_start, f_end = 1.0, 10.0
    alpha = (f_end - f_start) / t[-1]
    theta = 2 * np.pi * (f_start * t + 0.5 * alpha * t**2)

    x = 10.0 * np.cos(theta)
    y =  4.0 * np.sin(theta)

    squeeze = 1.0 - 0.9 * np.exp(-0.5 * (x / np.max(np.abs(x)))**2)
    y = y * squeeze

    return np.column_stack([x, y]), theta


def add_awgn(signal: np.ndarray, snr_db: float,
             rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Add additive white Gaussian noise at a given SNR (dB) to a 2D signal.

    Parameters
    ----------
    signal : (n, d) array
    snr_db : float — signal-to-noise ratio in decibels
    rng    : numpy Generator (default: new default_rng())

    Returns
    -------
    noisy signal : (n, d) array
    """
    if rng is None:
        rng = np.random.default_rng()
    signal_power = np.mean(signal ** 2)
    noise_power  = signal_power / (10 ** (snr_db / 10))
    return signal + np.sqrt(noise_power) * rng.standard_normal(signal.shape)


def generate_hamiltonian_point_cloud(
    T: float = 37.22,
    h: float = 0.08,
    epsilon: float = 0.39,
    omega: float = 3,
    r: int = 5,
    noise_std: float = 0.05,
    seed: int = 0,
) -> np.ndarray:
    """
    Generate a 2D point cloud from a Hamiltonian dynamical system
    using the Störmer–Verlet (leapfrog) integrator.

    The Hamiltonian is:
        H(q, p) = p²/2 + V(q)
        V(q)    = q^r / r  -  q²/2  -  ε·cos(ω·q)

    Parameters
    ----------
    T         : Total integration time.
    h         : Time step (leapfrog).
    epsilon   : Perturbation amplitude of the cosine term.
    omega     : Frequency of the cosine perturbation.
    r         : Exponent of the leading potential term.
    noise_std : Standard deviation of Gaussian noise added to (q, p).
    seed      : Random seed for reproducibility.

    Returns
    -------
    cloud : np.ndarray, shape (N+1, 2)
        Phase-space trajectory as a 2D point cloud (p, q).
    """
    rng = np.random.default_rng(seed)
    N = round(T / h)

    gradV = lambda q: q**r - q - epsilon * omega * np.sin(omega * q)

    q = np.zeros(N + 1)
    p = np.zeros(N + 1)
    q[0], p[0] = 0.5, 1.0

    for i in range(N):
        p_half  = p[i] - 0.5 * h * gradV(q[i])
        q[i+1]  = q[i] + h * p_half
        p[i+1]  = p_half - 0.5 * h * gradV(q[i+1])

    p += noise_std * rng.standard_normal(N + 1)
    q += noise_std * rng.standard_normal(N + 1)

    return np.column_stack((p, q))
