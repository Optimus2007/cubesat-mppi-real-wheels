"""Slew sequences of the back to back experiment, shared by modal_seq.py and seq_report.py."""
SEEDS = list(range(1000, 1010))
N_SLEWS = 8


def sequence(seed):
    """Slew axes (uniform on the sphere) and wheel momentum signs of one sequence."""
    import numpy as np
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(N_SLEWS, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    return a, rng.choice([-1.0, 1.0], size=3)
