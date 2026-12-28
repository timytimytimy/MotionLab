"""Intervention utilities shared by archived studies."""

import numpy as np


def muscle_groups(m):
    # Diagnostic only. No muscle labels or prescribed excitations enter training.
    def ids(*names):
        return np.array(
            [m.actuator(f"{name}_{side}").id for side in "rl" for name in names]
        )

    return {
        "Q": ids("recfem", "vasint", "vaslat", "vasmed"),
        "H": ids("bflh", "bfsh", "semimem", "semiten"),
        "G": ids("glmax1", "glmax2", "glmax3"),
    }
