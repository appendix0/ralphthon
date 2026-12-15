# SPDX-License-Identifier: Apache-2.0
"""Pure functions shared by the dispatcher and the action guard."""
import re
import numpy as np
from base_client import JOINT_NAMES

EXECUTED = 16
HORIZON = 32
DOF = len(JOINT_NAMES)
_SHELF = re.compile(r"\b(?:refrigerator|fridge)\b", re.I)


def is_r2(prompt):
    return bool(_SHELF.search(prompt))


def hold(state):
    return np.repeat(np.asarray(state, dtype=np.float64)[None, :], HORIZON, axis=0)


def valid(actions):
    return (isinstance(actions, np.ndarray) and actions.shape == (HORIZON, DOF)
            and actions.dtype.kind == "f" and np.isfinite(actions).all())
