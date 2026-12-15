# SPDX-License-Identifier: Apache-2.0
"""R2 joint-target transformations. All angles are absolute radians."""

import numpy as np
from base_client import JOINT_NAMES
from skills.common import is_r2

_ELBOW, _ROLL, _WRIST, _THUMB, _PINKY = (
    JOINT_NAMES.index(name)
    for name in ("right_arm_3", "right_arm_4", "right_arm_6",
                 "right_thumb_cmc_flex", "right_pinky_pip")
)


def _ramp(value, low, high):
    t = np.clip((value - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def adjust_approach(actions, prompt):
    """Bias a shallow wrist rotation toward the more rotated approach.

    The gate uses joint targets only. Fade out as the grip closes or the
    elbow retracts. Opposite offsets are a heuristic, not Cartesian IK.
    """
    if not is_r2(prompt):
        return actions

    reach = _ramp(actions[:16, _ELBOW], -1.78, -1.57)
    preshape = _ramp(actions[:16, _THUMB], 1.02, 1.14)
    open_hand = 1.0 - _ramp(actions[:16, _PINKY], 0.08, 0.60)
    wrist = actions[:16, _WRIST]
    low_rotation = _ramp(wrist, 0.08, 0.21) * (1.0 - _ramp(wrist, 0.26, 0.36))
    roll = _ramp(actions[:16, _ROLL], -0.62, -0.52)
    delta = 0.04 * reach * preshape * open_hand * low_rotation * roll
    delta = np.maximum(delta - 0.002, 0.0)  # Ignore weak matches.
    if not delta.any():
        return actions
    out = actions.copy()
    out[:16, _ROLL] -= delta
    out[:16, _WRIST] += delta
    return out

_ARM = [JOINT_NAMES.index(f"right_arm_{i}") for i in range(7)]
_RING = JOINT_NAMES.index("right_ring_finger_pip")
_MIDDLE = JOINT_NAMES.index("right_middle_finger_pip")


def release_start(actions):
    """Return the first opening target near the basket, if present."""
    a = actions[:16]
    curl = (a[:, _RING] + a[:, _MIDDLE]) * 0.5
    # Extended right arm on the basket side, moving from grasp to open.
    near_basket = (a[:, _ELBOW] > -1.48) & (a[:, _ARM[1]] < -0.34)
    opening = (curl < 0.65) & (np.maximum.accumulate(curl) - curl > 0.16)
    starts = np.flatnonzero(near_basket & opening)
    return int(starts[0]) if starts.size else None


def release_then_retreat(actions, prompt):
    """Keep opening fingers, slowing only the withdrawing right arm."""
    if not is_r2(prompt):
        return actions
    start = release_start(actions)
    if start is None:
        return actions
    a = actions[:16]
    result = actions.copy()
    pose = a[start, _ARM].copy()
    for i in range(start + 1, len(a)):
        # Retain the arm path, advancing more slowly during release.
        step = a[i, _ARM] - a[i - 1, _ARM]
        pose += step * (0.35 if step[3] < 0 else 1.0)
        result[i, _ARM] = a[i, _ARM] + np.clip(pose - a[i, _ARM], -0.12, 0.12)
    return result



def pause_with_open_hand(state, actions):
    """One observation interval at most. Keep opening without pulling the can away."""
    out = actions.copy()
    # Limit withdrawal relative to the measured pose. Never reverse a finger
    # command or force the thumb outside the range proposed by OpenWAM.
    arm = actions[:16, _ARM]
    out[:16, _ARM] = state[_ARM] + np.clip(arm - state[_ARM], -0.035, 0.035)
    return out
