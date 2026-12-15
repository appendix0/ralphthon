# SPDX-License-Identifier: Apache-2.0
"""All phase estimates use measured joints and wrist RGB, never grader state."""
from enum import Enum
import numpy as np
from skills.r2 import _ARM, _ELBOW, _MIDDLE, _RING
from skills.common import EXECUTED, valid


class Phase(str, Enum):
    APPROACH = "approach"
    GRASP = "grasp"
    EXTRACT = "extract"
    CARRY = "carry"
    PLACE = "place"
    RELEASE = "release"
    OPENING = "opening"
    VERIFY = "verify"
    RETREAT = "retreat"


def blue_fraction(images):
    """Blue can near fingers in the right wrist view. Missing view is unknown."""
    rgb = images.get("camera_wrist_right")
    if not isinstance(rgb, np.ndarray) or rgb.shape != (360, 640, 3) or rgb.dtype != np.uint8:
        return None
    r, g, b = rgb[60:145, 185:365].astype(np.int16).transpose(2, 0, 1)
    return float(((b > 50) & (b - r > 25) & (b - g > 18)).mean())


def release_signal(images):
    """Check the fresh wrist view, including on the observation after a correction."""
    amount = blue_fraction(images)
    if amount is not None and amount > 0.025:
        return Phase.VERIFY, "can_near_fingers", amount
    if amount is not None and amount > 0.01:
        return Phase.VERIFY, "uncertain_release", amount
    return Phase.VERIFY, None, amount


def observe(state, previous, images):
    """Re-estimate on every observation. Allow one extra observation for the hand to finish opening."""
    shoulder, elbow = state[_ARM[1]], state[_ELBOW]
    curl = (state[_RING] + state[_MIDDLE]) * 0.5
    basket_side = shoulder < -0.34
    # A release detected near a chunk boundary can precede the measured
    # finger opening. Keep the check alive for exactly one more observation.
    if basket_side and elbow > -1.65 and previous == Phase.RELEASE and 0.18 <= curl < 0.8:
        return Phase.OPENING, None, None
    if basket_side and elbow > -1.75 and previous in (Phase.RELEASE, Phase.OPENING, Phase.VERIFY) and curl < 0.18:
        return release_signal(images)
    if basket_side and previous in (Phase.RELEASE, Phase.VERIFY, Phase.RETREAT) and curl < 0.2:
        return Phase.RETREAT, None, None
    if basket_side and curl > 0.35:
        return (Phase.PLACE if elbow > -1.55 else Phase.CARRY), None, None
    if elbow < -1.9 and curl > 0.08:
        return Phase.EXTRACT, None, None
    if curl > 0.12:
        return Phase.GRASP, None, None
    return Phase.APPROACH, None, None


def action_guard(raw, candidate, state, recovery=False):
    """Reject malformed edits or edits outside the executed right arm trajectory."""
    if not valid(candidate):
        return raw, "invalid_edit"
    if candidate is raw:
        return raw, None
    diff = candidate - raw
    allowed = diff[:EXECUTED, _ARM]
    if np.count_nonzero(diff) != np.count_nonzero(allowed):
        return raw, "unrelated_joint"
    if recovery:
        if np.max(np.abs(candidate[:EXECUTED, _ARM] - state[_ARM])) > 0.035001:
            return raw, "recovery_limit"
    elif np.max(np.abs(allowed)) > 0.120001:
        return raw, "edit_limit"
    return candidate, None
