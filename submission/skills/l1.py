# SPDX-License-Identifier: Apache-2.0
"""L1 hand geometry and bounded release motion."""

from math import atan2, cos, pi, sin

import numpy as np

EXECUTED = 16
MAX_SWEEP_RAD = pi / 9
MAX_ADDED_STEP_RAD = 0.035
FLEX = (17, 18, 19, 20, 37, 38, 39, 40)  # Left MCP flexion and PIP, excluding the thumb
SHOULDER_LOWER_RAD = -3.14159  # Both left_arm_0 and left_arm_2 in the public URDF
# Public rby1m_wujihand2_beta2.urdf: left_arm_0 axis inclination and
# the left wrist's forward (-Z) direction expressed in link_left_arm_6.
SHOULDER_TILT_RAD = 0.349065586
WRIST_FORWARD = (-0.0004999983, -0.032808995, -0.999461515)


def left_hand_heading(q):
    """Hand direction in the robot base XY plane, positive to the left."""
    x, y, z = WRIST_FORWARD
    # Apply the URDF rotations from the wrist back to the base.
    for axis, angle_rad in (
        ("z", q[6]),
        ("y", q[5]),
        ("z", q[4]),
        ("y", q[3]),
        ("z", q[2]),
        ("x", q[1] - SHOULDER_TILT_RAD),
        ("y", q[0]),
        ("x", SHOULDER_TILT_RAD),
        ("z", q[61]),
        ("x", q[60]),
        ("y", q[57] + q[58] + q[59]),
        ("x", q[56]),
    ):
        c, s = cos(angle_rad), sin(angle_rad)
        if axis == "x":
            y, z = c * y - s * z, s * y + c * z
        elif axis == "y":
            x, z = c * x + s * z, c * z - s * x
        else:
            x, y = c * x - s * y, s * x + c * y
    return atan2(y, x) if x * x + y * y > 0.5 else None


def turn_left_shoulder(plan, amount_rad, t):
    """Apply a smooth shoulder correction within the two public joint limits."""
    turn_rad = min(
        amount_rad,
        float(plan[:, 2].min()) - SHOULDER_LOWER_RAD,
        2 * (float(plan[:, 0].min()) - SHOULDER_LOWER_RAD),
    )
    if turn_rad <= 0:
        return plan, 0.0
    offset = turn_rad * t**2 * (3 - 2 * t)
    result = plan.copy()
    result[:, 0] -= 0.5 * offset
    result[:, 2] -= offset
    return result, turn_rad


def release_sweep(plan, start, heading_rad, gain):
    """Ramp the left shoulder turn through release within angle and rate bounds."""
    rows = min(start + 5, EXECUTED)
    sweep_rad = min(gain * (heading_rad + pi / 4), rows * MAX_ADDED_STEP_RAD / 1.5)
    t = np.minimum(np.arange(1, len(plan) + 1) / rows, 1.0)
    result, _ = turn_left_shoulder(plan, min(sweep_rad, MAX_SWEEP_RAD), t)
    return result
