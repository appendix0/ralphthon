# SPDX-License-Identifier: Apache-2.0
"""L1 RBY1 hand geometry and bounded joint corrections."""

from math import atan2, cos, sin

import numpy as np

EXECUTED = 16
FLEX = (17, 18, 19, 20, 37, 38, 39, 40)  # Left MCP flexion and PIP, excluding the thumb
SHOULDER_LOWER_RAD = -3.14159  # Both left_arm_0 and left_arm_2 in the public URDF
# Public rby1m_wujihand2_beta2.urdf: left_arm_0 axis inclination and
# the left wrist's forward (-Z) direction expressed in link_left_arm_6.
SHOULDER_TILT_RAD = 0.349065586
WRIST_FORWARD = (-0.0004999983, -0.032808995, -0.999461515)


def _direction(q):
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
    heading = atan2(y, x) if x * x + y * y > 0.5 else None
    return heading, z


def left_hand_heading(q):
    return _direction(q)[0]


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


def advance_empty_arm(plan, q, first_heading, rows, step_limit):
    """Move along the predicted left arm path, never past the planned horizon."""
    last = EXECUTED - 1
    start, up = _direction(q)
    end, end_up = _direction(plan[last])
    if start is None or end is None or first_heading is None:
        return plan
    # Keep at least another such turn in reserve before reaching the first grasp heading.
    if not (0 < start < end and end - start < first_heading - end and 0 < end_up < up):
        return plan
    probe = plan[last].copy()
    probe[:7] = plan[last + rows, :7]
    ahead, ahead_up = _direction(probe)
    if ahead is None or not (end < ahead < first_heading and 0 < ahead_up < end_up):
        return plan

    # Preserve both endpoints and their adjacent rows. Advance most at the last
    # executed row and ease back over the unused part of the prediction.
    r = np.arange(len(plan))
    u = np.clip(
        np.minimum((r - 1) / (last - 1), (len(plan) - 2 - r) / (len(plan) - 2 - last)),
        0,
        1,
    )
    sample = r + rows * u**2 * (3 - 2 * u)
    lo = sample.astype(int)
    weight = (sample - lo)[:, None]
    arm = plan[:, :7]
    advanced = (1 - weight) * arm[lo] + weight * arm[np.minimum(lo + 1, len(plan) - 1)]
    if (
        np.max(np.abs(advanced - arm)) > 3 * step_limit
        or np.max(np.abs(np.diff(advanced, axis=0))) > step_limit
    ):
        return plan
    result = plan.copy()
    result[:, :7] = advanced
    return result
