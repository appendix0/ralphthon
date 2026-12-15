# SPDX-License-Identifier: Apache-2.0
"""L1 only. Adjust the carry at release, leaving the finger targets intact."""

import json
import sys
from math import pi
from pathlib import Path

import numpy as np

import skills_l1 as skills

__all__ = ["L1Policy", "step"]

_CONFIG = Path(__file__).with_name("l1.json")
CLOSED_RAD = 0.45
OPENING_RAD = 0.40
MAX_SWEEP_RAD = pi / 9
MAX_ADDED_STEP_RAD = 0.035


def _sweep_gain():
    """Read the committed gain. Keep the shared wrapper usable on config errors."""
    try:
        raw = json.loads(_CONFIG.read_text(encoding="utf-8"))
        value = raw["per_task"]["l1"]["sweep_gain"]
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError("invalid sweep gain")
    except (OSError, ValueError, KeyError, TypeError):
        print(
            "L1: missing or invalid l1.json, using base actions",
            file=sys.stderr,
            flush=True,
        )
        return 0.0
    return float(value)


def step(images, state, prompt, base_actions, memory):
    """Apply the L1 release sweep only. No cross-call return correction."""
    actions = base_actions
    q = np.asarray(state)
    if q.shape != (62,) or q.dtype.kind not in "fiu" or not np.isfinite(q).all():
        return actions
    plan = np.asarray(actions)
    if plan.shape != (32, 62) or plan.dtype.kind != "f" or not np.isfinite(plan).all():
        return actions
    measured = q[list(skills.FLEX)].mean()
    flex_rad = plan[:, skills.FLEX].mean(axis=1)
    if measured < CLOSED_RAD:
        return actions

    opening = np.flatnonzero(flex_rad[: skills.EXECUTED] < OPENING_RAD)
    if not opening.size:
        return actions
    start = int(opening[0])
    # Look two target rows into the opening to account for finger tracking lag.
    if flex_rad[start + 2] >= OPENING_RAD:
        return actions
    heading_rad = skills.left_hand_heading(plan[start + 2])
    if heading_rad is None or not -pi / 4 < heading_rad < 0:
        return actions
    gain = _sweep_gain()
    if not gain:
        return actions
    rows = min(start + 5, skills.EXECUTED)
    sweep_rad = min(gain * (heading_rad + pi / 4), rows * MAX_ADDED_STEP_RAD / 1.5)
    t = np.minimum(np.arange(1, len(plan) + 1) / rows, 1.0)
    result, _ = skills.turn_left_shoulder(plan, min(sweep_rad, MAX_SWEEP_RAD), t)
    return result


class L1Policy:
    """Postprocess a single OpenWAM plan after the wrapper selected L1."""

    def __init__(self, base, options=None):
        self.base = base
        self.memory = {}

    def reset(self):
        self.memory.clear()

    def predict(self, images, state, prompt):
        try:
            base = self.base.predict(images, state, prompt)
        except Exception:
            self.reset()
            raise
        try:
            result = step(images, state, prompt, base.copy(), self.memory)
            if (
                not isinstance(result, np.ndarray)
                or result.shape != (32, 62)
                or result.dtype != base.dtype
                or not np.isfinite(result).all()
            ):
                raise ValueError("invalid L1 targets")
            return base if np.array_equal(result, base) else result
        except Exception as error:
            self.reset()
            print(f"L1 failed ({type(error).__name__}), using OpenWAM", file=sys.stderr)
            return base
