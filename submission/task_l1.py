# SPDX-License-Identifier: Apache-2.0
"""L1 release and optional empty-arm return. Keep all hand targets intact."""

import json
import sys
from math import pi
from pathlib import Path
from typing import NamedTuple

import numpy as np
import skills_l1 as skills

__all__ = ["step"]

_CONFIG = Path(__file__).with_name("l1.json")
_TURN = "l1_release_turn"
_RETURN = "l1_empty_return"
_TRACK = [*range(7), *range(56, 62)]
OPEN_RAD = 0.10
POSE_TOLERANCE_RAD = 0.15
CLOSED_RAD = 0.45
OPENING_RAD = 0.40
MAX_SWEEP_RAD = pi / 9
MAX_ADDED_STEP_RAD = 0.035
RETURN_ALLOWANCE_RAD = 2 * MAX_ADDED_STEP_RAD
TRACKING_TOLERANCE_RAD = 3 * MAX_ADDED_STEP_RAD


class _Gains(NamedTuple):
    sweep: float = 0.0
    ease: int = 0
    rows: int = 0


def _settings():
    """Read only enabled L1 settings. A missing opt-in switch means off."""
    try:
        cfg = json.loads(_CONFIG.read_text(encoding="utf-8"))["per_task"]["l1"]
        gains = _Gains(
            cfg["sweep_gain"],
            cfg.get("ease_return_gain", 0),
            cfg.get("empty_return_rows", 0),
        )
        if type(gains.sweep) not in (int, float) or not 0 <= gains.sweep <= 2:
            raise ValueError("invalid sweep_gain")
        if type(gains.ease) is not int or gains.ease not in (0, 1):
            raise ValueError("invalid ease_return_gain")
        if type(gains.rows) is not int or gains.rows not in (0, 4):
            raise ValueError("invalid empty_return_rows")
        return gains
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        print("L1: invalid l1.json, using base actions", file=sys.stderr)
        return _Gains()


def _shoulder_turn(plan, amount_rad, t):
    result, turn_rad = skills.turn_left_shoulder(
        plan, min(amount_rad, MAX_SWEEP_RAD), t
    )
    if not turn_rad:
        return plan
    # Match each intervention to an executed target in the public recording.
    phase = "sweep" if t[0] < t[-1] else "return"
    print(
        f"L1_EVENT {phase} {turn_rad:.6f} {result[0, 0]:.6f} {result[0, 2]:.6f}",
        file=sys.stderr,
        flush=True,
    )
    return result


def _pending_turn(actions, result):
    """Remember only a real sweep at the last executed row, never a faded return."""
    if result is actions:
        return None
    last = skills.EXECUTED - 1
    amount_rad = float(actions[last, 2] - result[last, 2])
    if amount_rad <= RETURN_ALLOWANCE_RAD:
        return None
    return result[last, :7].copy(), amount_rad


def _ease_return(plan, q, measured, first, previous, gain):
    """Ease a large reverse step while the fingers are still opening."""
    expected, amount_rad = previous
    if np.max(np.abs(q[:7] - expected)) > min(TRACKING_TOLERANCE_RAD, amount_rad / 2):
        return plan
    if not (0 < measured and first < min(measured, OPENING_RAD)):
        return plan
    # Only remove the excess in the reverse of the original 1:2 shoulder turn.
    excess = min(
        2 * float(plan[0, 0] - q[0]),
        float(plan[0, 2] - q[2]) - RETURN_ALLOWANCE_RAD,
    )
    if excess <= 0:
        return plan
    heading_rad = skills.left_hand_heading(q)
    if heading_rad is None or not -pi / 2 < heading_rad < 0:
        return plan
    # Return fully to the new plan by the last executed target.
    t = np.maximum(1 - np.arange(len(plan)) / (skills.EXECUTED - 1), 0.0)
    return _shoulder_turn(plan, min(excess, amount_rad, gain * MAX_SWEEP_RAD), t)


def _release(plan, q, measured, flex_rad, previous, gain):
    if not gain:
        return plan
    if measured < CLOSED_RAD:
        if previous is None:
            return plan
        return _ease_return(plan, q, measured, flex_rad[0], previous, gain)

    opening = np.flatnonzero(flex_rad[: skills.EXECUTED] < OPENING_RAD)
    if not opening.size:
        return plan
    start = int(opening[0])
    # Look two target rows into the opening to account for finger tracking lag.
    if flex_rad[start + 2] >= OPENING_RAD:
        return plan
    heading_rad = skills.left_hand_heading(plan[start + 2])
    if heading_rad is None or not -pi / 4 < heading_rad < 0:
        return plan
    rows = min(start + 5, skills.EXECUTED)
    sweep_rad = min(gain * (heading_rad + pi / 4), rows * MAX_ADDED_STEP_RAD / 1.5)
    t = np.minimum(np.arange(1, len(plan) + 1) / rows, 1.0)
    return _shoulder_turn(plan, sweep_rad, t)


def _all_open(fingers):
    """Do not let another finger or hyperextension cancel a closing finger."""
    pairs = np.maximum(fingers, 0).reshape(-1, 2, 4)
    return pairs.mean(axis=1).max() < OPEN_RAD


def _empty_return(plan, q, measured, flex, memory, rows, releasing):
    """A planned first close must be observed before the one allowed empty return."""
    phase, heading, last = memory.pop(_RETURN, ("first", None, None))
    if last is not None and np.max(np.abs(q[_TRACK] - last)) > POSE_TOLERANCE_RAD:
        phase, heading = "first", None
    if (
        not releasing
        and np.max(np.abs(q[_TRACK] - plan[0, _TRACK])) > POSE_TOLERANCE_RAD
    ):
        return plan

    if phase == "first":
        closing = np.flatnonzero(flex[: skills.EXECUTED] >= OPENING_RAD)
        if not closing.size or measured >= OPENING_RAD:
            return plan
        heading = skills.left_hand_heading(plan[closing[0]])
        phase = "closing"
    elif phase == "closing":
        if measured >= CLOSED_RAD:
            phase = "held"
        elif measured < OPEN_RAD and flex.max() < OPEN_RAD:
            phase = "done"
    if phase == "held":
        if measured < OPEN_RAD:
            phase = "done"
        elif flex[: skills.EXECUTED].min() < OPENING_RAD:
            phase = "opening"
    elif phase == "opening" and measured < OPEN_RAD:
        if flex.max() >= OPEN_RAD:
            phase = "done"
        elif _all_open(q[list(skills.FLEX)]):
            phase = "empty"
    if phase == "empty":
        path = np.vstack((q[list(skills.FLEX)], plan[:, skills.FLEX]))
        # Catch renewed closing anywhere, including the unexecuted half of the plan.
        if (
            not _all_open(path)
            or np.max(path - np.minimum.accumulate(path, axis=0)) >= OPEN_RAD
        ):
            phase = "done"
    if phase == "empty" and not releasing:
        changed = skills.advance_empty_arm(plan, q, heading, rows, MAX_ADDED_STEP_RAD)
        if changed is not plan:
            row, axis = np.unravel_index(
                np.abs(
                    changed[: skills.EXECUTED, :7] - plan[: skills.EXECUTED, :7]
                ).argmax(),
                (skills.EXECUTED, 7),
            )
            print(
                f"L1_EMPTY {rows} {plan[0, 0]:.6f} {plan[0, 2]:.6f} "
                f"{row} {axis} {plan[row, axis]:.6f} {changed[row, axis]:.6f}",
                file=sys.stderr,
                flush=True,
            )
            plan = changed
            phase = "done"
    memory[_RETURN] = phase, heading, plan[skills.EXECUTED - 1, _TRACK].copy()
    return plan


def step(images, state, prompt, base_actions, memory):
    """Apply the release first. Never overlap it with the opt-in arm return."""
    q = np.asarray(state)
    plan = np.asarray(base_actions)
    if (
        q.shape != (62,)
        or q.dtype.kind not in "fiu"
        or not np.isfinite(q).all()
        or plan.shape != (32, 62)
        or plan.dtype.kind != "f"
        or not np.isfinite(plan).all()
    ):
        memory.clear()
        return base_actions
    gains = _settings()
    measured = float(q[list(skills.FLEX)].mean())
    flex = plan[:, skills.FLEX].mean(axis=1)
    previous = memory.pop(_TURN, None)
    result = _release(
        plan, q, measured, flex, previous if gains.ease else None, gains.sweep
    )
    if gains.ease:
        pending = _pending_turn(plan, result)
        if pending is not None:
            memory[_TURN] = pending
    if not gains.rows:
        memory.pop(_RETURN, None)
        return result
    return _empty_return(
        result, q, measured, flex, memory, gains.rows, result is not plan
    )
