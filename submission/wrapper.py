# SPDX-License-Identifier: Apache-2.0
"""The participant entry point. The event image supplies the shared OpenWAM client."""

import base64
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
import time

import cv2
import numpy as np

from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy


_LEFT_HAND = [i for i, name in enumerate(JOINT_NAMES)
              if name.startswith("left_") and not name.startswith("left_arm_")]
_PINCH = [JOINT_NAMES.index(f"left_{finger}_finger_pip") for finger in ("index", "middle")]
_MIDDLE = [_PINCH[1], JOINT_NAMES.index("left_middle_finger_dip")]
_ARM = [JOINT_NAMES.index(f"left_arm_{i}") for i in range(7)]
_THUMB = [JOINT_NAMES.index("left_thumb_" + name) for name in ("cmc_flex", "cmc_abd", "mcp")]
_DECISION_TIMEOUT = 0.50
_MIN_HOLD_CONFIDENCE = 0.85  # Experimental veto threshold, not calibrated on M5.


def _in_pickup_view(wrist_rgb, exclude_box=True):
    hsv = cv2.cvtColor(wrist_rgb[::8, ::8], cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (8, 95, 40), (37, 255, 255))
    if cv2.countNonZero(yellow) <= 0.25 * yellow.size:
        return False
    if exclude_box:
        blue = cv2.inRange(hsv, (95, 75, 25), (135, 255, 255))
        if cv2.countNonZero(blue) >= 0.15 * blue.size:
            return False
    return True


def _grip_decision(wrist_rgb, deadline):
    """One image, one choice, no retry. Never send prompts, credentials or logs as input."""
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(wrist_rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return "uncertain", 0.0
    image = "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")
    body = json.dumps({
        "model": "gpt-6-luna",
        "input": [{"role": "user", "content": [
            {"type": "input_text", "text": "Simulated left wrist view. Fingers enter from the top."},
            {"type": "input_image", "image_url": image},
        ]}],
        "questions": [{
            "name": "grip", "type": "choice",
            "instructions": "Is a part visibly secured between opposing fingertips? "
                            "A closed hand or a part on the bin floor alone is not evidence.",
            "choices": [
                {"value": "hold", "description": "A part is visibly pinched between the fingers."},
                {"value": "empty", "description": "The hand is empty or clear of the part."},
                {"value": "uncertain", "description": "Occluded, ambiguous, or releasing at the box."},
            ],
        }],
    })
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return "late", 0.0
    conn = http.client.HTTPSConnection("api.openai.com", timeout=remaining)
    try:
        conn.request("POST", "/v1/decisions", body, {
            "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
            "Content-Type": "application/json",
        })
        response = conn.getresponse()
        if response.status != 200:
            return "http_error", 0.0
        answer, = json.loads(response.read(32768))["answers"]
        if answer.get("type") != "choice" or answer.get("name") != "grip":
            return "uncertain", 0.0
        value, confidence = answer["choice"], answer["confidence"]
        if (value not in ("hold", "empty", "uncertain")
                or type(confidence) not in (float, int) or not 0 <= confidence <= 1):
            return "uncertain", 0.0
        if time.monotonic() > deadline:
            return "late", 0.0
        return value, confidence
    finally:
        conn.close()


def _hold_lift(actions, state, wrist_rgb, *, follow_peak=False):
    """Attenuate small releases during pickup. Re-anchor to real joints every call."""
    measured = np.asarray(state).reshape(-1)
    targets = actions[:16, _MIDDLE]
    if follow_peak:
        # The hand can close and start to unwind inside one 16-row command.
        # A target peak is a reference for damping, not proof of contact.
        index = actions[:16, _PINCH[0]]
        peak = np.maximum.accumulate(np.vstack((measured[_MIDDLE], targets)), axis=0)[1:]
        loss = peak - targets
        index_peak = np.maximum.accumulate(np.r_[measured[_PINCH[0]], index])[1:]
        # Leave a deliberate opening or a retry entirely to the base policy.
        if loss[:, 0].max() > 0.22 or (index_peak - index).max() > 0.12:
            return actions
        active = (index > 0.75) & (targets[:, 0] > 0.65) & (loss[:, 0] > 0.045)
        if not active.any():
            return actions
        loss = loss * active[:, None]
    else:
        if not np.all(measured[_PINCH] > 0.75):
            return actions
        loss = measured[_MIDDLE] - targets
        if not (targets[:, 0].min() > 0.65 and loss[:, 0].max() > 0.045):
            return actions
    if not _in_pickup_view(wrist_rgb, exclude_box=follow_peak):
        return actions
    adjusted = actions.copy()
    adjusted[:16, _MIDDLE] += np.clip(0.5 * loss, 0.0, [0.05, 0.035])
    return adjusted


def _advance_bin_grasp(actions, wrist_rgb):
    """Close slightly earlier when the fingers are sweeping across a part in the bin."""
    # The runner executes 16 rows. Look two actions ahead within OpenWAM's
    # current prediction, never across requests or episode boundaries.
    flex = actions[:18, _PINCH]
    closing = np.min(flex[2:] - flex[:-2], axis=1)
    if closing.max() < 0.12:
        return actions

    hsv = cv2.cvtColor(wrist_rgb[::8, ::8], cv2.COLOR_RGB2HSV)
    yellow = cv2.inRange(hsv, (8, 95, 40), (37, 255, 255))
    if cv2.countNonZero(yellow) < 0.25 * yellow.size:
        return actions

    # Blend towards the model's own future hand pose only during closure.
    # Keep the arm trajectory, steady hold and opening motion unchanged.
    weight = np.clip((closing - 0.04) / 0.16, 0.0, 1.0)[:, None]
    hand = actions[:18, _LEFT_HAND]
    adjusted = actions.copy()
    adjusted[:16, _LEFT_HAND] = hand[:-2] + weight * (hand[2:] - hand[:-2])
    return adjusted


class _EmptyRetry:
    """Recover a missed pickup once, before committing to the moving box."""

    def __init__(self):
        self.last = self.open_hand = None
        self.near_bin = self.used = False
        self.age = 0

    def apply(self, actions, state, wrist, trace, call, *, wait_for_exit=False):
        q = np.asarray(state).reshape(-1)
        pin = q[_PINCH]
        near = _in_pickup_view(wrist)
        last = self.last
        # New episodes have no reset callback. Never replay across a discontinuity.
        if (last is None or np.max(np.abs(q[_ARM] - last[-1, _ARM])) > 0.28
                or (not near and pin.max() < 0.25)):
            self.__init__()
            last = None
        self.age += 1
        if near and pin.max() < 0.30:
            self.open_hand = q[_LEFT_HAND].copy()
            self.age = 0
        out = actions
        if (last is not None and self.near_bin and not self.used
                and self.open_hand is not None and self.age <= 5 and pin.min() > 0.72
                and actions[:16, _PINCH].min() > 0.61):
            # Free fingers closely follow the actual last executed target.
            # A dark extension below the tips or thumb resistance vetoes retry.
            residual = np.max(np.abs(q[_THUMB] - last[-1, _THUMB]))
            crop = cv2.cvtColor(wrist[182:224:2, 285:400:2], cv2.COLOR_RGB2GRAY)
            dark = float(np.mean(crop < 28))
            empty = residual < 0.017 and dark < 0.25
            if trace:
                print(f"M5 probe call={call} thumb={residual:.4f} dark={dark:.3f} "
                      f"empty={int(empty)} near={int(near)}", flush=True)
            # v2 lets OpenWAM finish its own pickup attempts inside the bin.
            if empty and not (wait_for_exit and near):
                out = actions.copy()
                # Reopen toward our observed pre-grasp pose. Retrace only the
                # last part of the arm path to keep the wrist above the bin.
                w = np.minimum(np.arange(1, 17)[:, None] / 10, 1.0)
                out[:16, _LEFT_HAND] = q[_LEFT_HAND] + w * (self.open_hand - q[_LEFT_HAND])
                back = last[np.arange(15, 7, -1).repeat(2)][:, _ARM]
                out[:16, _ARM] = back + (1.0 - w) * (q[_ARM] - back[0])
                self.used = True
                if trace:
                    print(f"M5 retry call={call} rows=16", flush=True)
        self.last = out[:16].copy()
        self.near_bin = near
        return out


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        self.base = BaseClient()
        # Experimental only. Enable on the policy server with --option m5_grasp_lead=1.
        self.m5_grasp_lead = options.get("m5_grasp_lead") == "1"
        # 1 uses measured closure only. 2 follows closure inside the current chunk.
        self.m5_lift_hold = options.get("m5_lift_hold")
        self.m5_trace = options.get("m5_trace") == "1"
        # Opt-in only: --option m5_lift_hold=decision. The default makes no API calls.
        self._pool = (ThreadPoolExecutor(max_workers=1)
                      if self.m5_lift_hold == "decision" and os.environ.get("OPENAI_API_KEY") else None)
        self._pending = None
        self._gripping = False
        retry = options.get("m5_empty_retry")
        self._retry = _EmptyRetry() if retry in ("1", "2") else None
        self._wait_for_exit = retry == "2"

    def _start_decision(self, wrist, state):
        if self._pool is None:
            return None
        pip = np.asarray(state).reshape(-1)[_PINCH]
        gripping = pip.min() > 0.45 and pip.max() > 0.75 and _in_pickup_view(wrist)
        entered = gripping and not self._gripping
        self._gripping = gripping
        if not entered or (self._pending is not None and not self._pending.done()):
            return None
        self._pending = self._pool.submit(_grip_decision, wrist.copy(),
                                          time.monotonic() + _DECISION_TIMEOUT)
        return self._pending

    def info(self):
        return {
            "model_family": "openwam",
            "joint_names": JOINT_NAMES,
            "frame_hw": [360, 640],
            "camera_set": CAMERAS,
            "action_horizon": self.base.horizon,
            "action_representation": {"type": "absolute"},
        }

    def predict(self, images, state, prompt):
        """Return absolute joint targets from the four RGB views, measured joints and task text."""
        instruction = prompt.lower()
        if "kit box" not in instruction or "yellow parts bin" not in instruction:
            self._gripping = False
            if self._retry is not None:
                self._retry = _EmptyRetry()
            return self.base.predict(images, state, prompt)
        if self._retry is not None:
            raw = self.base.predict(images, state, prompt)
            return self._retry.apply(raw, state, images["camera_wrist_left"],
                                     self.m5_trace, self.base.calls, wait_for_exit=self._wait_for_exit)
        mode = self.m5_lift_hold
        if mode not in ("1", "2", "decision"):
            actions = self.base.predict(images, state, prompt)
            return _advance_bin_grasp(actions, images["camera_wrist_left"]) if self.m5_grasp_lead else actions

        wrist = images["camera_wrist_left"]
        request = None
        if mode == "decision":
            try:
                request = self._start_decision(wrist, state)
            except Exception:
                return self.base.predict(images, state, prompt)
        actions = self.base.predict(images, state, prompt)
        if mode == "decision":
            # Only this observation's answer can authorize damping. Never wait for the API.
            if request is None or not request.done():
                return actions
            try:
                choice, confidence = request.result(timeout=0)
            except Exception:
                return actions
            if self.m5_trace:
                print(f"M5 decision call={self.base.calls} choice={choice} conf={confidence:.3f}", flush=True)
            if choice != "hold" or confidence < _MIN_HOLD_CONFIDENCE:
                return actions
        adjusted = _hold_lift(actions, state, wrist, follow_peak=mode != "1")
        if self.m5_trace and adjusted is not actions:
            delta = (adjusted - actions)[:16, _MIDDLE]
            rows = np.flatnonzero(delta.any(axis=1))
            pip, dip = delta.max(axis=0)
            print(f"M5 hold call={self.base.calls} rows={len(rows)} first={rows[0]} "
                  f"pip={pip:.4f} dip={dip:.4f}", flush=True)
        return adjusted
