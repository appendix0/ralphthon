# SPDX-License-Identifier: Apache-2.0
"""Route M5 corrections from m5-2 (e1ef82c). Default to OpenWAM."""

from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np

from skills import m5 as skills


class M5Policy:
    """One shared OpenWAM request, with at most one optional M5 correction."""

    def __init__(self, base, options=None):
        self.base = base
        options = options or {}
        self.m5_trace = options.get("m5_trace") == "1"
        self.m5_grasp_lead = options.get("m5_grasp_lead") == "1"
        self.m5_lift_hold = options.get("m5_lift_hold")
        self._retry_mode = options.get("m5_empty_retry")
        self._pending = None
        self._pool = None
        self.reset()

    def reset(self):
        """Drop motion history on task changes. Never consume old image decisions."""
        self._retry = skills.EmptyRetry() if self._retry_mode in ("1", "2") else None
        self._gripping = False
        if self._pending is not None:
            # A running HTTP call cannot be cancelled. Leave it as a busy flag
            # until done, so a new task cannot queue up more work behind it.
            if self._pending.cancel() or self._pending.done():
                self._pending = None

    def _start_decision(self, wrist, state):
        if not os.environ.get("OPENAI_API_KEY", "").strip():
            return None
        pip = np.asarray(state).reshape(-1)[skills.PINCH]
        gripping = pip.min() > 0.45 and pip.max() > 0.75 and skills.in_pickup_view(wrist)
        entered = gripping and not self._gripping
        self._gripping = gripping
        if not entered or (self._pending is not None and not self._pending.done()):
            return None
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending = self._pool.submit(
            skills.grip_decision, wrist.copy(), time.monotonic() + skills.DECISION_TIMEOUT
        )
        return self._pending

    def predict(self, images, state, prompt):
        mode = self.m5_lift_hold
        request = None
        if self._retry is None and mode == "decision":
            try:
                request = self._start_decision(images["camera_wrist_left"], state)
            except Exception:
                # A failed optional check must not prevent the base prediction.
                request = None

        actions = self.base.predict(images, state, prompt)
        if self._retry is None and mode not in ("1", "2", "decision") and not self.m5_grasp_lead:
            return actions
        wrist = images.get("camera_wrist_left")
        if wrist is None:
            self.reset()
            return actions
        try:
            return self._correct(actions, state, wrist, request)
        except (ImportError, OSError):
            # cv2 is only needed by the opt-in experiments.
            self.reset()
            return actions

    def _correct(self, actions, state, wrist, request):
        # Preserve m5-2 precedence: retry > lift damping > earlier closure.
        call = getattr(self.base, "calls", "?") if self.m5_trace else None
        if self._retry is not None:
            return self._retry.apply(actions, state, wrist, self.m5_trace, call,
                                     wait_for_exit=self._retry_mode == "2")
        mode = self.m5_lift_hold
        if mode not in ("1", "2", "decision"):
            return skills.advance_bin_grasp(actions, wrist) if self.m5_grasp_lead else actions
        if mode == "decision":
            if request is None or request is not self._pending or not request.done():
                return actions
            try:
                choice, confidence = request.result(timeout=0)
            except Exception:
                return actions
            if self.m5_trace:
                print(f"M5 decision call={call} choice={choice} conf={confidence:.3f}", flush=True)
            if choice != "hold" or confidence < skills.MIN_HOLD_CONFIDENCE:
                return actions
        adjusted = skills.hold_lift(actions, state, wrist, follow_peak=mode != "1")
        if self.m5_trace and adjusted is not actions:
            delta = (adjusted - actions)[:16, skills.MIDDLE]
            rows = np.flatnonzero(delta.any(axis=1))
            pip, dip = delta.max(axis=0)
            print(f"M5 hold call={call} rows={len(rows)} first={rows[0]} "
                  f"pip={pip:.4f} dip={dip:.4f}", flush=True)
        return adjusted
