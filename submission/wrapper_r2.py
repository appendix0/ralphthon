# SPDX-License-Identifier: Apache-2.0
"""R2 runtime dispatcher. The offline experiment record lives in R2.md."""
import json
import time

import numpy as np

from guards_r2 import Phase, action_guard, observe
from recovery_r2 import decide_release
from skills_r2 import _ARM, adjust_approach, release_start, release_then_retreat
from utils_skills import DOF, EXECUTED, hold, is_r2, valid

# Optional edits retain the original target, shelf and lane instructions.
HINTS = {
    Phase.APPROACH: "Approach the top of the specified can without moving adjacent drinks.",
    Phase.PLACE: "Lower the can into the basket before opening the fingers.",
    Phase.VERIFY: "Keep the hand open above the basket until the can separates.",
}


class R2Policy:
    def __init__(self, base, options=None):
        self.base = base
        opts = options or {}
        self.trace = opts.get("r2_trace") == "1"
        self.approach = opts.get("r2_approach") == "1"
        self.hints = opts.get("r2_hints") == "1"
        self.luna = opts.get("r2_luna", "1") == "1"
        self.luna_resume = 0.0
        self.reset()

    def reset(self):
        self.phase = Phase.APPROACH
        self.prompt = None
        self.last_arm = None
        self.initial_arm = None
        self.departed = False
        self.checks = 0
        self.last = {}

    def predict(self, images, state, prompt):
        started = time.perf_counter()
        if not is_r2(prompt):
            self.reset()
            return self.base.predict(images, state, prompt)

        state = np.asarray(state, dtype=np.float64)
        if state.shape != (DOF,) or not np.isfinite(state).all():
            self.reset()
            raise ValueError("Expected 62 finite measured joint angles")
        # The serving interface has no episode marker. Discard history on a
        # task change or a discontinuity from the last executed arm target.
        if prompt != self.prompt or (self.last_arm is not None and
                                     np.max(np.abs(state[_ARM] - self.last_arm)) > 0.65):
            self.reset()
        if self.initial_arm is not None:
            distance = np.max(np.abs(state[_ARM] - self.initial_arm))
            if self.departed and distance < 0.005:
                self.reset()
            elif distance > 0.3:
                self.departed = True
        if self.initial_arm is None:
            self.initial_arm = state[_ARM].copy()
        self.prompt = prompt
        phase, signal, blue = observe(state, self.phase, images)
        recovery = None
        decision = {"status": "not_checked", "requested": False}
        if phase == Phase.VERIFY and self.checks < 2:
            self.checks += 1
            recovery, signal, decision = decide_release(
                signal, images, self.luna and time.monotonic() >= self.luna_resume)
            if decision["status"] in ("http_400", "http_401", "http_403", "http_404"):
                self.luna_resume = float("inf")
            elif decision["status"] == "http_429":
                self.luna_resume = time.monotonic() + 60.0
            if recovery is None:
                phase = Phase.RETREAT
        elif phase == Phase.VERIFY:
            phase, signal = Phase.RETREAT, None
        hint = HINTS.get(phase) if self.hints else None
        instruction = prompt if not hint else prompt.rstrip() + " " + hint
        start = time.perf_counter()
        raw = self.base.predict(images, state, instruction)
        base_ms = (time.perf_counter() - start) * 1000

        skill, rejection = "openwam", None
        if not valid(raw):
            result, skill, rejection = hold(state), "hold", "invalid_base"
            phase = Phase.APPROACH
        else:
            candidate = raw
            if recovery is not None:
                skill = recovery.__name__
                candidate = recovery(state, raw)
            elif release_start(raw) is not None:
                phase = Phase.RELEASE
                skill = "release_then_retreat"
                candidate = release_then_retreat(raw, prompt)
            elif self.approach and phase == Phase.APPROACH:
                candidate = adjust_approach(raw, prompt)
                if candidate is not raw:
                    skill = "adjust_approach"
            result, rejection = action_guard(raw, candidate, state, recovery is not None)

        self.phase = phase
        self.last_arm = result[EXECUTED - 1, _ARM].copy()
        delta = float(np.max(np.abs(result[:EXECUTED] - raw[:EXECUTED]))) if valid(raw) else None
        self.last = {"phase": phase.value, "skill": skill, "guard": signal,
                     "blue": blue, "hint": bool(hint), "luna": decision,
                     "rejected": rejection, "delta": delta, "base_ms": round(base_ms, 2),
                     "predict_ms": round(1000 * (time.perf_counter() - started), 2)}
        if self.trace:
            print("R2_TRACE", json.dumps(self.last), flush=True)
        return result
