# SPDX-License-Identifier: Apache-2.0
"""R2 runtime dispatcher. The offline experiment record lives in R2.md."""
import json
import time

import numpy as np

from guards_r2 import Phase, action_guard, observe, release_signal
from luna_r2 import decide
from skills import r2 as skills
from skills.r2 import _ARM
from skills.common import DOF, EXECUTED, hold, is_r2, valid

# Optional edits retain the original target, shelf and lane instructions.
HINTS = {
    Phase.APPROACH: "Approach the top of the specified can without moving adjacent drinks.",
    Phase.GRASP: "Secure the requested can without squeezing adjacent drinks.",
    Phase.EXTRACT: "Keep the grasp and draw the can clear of the shelf.",
    Phase.CARRY: "Keep the can upright and move it over the basket.",
    Phase.PLACE: "Lower the can into the basket before opening the fingers.",
    Phase.OPENING: "Continue opening the fingers without pulling the can away.",
    Phase.RETREAT: "Withdraw the open hand gently without dragging the can.",
    Phase.VERIFY: "Keep the hand open above the basket until the can separates.",
}


def decide_release(signal, images, enabled):
    """Either a strong local detection or a positive decision can delay retreat."""
    probability, trace = (decide(images) if enabled else
                          (None, {"status": "disabled", "requested": False}))
    local_hit = signal == "can_near_fingers"
    luna_hit = probability is not None and probability >= 0.75
    if luna_hit:
        signal = "both_attached" if local_hit else "luna_attached"
    skill = skills.pause_with_open_hand if local_hit or luna_hit else None
    return skill, signal, trace


class R2Policy:
    def __init__(self, base, options=None):
        self.base = base
        opts = options or {}
        self.trace = opts.get("r2_trace") == "1"
        self.approach = opts.get("r2_approach") == "1"
        self.hints = opts.get("r2_hints") == "1"
        self.recheck = opts.get("r2_recheck") == "1"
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
        self.pending = False
        self.holds = 0
        self.last = {}

    def predict(self, images, state, prompt):
        started = time.perf_counter()
        if prompt != self.prompt and not is_r2(prompt):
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
        # Always use a fresh observation after an applied hold. The last
        # follow-up is available only after two consecutive interventions.
        follow_up = self.recheck and self.pending
        self.pending = False
        if follow_up and phase != Phase.VERIFY:
            phase, signal, blue = release_signal(images)
        recovery = None
        verdict = "not_checked"
        decision = {"status": "not_checked", "requested": False}
        limit = 3 if follow_up and self.holds >= 2 else 2
        if phase == Phase.VERIFY and self.checks < limit:
            self.checks += 1
            recovery, signal, decision = decide_release(
                signal, images, self.luna and time.monotonic() >= self.luna_resume)
            if decision["status"] in ("http_400", "http_401", "http_403", "http_404"):
                self.luna_resume = float("inf")
            elif decision["status"] == "http_429":
                self.luna_resume = time.monotonic() + 60.0
            if recovery is not None:
                verdict = "attached"
            else:
                # No API response is not evidence of physical separation.
                verdict = ("below_threshold" if decision.get("status") == "ok"
                           and blue is not None else "unverified")
                phase = Phase.RETREAT
        elif phase == Phase.VERIFY:
            verdict = "budget_exhausted"
            # Stop external calls and repeated hard motion limits. If blue
            # persists, continue asking for an open hand, never for withdrawal.
            if not self.recheck or signal != "can_near_fingers":
                phase = Phase.RETREAT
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
            elif skills.release_start(raw) is not None:
                phase = Phase.RELEASE
                skill = "release_then_retreat"
                candidate = skills.release_then_retreat(raw, prompt)
            elif self.approach and phase == Phase.APPROACH:
                candidate = skills.adjust_approach(raw, prompt)
                if candidate is not raw:
                    skill = "adjust_approach"
            result, rejection = action_guard(raw, candidate, state, recovery is not None)

        self.pending = (self.recheck and skill == "pause_with_open_hand"
                        and rejection is None)
        self.holds = self.holds + 1 if self.pending else 0
        self.phase = phase
        self.last_arm = result[EXECUTED - 1, _ARM].copy()
        delta = float(np.max(np.abs(result[:EXECUTED] - raw[:EXECUTED]))) if valid(raw) else None
        self.last = {"phase": phase.value, "skill": skill, "guard": signal,
                     "check_count": self.checks, "follow_up": follow_up,
                     "release_verdict": verdict, "instruction": instruction,
                     "blue": blue, "hint": bool(hint), "luna": decision,
                     "rejected": rejection, "delta": delta, "base_ms": round(base_ms, 2),
                     "predict_ms": round(1000 * (time.perf_counter() - started), 2)}
        if self.trace:
            print("R2_TRACE", json.dumps(self.last), flush=True)
        return result
