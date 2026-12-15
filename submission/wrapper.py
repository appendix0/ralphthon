# SPDX-License-Identifier: Apache-2.0
"""One entry point for the three tasks. Keep each task's policy state separate."""
import json
import sys

import numpy as np
from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy

from task_l1 import L1Policy
from task_m5 import M5Policy
from utils_skills import DOF, EXECUTED, hold, is_r2, valid
from wrapper_r2 import R2Policy

_L1 = "pick every polybag off the conveyor and put it in the tote; let the boxes pass."


def route(prompt):
    """'Conveyor' and 'box' both occur in multiple tasks."""
    text = " ".join(prompt.casefold().split()) if isinstance(prompt, str) else ""
    matches = {
        "l1": text == _L1,
        "m5": "kit box" in text and "yellow parts bin" in text,
        "r2": is_r2(text),
    }
    hits = [name for name, match in matches.items() if match]
    return hits[0] if len(hits) == 1 else "base"


class _Prediction:
    """Keep the original targets available if an optional correction fails."""

    def __init__(self, client):
        self.client = client
        self.begin()

    def begin(self):
        self.attempted = False
        self.original = None
        self.instruction = None

    @property
    def calls(self):
        return getattr(self.client, "calls", None)

    def predict(self, images, state, prompt):
        if self.attempted:
            raise RuntimeError("Only one OpenWAM request is allowed per observation")
        self.attempted = True
        self.instruction = prompt
        raw = self.client.predict(images, state, prompt)
        if valid(raw):
            self.original = raw.copy()
        return raw


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        opts = dict(options or {})
        self.base = BaseClient()
        self.step = _Prediction(self.base)
        self.trace = opts.get("total_trace") == "1"
        # The integrated branch opts into the new R2 experiment.
        r2_options = {"r2_hints": "1", "r2_recheck": "1", **opts}
        self.policies = {
            "l1": L1Policy(self.step, opts),
            "m5": M5Policy(self.step, opts),
            "r2": R2Policy(self.step, r2_options),
        }
        self.task = None
        self.prompt = None
        self.last = {}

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
        task = route(prompt)
        if (task, prompt) != (self.task, self.prompt):
            previous = self.policies.get(self.task)
            if previous is not None:
                previous.reset()
            self.task, self.prompt = task, prompt

        policy = self.policies.get(task)
        q = np.asarray(state, dtype=np.float64)
        if q.shape != (DOF,) or not np.isfinite(q).all():
            if policy is not None:
                policy.reset()
            raise ValueError("Expected 62 finite measured joint angles")

        self.step.begin()
        error = None
        try:
            targets = (policy or self.step).predict(images, state, prompt)
        except Exception as exc:
            if policy is None:
                raise
            policy.reset()
            error = type(exc).__name__
            print(f"{task} failed ({error}), skipping correction", file=sys.stderr)
            if not self.step.attempted:
                targets = self.step.predict(images, state, prompt)
            elif self.step.original is not None:
                targets = self.step.original
            else:
                # Transport failed or produced unusable targets. Never send twice.
                targets = hold(q)

        raw = self.step.original
        if raw is None or not valid(targets) or targets.dtype != raw.dtype:
            if policy is not None:
                policy.reset()
            error = error or ("invalid_base" if raw is None else "invalid_edit")
            targets = hold(q) if raw is None else raw
        changed = (raw is not None and
                   not np.array_equal(raw[:EXECUTED], targets[:EXECUTED]))
        self.last = {"task": task, "prompt": self.step.instruction,
                     "edited": changed, "fallback": error}
        if task == "r2":
            self.last.update(policy.last)
        if self.trace:
            print("TOTAL_TRACE", json.dumps(self.last, ensure_ascii=False), flush=True)
        return targets
