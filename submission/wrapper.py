# SPDX-License-Identifier: Apache-2.0
"""One entry point for the three tasks. Keep each task's policy state separate."""
import json

from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy

from task_l1 import L1Policy
from task_m5 import M5Policy
from openwam import OpenWAM
from skills.common import is_r2
from task_r2 import R2Policy

_L1 = "pick every polybag off the conveyor and put it in the tote; let the boxes pass."


def route(prompt):
    """'Conveyor' and 'box' both occur in multiple tasks."""
    text = " ".join(prompt.casefold().split()) if isinstance(prompt, str) else ""
    matches = {
        "L1": text == _L1,
        "M5": "kit box" in text and "yellow parts bin" in text,
        "R2": is_r2(text),
    }
    hits = [name for name, match in matches.items() if match]
    return hits[0] if len(hits) == 1 else "BASE"


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        opts = dict(options or {})
        self.base = BaseClient()
        self.step = OpenWAM(self.base)
        self.trace = opts.get("total_trace") == "1"
        # The integrated branch opts into the new R2 experiment.
        r2_options = {"r2_hints": "1", "r2_recheck": "1", **opts}
        self.policies = {
            "L1": L1Policy(self.step, opts),
            "M5": M5Policy(self.step, opts),
            "R2": R2Policy(self.step, r2_options),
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
        if self.task is None or prompt != self.prompt:
            previous = self.policies.get(self.task)
            if previous is not None:
                previous.reset()
            self.task = route(prompt)
            self.prompt = prompt

        policy = self.policies.get(self.task)
        targets, trace = self.step.run(policy, images, state, prompt)
        self.last = {"task": self.task, **trace}
        if self.task == "R2":
            self.last.update(policy.last)
        if self.trace:
            print("TOTAL_TRACE", json.dumps(self.last, ensure_ascii=False), flush=True)
        return targets
