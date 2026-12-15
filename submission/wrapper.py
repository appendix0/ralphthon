# SPDX-License-Identifier: Apache-2.0
"""The participant entry point. Route each task sentence to its own module and fall back to OpenWAM.

R2: wrapper_r2.py and its helpers. L1: task_l1.py, skills_l1.py, l1.json. M5: wrapper_m5.py, the m5-2 entry point unchanged. Any other sentence returns OpenWAM unchanged.
"""

import sys

import numpy as np
from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy


def _log(message):
    print(message, file=sys.stderr, flush=True)


# A missing or broken task module must not stop the server or the other tasks.
try:
    from utils_skills import is_r2 as _is_r2
    from wrapper_r2 import R2Policy as _R2Policy
except Exception as error:  # noqa: BLE001
    _is_r2 = _R2Policy = None
    _log(f"R2 unavailable ({type(error).__name__}: {error}), using OpenWAM")

try:
    from task_l1 import step as _l1_step
except Exception as error:  # noqa: BLE001
    _l1_step = None
    _log(f"L1 unavailable ({type(error).__name__}: {error}), using OpenWAM")



try:
    from wrapper_m5 import Wrapper as _M5Policy
except Exception as error:  # noqa: BLE001
    _M5Policy = None
    _log(f"M5 unavailable ({type(error).__name__}: {error}), using OpenWAM")


def _is_m5(text):
    words = text.casefold()
    return "kit box" in words and "yellow parts bin" in words


def _is_l1(text):
    words = text.casefold()
    return "polybag" in words and "tote" in words


def _usable(actions):
    return (
        isinstance(actions, np.ndarray)
        and actions.shape == (32, 62)
        and actions.dtype.kind == "f"
        and bool(np.isfinite(actions).all())
    )


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        self.base = BaseClient()
        self.l1_memory = {}
        self.routed = None
        self.r2 = None
        self.m5 = None
        if _M5Policy is not None:
            try:
                m5 = _M5Policy()
                m5.load(checkpoint, options)
                self.m5 = m5
            except Exception as error:  # noqa: BLE001
                _log(f"M5 unavailable ({type(error).__name__}: {error}), using OpenWAM")
        if _R2Policy is not None:
            try:
                self.r2 = _R2Policy(self.base, options)
            except Exception as error:  # noqa: BLE001
                _log(f"R2 unavailable ({type(error).__name__}: {error}), using OpenWAM")

    def info(self):
        return {
            "model_family": "openwam",
            "joint_names": JOINT_NAMES,
            "frame_hw": [360, 640],
            "camera_set": CAMERAS,
            "action_horizon": self.base.horizon,
            "action_representation": {"type": "absolute"},
        }

    def _note(self, task):
        # One line per task change, so a run shows where each call went.
        if task != self.routed:
            self.routed = task
            _log(f"ROUTE {task}")

    def _reset_r2(self):
        if self.r2 is not None:
            try:
                self.r2.reset()
            except Exception:  # noqa: BLE001
                pass

    def predict(self, images, state, prompt):
        text = prompt if isinstance(prompt, str) else ""

        # R2 calls OpenWAM inside its policy, so it is not called here.
        if self.r2 is not None and _is_r2(text):
            self._note("r2")
            try:
                actions = self.r2.predict(images, state, prompt)
                if _usable(actions):
                    return actions
                raise ValueError("invalid R2 targets")
            except Exception as error:  # noqa: BLE001
                _log(f"R2 failed ({type(error).__name__}: {error}), using OpenWAM")
                self._reset_r2()
                return self.base.predict(images, state, prompt)

        # M5 also calls OpenWAM inside its own policy.
        if self.m5 is not None and _is_m5(text):
            self._note("m5")
            try:
                actions = self.m5.predict(images, state, prompt)
                if _usable(actions):
                    return actions
                raise ValueError("invalid M5 targets")
            except Exception as error:  # noqa: BLE001
                _log(f"M5 failed ({type(error).__name__}: {error}), using OpenWAM")
                return self.base.predict(images, state, prompt)

        # Each task keeps its own history, so calls of different tasks may interleave.
        base = self.base.predict(images, state, prompt)

        if _l1_step is not None and _is_l1(text):
            self._note("l1")
            try:
                result = _l1_step(images, state, prompt, base.copy(), self.l1_memory)
                if not _usable(result) or result.dtype != base.dtype:
                    raise ValueError("invalid L1 targets")
                return base if np.array_equal(result, base) else result
            except Exception as error:  # noqa: BLE001
                self.l1_memory.clear()
                _log(f"L1 failed ({type(error).__name__}: {error}), using OpenWAM")
                return base

        # Unknown sentences: OpenWAM unchanged.
        self._note("base")
        return base
