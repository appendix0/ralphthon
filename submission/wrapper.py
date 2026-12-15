# SPDX-License-Identifier: Apache-2.0
"""The participant entry point. The event image supplies the shared OpenWAM client."""

import cv2
import numpy as np

from base_client import CAMERAS, JOINT_NAMES, BaseClient
from dexbench_policy_server import ServedPolicy


_LEFT_HAND = [i for i, name in enumerate(JOINT_NAMES)
              if name.startswith("left_") and not name.startswith("left_arm_")]
_PINCH = [JOINT_NAMES.index(f"left_{finger}_finger_pip") for finger in ("index", "middle")]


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


class Wrapper(ServedPolicy):
    def load(self, checkpoint, options):
        self.base = BaseClient()
        # Experimental only. Enable on the policy server with --option m5_grasp_lead=1.
        self.m5_grasp_lead = options.get("m5_grasp_lead") == "1"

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
        actions = self.base.predict(images, state, prompt)
        if not self.m5_grasp_lead:
            return actions
        instruction = prompt.lower()
        if "kit box" in instruction and "yellow parts bin" in instruction:
            return _advance_bin_grasp(actions, images["camera_wrist_left"])
        return actions
