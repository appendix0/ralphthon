# SPDX-License-Identifier: Apache-2.0
"""Fuse a visual decision with local evidence. No remote code execution."""
from luna_r2 import decide
from skills_r2 import pause_with_open_hand

RECOVERY = {
    "can_near_fingers": pause_with_open_hand,
    "luna_attached": pause_with_open_hand,
    "both_attached": pause_with_open_hand,
}


def decide_release(signal, images, enabled):
    """Either a strong local detection or a positive decision can delay retreat."""
    probability, trace = (decide(images) if enabled else
                          (None, {"status": "disabled", "requested": False}))
    if probability is not None and probability >= 0.75:
        signal = "both_attached" if signal == "can_near_fingers" else "luna_attached"
    return RECOVERY.get(signal), signal, trace
