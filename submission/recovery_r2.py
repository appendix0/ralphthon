# SPDX-License-Identifier: Apache-2.0
"""Deterministic recovery first. External advice is opt-in, bounded, and never code."""
import os

from skills_r2 import pause_with_open_hand

RECOVERY = {"can_near_fingers": pause_with_open_hand}


def ask_astra(images):
    """Optional visual tie-breaker. No outbound request without explicit opt-in by caller."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        return None
    try:
        import base64
        import json
        from urllib.request import Request, urlopen
        import cv2
        content = [{"type": "input_text", "text": (
            "The right hand should leave the can inside the basket. Is the can "
            "still touching the opening fingers? Return only PAUSE if likely, "
            "or CONTINUE otherwise. Ego and right wrist views follow.")}]
        for camera in ("camera_ego_right", "camera_wrist_right"):
            rgb = images[camera]
            ok, jpeg = cv2.imencode(".jpg", rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ok:
                return None
            content.append({"type": "input_image", "image_url":
                            "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")})
        body = {"model": "gpt-6-astra", "input": [{"role": "user", "content": content}],
                "max_output_tokens": 64, "store": False}
        req = Request("https://api.openai.com/v1/responses", data=json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        with urlopen(req, timeout=2.0) as response:
            reply = json.load(response)
        text = "".join(c.get("text", "") for item in reply["output"]
                       for c in item.get("content", []) if c.get("type") == "output_text")
        return pause_with_open_hand if text.strip().upper() == "PAUSE" else None
    except Exception:
        # Never print HTTP responses, credentials or images. No retries.
        return None


def lookup(signal, images, allow_astra=False):
    if signal in RECOVERY:
        return RECOVERY[signal]
    if signal == "uncertain_release" and allow_astra:
        return ask_astra(images)
    return None
