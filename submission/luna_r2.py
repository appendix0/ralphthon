# SPDX-License-Identifier: Apache-2.0
"""One bounded visual decision via the OpenAI Decisions API."""
import base64
import io
import json
import math
import os
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

MODEL = "gpt-6-luna"
ENDPOINT = "https://api.openai.com/v1/decisions"
QUESTION = (
    "In this robot wrist view and enlarged center crop, is a drink can directly against a black "
    "robot finger? Answer yes if even ONE black fingertip touches or overlaps the silver rim or "
    "upper side of the foreground can. The fingers can be open. Answer no if there is a visible "
    "gap, no can beneath the hand, or only distant drinks on the shelves."
)


def _image(rgb):
    from PIL import Image
    data = io.BytesIO()
    Image.fromarray(rgb).save(data, format="JPEG", quality=85)
    return {"type": "input_image", "detail": "low",
            "image_url": "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode()}


def decide(images, timeout=1.5):
    """Return (probability or None, safe telemetry). Never log credentials or raw responses."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    trace = dict(status="no_key", ms=0, tokens=0, requested=False)
    if not key:
        return None, trace
    start = time.monotonic()
    try:
        body = {
            "model": MODEL,
            "input": [{"type": "message", "role": "user", "content": [
                _image(images["camera_wrist_right"]), _image(images["camera_wrist_right"][:225, 135:455])]}],
            "questions": [{"name": "attached", "type": "predicate", "instructions": QUESTION}],
        }
        req = Request(ENDPOINT, data=json.dumps(body).encode(),
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        trace["requested"] = True
        with urlopen(req, timeout=timeout) as response:
            reply = json.load(response)
        trace["tokens"] = int(reply.get("usage", {}).get("input_tokens", 0))
        answer = next(x for x in reply["answers"] if x["name"] == "attached" and x["type"] == "predicate")
        p = answer["probability"]
        if type(p) not in (int, float) or not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("bad probability")
        trace.update(status="ok", probability=float(p))
        return float(p), trace
    except HTTPError as exc:
        trace["status"] = "http_" + str(exc.code)
    except Exception as exc:
        trace["status"] = type(exc).__name__
    finally:
        trace["ms"] = round((time.monotonic() - start) * 1000, 1)
    return None, trace
