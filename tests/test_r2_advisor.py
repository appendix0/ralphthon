"""Mock the Decisions endpoint. No real connections, prompts or keys."""
import io
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from luna_r2 import decide
from recovery_r2 import decide_release
from skills_r2 import pause_with_open_hand


class AdviserTests(unittest.TestCase):
    def setUp(self):
        self.images = {name: np.zeros((360, 640, 3), dtype=np.uint8)
                       for name in ("camera_ego_right", "camera_wrist_right")}
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "fixture"})
        env.start()
        self.addCleanup(env.stop)
        sender = patch("luna_r2.urlopen")
        self.send = sender.start()
        self.addCleanup(sender.stop)

    def reply(self, score):
        obj = {"answers": [{"name": "attached", "type": "predicate", "probability": score}],
               "usage": {"input_tokens": 501}}
        self.send.return_value = io.BytesIO(json.dumps(obj).encode())

    def test_no_key_local_recovery(self):
        os.environ.pop("OPENAI_API_KEY", None)
        skill, signal, trace = decide_release("can_near_fingers", self.images, True)
        self.assertIs(skill, pause_with_open_hand)
        self.assertEqual(trace["status"], "no_key")
        self.send.assert_not_called()

    def test_decision_payload(self):
        self.reply(0.80)
        skill, signal, trace = decide_release(None, self.images, True)
        self.assertIs(skill, pause_with_open_hand)
        self.assertEqual(signal, "luna_attached")
        self.assertEqual(trace["tokens"], 501)
        self.send.assert_called_once()
        req = self.send.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.openai.com/v1/decisions")
        data = json.loads(req.data)
        self.assertEqual(data["model"], "gpt-6-luna")
        self.assertEqual(data["questions"][0]["type"], "predicate")
        self.assertEqual(data["input"][0]["type"], "message")
        self.assertEqual(data["input"][0]["role"], "user")
        self.assertEqual([x["type"] for x in data["input"][0]["content"]], ["input_image", "input_image"])
        self.assertEqual(self.send.call_args.kwargs["timeout"], 1.5)

    def test_timeout_no_retry(self):
        self.send.side_effect = TimeoutError
        self.assertIsNone(decide(self.images)[0])
        self.send.assert_called_once()

    def test_invalid_probability(self):
        for x in ("PAUSE", True, float("nan"), -1.0, 1.5):
            self.reply(x)
            self.assertIsNone(decide(self.images)[0])

    def test_fusion(self):
        for p,local,expected in [(0.12, None, None), (0.12, "can_near_fingers", "can_near_fingers"),
                                 (0.94, "can_near_fingers", "both_attached"),
                                 (0.90, "uncertain_release", "luna_attached")]:
            self.reply(p)
            self.assertEqual(decide_release(local, self.images, True)[1], expected)
