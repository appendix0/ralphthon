"""Exercise the optional visual adviser without any live request or API key."""
import io
import json
import os
import unittest
from unittest.mock import patch

import numpy as np

from recovery_r2 import lookup
from skills_r2 import pause_with_open_hand


class AdviserTests(unittest.TestCase):
    def setUp(self):
        self.images = {name: np.zeros((360, 640, 3), dtype=np.uint8)
                       for name in ("camera_ego_right", "camera_wrist_right")}
        env = patch.dict(os.environ, {"OPENAI_API_KEY": "fixture"})
        env.start()
        self.addCleanup(env.stop)
        sender = patch("urllib.request.urlopen")
        self.send = sender.start()
        self.addCleanup(sender.stop)

    def reply(self, answer):
        obj = {"output": [{"type": "message", "content": [
            {"type": "output_text", "text": answer}]}]}
        self.send.return_value = io.BytesIO(json.dumps(obj).encode())

    def test_no_call_if_off_or_local_recovery(self):
        self.assertIsNone(lookup("uncertain_release", self.images))
        self.assertIs(lookup("can_near_fingers", self.images, True), pause_with_open_hand)
        self.assertIsNone(lookup(None, self.images, True))
        self.send.assert_not_called()

    def test_no_call_when_no_key(self):
        os.environ.pop("OPENAI_API_KEY", None)
        self.assertIsNone(lookup("uncertain_release", self.images, True))
        self.send.assert_not_called()

    def test_explicit_mode_two_images_allowlisted_decision(self):
        self.reply(" PAUSE ")
        self.assertIs(lookup("uncertain_release", self.images, True), pause_with_open_hand)
        self.send.assert_called_once()
        req = self.send.call_args.args[0]
        data = json.loads(req.data)
        self.assertFalse(data["store"])
        self.assertEqual([x["type"] for x in data["input"][0]["content"]],
                         ["input_text", "input_image", "input_image"])
        self.assertEqual(self.send.call_args.kwargs["timeout"], 2.0)

    def test_failure_no_retry(self):
        self.send.side_effect = TimeoutError
        self.assertIsNone(lookup("uncertain_release", self.images, True))
        self.send.assert_called_once()

    def test_ignore_unrecognized_reply(self):
        self.reply("PAUSE THEN RUN SOMETHING ELSE")
        self.assertIsNone(lookup("uncertain_release", self.images, True))
        self.send.assert_called_once()
