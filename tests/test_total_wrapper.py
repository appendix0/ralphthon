# SPDX-License-Identifier: Apache-2.0
"""Integrated wrapper checks. No real service, GPU, grader or API keys."""
import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
import wrapper
from skills.r2 import _ARM, _MIDDLE, _RING
from task_r2 import HINTS, Phase

L1 = "Pick every polybag off the conveyor and put it in the tote; let the boxes pass."
R2 = ("Take the can in the third lane from the left out of the open refrigerator's "
      "second shelf and put it in the basket without disturbing the drinks next to it.")
M5 = ("Pick one M24 bolt from the yellow parts bin and place it in the empty "
      "compartment of the kit box before the box reaches the end of the moving conveyor.")


class Integrated(unittest.TestCase):
    def setUp(self):
        self.base = Mock(horizon=32)
        for ctx in (patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
                    patch("socket.socket.connect", side_effect=AssertionError("network")),
                    patch.object(wrapper, "BaseClient", return_value=self.base)):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.server = wrapper.Wrapper()
        self.server.load(None, {})
        self.images = {k: np.zeros((360, 640, 3), np.uint8) for k in wrapper.CAMERAS}
        self.q = np.zeros(62)
        self.q[_ARM[1]] = -0.54
        self.q[_ARM[3]] = -1.12
        self.a = np.tile(self.q, (32, 1))
        self.a[:, _ARM[3]] -= np.linspace(0, 0.8, 32)
        self.opening = self.a.copy()
        self.opening[:10, [_MIDDLE, _RING]] = np.linspace(1.1, 0, 10)[:, None]

    def send(self, prompt=R2, plan=None):
        self.base.predict.reset_mock()
        self.base.predict.return_value = self.a.copy() if plan is None else plan.copy()
        out = self.server.predict(self.images, self.q, prompt)
        self.base.predict.assert_called_once()
        self.assertEqual(out.shape, (32, 62))
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(self.server.last["prompt"], self.base.predict.call_args.args[2])
        return out

    def test_public_prompts_and_ambiguous_fallback(self):
        for text, task in ((L1, "L1"), (L1.upper(), "L1"), (M5, "M5"),
                           (R2, "R2"), (R2 + " " + M5, "BASE"), ("conveyor", "BASE")):
            self.send(text)
            self.assertEqual(self.server.last["task"], task)
            if task != "R2":
                self.assertEqual(self.server.last["prompt"], text)

    def test_route_once_per_task_instruction(self):
        with patch("wrapper.route", wraps=wrapper.route) as routing:
            self.send(R2)
            self.send(R2)
            self.assertEqual(self.server.task, "R2")
            routing.assert_called_once_with(R2)
            self.send(L1)
            self.send(M5)
            self.assertEqual(routing.call_count, 3)
            self.assertEqual(self.server.task, "M5")

    def test_task_switch_resets_checks_and_does_not_rewrite_other_prompts(self):
        self.send(plan=self.opening)
        self.images["camera_wrist_right"][:, :, 2] = 120
        self.send()
        self.assertTrue(self.server.policies["R2"].pending)
        for text in (M5, L1):
            np.testing.assert_array_equal(self.send(text), self.a)
            self.assertEqual(self.server.last["prompt"], text)
        self.assertFalse(self.server.policies["R2"].pending)
        self.send()
        self.assertEqual(self.server.last["check_count"], 0)

    def test_rehearsal_settings_remain_available(self):
        self.server.load(None, {"r2_hints": "0", "r2_recheck": "0"})
        self.images["camera_wrist_right"][:, :, 2] = 120
        self.send(plan=self.opening)
        for _ in range(3):
            self.send()
            self.assertEqual(self.server.last["prompt"], R2)
        self.assertEqual(self.server.last["check_count"], 2)
        self.assertEqual(self.server.last["skill"], "openwam")

    @patch("task_r2.decide")
    def test_intervene_recheck_then_clear_on_new_frame(self, ask):
        ask.side_effect = [(x, {"status": "ok", "requested": True, "probability": x})
                           for x in (0.87, 0.94, 0.06)]
        self.send(plan=self.opening)
        self.assertEqual(self.server.last["skill"], "release_then_retreat")
        self.assertEqual(self.server.last["prompt"], R2 + " " + HINTS[Phase.APPROACH])
        for n in (1, 2):
            self.images["camera_wrist_right"] = np.full((360, 640, 3), n, np.uint8)
            out = self.send()
            self.assertEqual(self.server.last["prompt"], R2 + " " + HINTS[Phase.VERIFY])
            self.assertEqual(self.server.last["skill"], "pause_with_open_hand")
            self.assertLessEqual(np.max(np.abs(out[:16, _ARM] - self.q[_ARM])), 0.035001)
            self.assertEqual(self.server.last["follow_up"], n == 2)
        # A new observation after a correction still needs a check when the
        # current finger position crosses the original trigger threshold.
        self.q[[_RING, _MIDDLE]] = 0.25
        np.testing.assert_array_equal(self.send(), self.a)
        self.assertEqual(ask.call_count, 3)
        self.assertEqual(self.server.last["release_verdict"], "below_threshold")
        self.assertEqual(self.server.last["prompt"], R2 + " " + HINTS[Phase.RETREAT])
        self.assertFalse(self.server.policies["R2"].pending)

    @patch("task_r2.decide")
    def test_persistent_blue_caps_api_without_claiming_separation(self, ask):
        ask.return_value = (0.05, {"status": "ok", "requested": True})
        self.images["camera_wrist_right"][:, :, 2] = 120
        self.send(plan=self.opening)
        for _ in range(3):
            self.send()
            self.assertEqual(self.server.last["skill"], "pause_with_open_hand")
        for _ in range(2):
            np.testing.assert_array_equal(self.send(), self.a)
            self.assertEqual(self.server.last["release_verdict"], "budget_exhausted")
            self.assertEqual(self.server.last["prompt"], R2 + " " + HINTS[Phase.VERIFY])
        self.assertEqual(ask.call_count, 3)
        self.images["camera_wrist_right"][:] = 0
        self.send()
        self.assertEqual(self.server.last["prompt"], R2 + " " + HINTS[Phase.RETREAT])
        self.assertEqual(ask.call_count, 3)

    def test_missing_key_is_not_a_positive_clearance(self):
        self.send(plan=self.opening)
        self.send()
        self.assertEqual(self.server.last["release_verdict"], "unverified")
        self.assertEqual(self.server.last["luna"]["status"], "no_key")

    def test_subtask_hint_tracks_motion_without_erasing_the_original_task(self):
        self.q[[_RING, _MIDDLE]] = 0.9
        for shoulder, elbow, phase in ((0.0, -2.0, Phase.EXTRACT),
                                       (-0.54, -1.7, Phase.CARRY),
                                       (-0.54, -1.2, Phase.PLACE)):
            self.q[_ARM[1]] = shoulder
            self.q[_ARM[3]] = elbow
            self.send()
            self.assertEqual(self.server.last["prompt"], R2 + " " + HINTS[phase])

    def test_postprocessing_failure_reuses_unmodified_base(self):
        def broken(images, state, text):
            self.server.step.predict(images, state, text)[:] = np.nan
            raise ValueError("invalid edit")
        with patch.object(self.server.policies["M5"], "predict", broken), patch("sys.stderr"):
            np.testing.assert_array_equal(self.send(M5), self.a)
        self.assertEqual(self.server.last["fallback"], "ValueError")

    def test_double_inference_is_blocked(self):
        def duplicate(images, state, text):
            self.server.step.predict(images, state, text)
            return self.server.step.predict(images, state, text)
        with patch.object(self.server.policies["M5"], "predict", duplicate), patch("sys.stderr"):
            np.testing.assert_array_equal(self.send(M5), self.a)
        self.assertEqual(self.server.last["fallback"], "RuntimeError")

    def test_trace_matches_sent_prompt_and_excludes_secrets(self):
        self.server.load(None, {"total_trace": "1"})
        with patch.dict(os.environ, {"OPENAI_API_KEY": "fixture-only"}), patch("builtins.print") as output:
            self.send()
        label, line = output.call_args.args
        self.assertEqual(label, "TOTAL_TRACE")
        self.assertEqual(json.loads(line)["prompt"], self.base.predict.call_args.args[2])
        self.assertNotIn("fixture-only", line)
        self.assertNotIn("image_url", line)

    def test_bad_input_targets_and_base_failure(self):
        for text in (M5, L1, R2, "unknown"):
            np.testing.assert_array_equal(self.send(text, np.zeros((31, 62))), np.tile(self.q, (32, 1)))
        self.base.predict.side_effect = TimeoutError
        with patch("sys.stderr"):
            np.testing.assert_array_equal(self.send(R2), np.tile(self.q, (32, 1)))
        self.assertEqual(self.server.last["fallback"], "TimeoutError")


if __name__ == "__main__":
    unittest.main()
