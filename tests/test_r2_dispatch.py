"""No service or simulator required. Use the event PYTHONPATH."""
import unittest
import os
from unittest.mock import Mock, patch
import numpy as np

from guards_r2 import Phase, action_guard, observe
from skills_r2 import _ARM, _RING, _MIDDLE, release_then_retreat
from wrapper_r2 import R2Policy

PROMPT = "Take the can in the third lane from the open refrigerator and place it in the basket."


class Dispatch(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"OPENAI_API_KEY": ""})
        env.start()
        self.addCleanup(env.stop)
        self.base = Mock()
        self.policy = R2Policy(self.base)
        self.frame = np.zeros((360, 640, 3), np.uint8)
        self.views = {"camera_wrist_right": self.frame}
        self.q = np.zeros(62)
        self.q[_ARM[1]] = -0.54
        self.q[_ARM[3]] = -1.12
        self.a = np.tile(self.q, (32, 1))
        self.a[:, _ARM[3]] -= np.linspace(0, 0.8, 32)
        self.opening = self.a.copy()
        self.opening[:10, [_RING, _MIDDLE]] = np.linspace(1.1, 0, 10)[:, None]

    def step(self, a, prompt=PROMPT):
        self.base.predict.return_value = a
        return self.policy.predict(self.views, self.q, prompt)

    def test_release_then_bounded_visual_retries(self):
        snap = self.opening.copy()
        result = self.step(self.opening)
        self.assertEqual(self.policy.phase, Phase.RELEASE)
        self.assertGreater(self.policy.last["delta"], 0)
        self.assertLessEqual(self.policy.last["delta"], 0.120001)
        np.testing.assert_array_equal(result[16:], snap[16:])
        np.testing.assert_array_equal(result[:, 14:], snap[:, 14:])
        np.testing.assert_array_equal(self.opening, snap)
        self.frame[70:120, 210:250, 2] = 110
        out = self.step(self.a)
        self.assertEqual(self.policy.last["guard"], "can_near_fingers")
        self.assertEqual(self.policy.last["skill"], "pause_with_open_hand")
        self.assertLessEqual(abs(out[:16, _ARM] - self.q[_ARM]).max(), 0.035001)
        np.testing.assert_array_equal(out[:, 14:], self.a[:, 14:])
        self.step(self.a)
        self.assertEqual(self.policy.last["skill"], "pause_with_open_hand")
        self.assertIs(self.step(self.a), self.a)
        self.assertEqual(self.policy.phase, Phase.RETREAT)

    def test_no_color_no_retry(self):
        self.step(self.opening)
        self.assertIs(self.step(self.a), self.a)
        self.assertEqual(self.policy.last["blue"], 0.0)

    def test_closed_hand_and_missing_view(self):
        self.frame[:, :, 2] = 150
        self.q[_RING] = 1.2
        self.assertIsNone(observe(self.q, Phase.RELEASE, self.views)[1])
        self.q[_RING] = 0
        self.assertIsNone(observe(self.q, Phase.RELEASE, {})[1])
        self.assertIsNone(observe(self.q, Phase.APPROACH, self.views)[1])

    def test_task_or_state_reset(self):
        self.frame[:, :, 2] = 150
        self.step(self.opening)
        self.assertIs(self.step(self.a, PROMPT + " Carefully."), self.a)
        self.step(self.opening)
        self.q[_ARM[0]] = 1.4
        self.assertIs(self.step(self.a), self.a)
        self.step(self.a, "Move a bolt")
        self.assertIsNone(self.policy.prompt)

    def test_guard_rejects_invalid_edits(self):
        for ij in ((0, 5), (0, _ARM[0]), (18, _ARM[2])):
            edited = self.a.copy()
            edited[ij] += 0.8
            self.assertIs(action_guard(self.a, edited, self.q)[0], self.a)

    def test_no_action_on_unused_rows(self):
        a = np.roll(self.opening, 16, axis=0)
        self.assertIs(release_then_retreat(a, PROMPT), a)

    @patch("recovery_r2.decide", return_value=(0.92, {"status":"ok","requested":True}))
    def test_luna_without_blue_and_hard_cap(self, ask):
        self.step(self.opening)
        self.step(self.a)
        self.assertEqual(self.policy.last["guard"], "luna_attached")
        self.step(self.a)
        self.assertIs(self.step(self.a), self.a)
        self.assertEqual(ask.call_count, 2)

    @patch("recovery_r2.decide", return_value=(None, {"status":"http_401","requested":True}))
    def test_auth_failure_preserves_rules_and_disables_retries(self, ask):
        self.frame[:, :, 2] = 120
        self.step(self.opening)
        self.step(self.a)
        self.assertEqual(self.policy.last["skill"], "pause_with_open_hand")
        self.step(self.a)
        self.assertEqual(self.policy.last["skill"], "pause_with_open_hand")
        ask.assert_called_once()

    @patch("wrapper_r2.time.monotonic")
    @patch("recovery_r2.decide", return_value=(None, {"status":"http_429","requested":True}))
    def test_short_rate_limit(self, ask, clock):
        clock.return_value = 10
        self.frame[:, :, 2] = 120
        self.step(self.opening)
        self.step(self.a)
        self.step(self.a)
        ask.assert_called_once()
        self.assertEqual(self.policy.last["skill"], "pause_with_open_hand")
        clock.return_value = 71
        self.policy.reset()
        self.step(self.opening)
        self.step(self.a)
        self.assertEqual(ask.call_count, 2)

    def test_return_to_initial_pose(self):
        self.step(self.a)
        self.q[_ARM[0]] += 0.4
        self.step(self.opening)
        self.step(self.a)
        self.assertEqual(self.policy.checks, 1)
        self.q[_ARM[0]] -= 0.4
        self.step(self.a)
        self.assertEqual(self.policy.checks, 0)

    def test_opening_grace_observation(self):
        self.step(self.opening)
        self.q[[_RING, _MIDDLE]] = 0.32
        self.step(self.a)
        self.assertEqual(self.policy.phase, Phase.OPENING)
        self.q[[_RING, _MIDDLE]] = 0.01
        self.frame[:, :, 2] = 110
        self.step(self.a)
        self.assertEqual(self.policy.last["guard"], "can_near_fingers")

    @patch("recovery_r2.decide")
    def test_luna_disabled_preserves_original_prompt(self, ask):
        self.policy = R2Policy(self.base, {"r2_luna": "0"})
        self.step(self.opening)
        self.step(self.a)
        ask.assert_not_called()
        self.assertEqual(self.base.predict.call_args.args[2], PROMPT)

    def test_prompt_hints_are_opt_in(self):
        self.step(self.a)
        self.assertEqual(self.base.predict.call_args.args[2], PROMPT)
        self.policy = R2Policy(self.base, {"r2_hints": "1"})
        self.step(self.a)
        self.assertTrue(self.base.predict.call_args.args[2].startswith(PROMPT + " "))


if __name__ == "__main__":
    unittest.main()
