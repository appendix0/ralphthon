# SPDX-License-Identifier: Apache-2.0
"""Exercise the L1 handoff without an OpenWAM service or simulator."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from skills import l1 as skills
import task_l1

PROMPT = "Pick every polybag off the conveyor and put it in the tote; let the boxes pass."


class L1Release(unittest.TestCase):
    def setUp(self):
        self.state = np.zeros(62, dtype=np.float32)
        self.state[3] = -np.pi / 2  # Aim forward, slightly right of center.
        self.state[list(skills.FLEX)] = 0.6
        self.plan = np.tile(self.state, (32, 1))
        self.plan[12:, skills.FLEX] = 0.1
        self.base = Mock()
        self.base.predict.return_value = self.plan
        self.policy = task_l1.L1Policy(self.base, {})

    def predict(self):
        return self.policy.predict({}, self.state, PROMPT)

    def test_single_call_and_bounded_left_shoulder_turn(self):
        self.assertEqual(task_l1._sweep_gain(), 1.0)
        original = self.plan.copy()
        out = self.predict()
        self.base.predict.assert_called_once_with({}, self.state, PROMPT)
        np.testing.assert_array_equal(original, self.plan)
        self.assertEqual(out.dtype, self.plan.dtype)
        change = original - out
        self.assertEqual(np.flatnonzero(change.any(axis=0)).tolist(), [0, 2])
        np.testing.assert_allclose(2 * change[:, 0], change[:, 2])
        self.assertAlmostEqual(change[15, 2], np.pi / 9, places=6)
        step = np.diff(change[:, 2], prepend=0.0)
        self.assertTrue(np.all((step >= 0) & (step <= 0.035001)))

    def test_no_return_after_release(self):
        out = self.predict()
        self.state[:] = out[15]
        self.state[list(skills.FLEX)] = 0.2
        self.plan[:, skills.FLEX] = 0.05
        self.assertIs(self.predict(), self.plan)
        self.assertFalse(self.policy.memory)

    def test_no_sweep_for_transient_opening_or_wrong_heading(self):
        self.plan[14, skills.FLEX] = 0.6
        self.assertIs(self.predict(), self.plan)
        self.plan[14, skills.FLEX] = 0.1
        self.plan[:, 61] = np.pi / 2
        self.assertIs(self.predict(), self.plan)

    def test_joint_limit(self):
        self.plan[-1, 2] = skills.SHOULDER_LOWER_RAD + 0.01
        out = self.predict()
        self.assertAlmostEqual(float(out[-1, 2]), skills.SHOULDER_LOWER_RAD, places=6)

    def test_failed_edit_preserves_unmodified_plan_and_resets(self):
        def broken_step(images, state, prompt, actions, memory):
            actions[:] = np.nan
            memory["stale"] = True
            return actions

        with patch.object(task_l1, "step", broken_step), patch("sys.stderr"):
            self.assertIs(self.predict(), self.plan)
        self.assertTrue(np.isfinite(self.plan).all())
        self.assertFalse(self.policy.memory)
        self.base.predict.assert_called_once()

    def test_failed_base_is_not_retried(self):
        self.policy.memory["stale"] = True
        self.base.predict.side_effect = RuntimeError("base unavailable")
        with self.assertRaises(RuntimeError):
            self.predict()
        self.assertFalse(self.policy.memory)
        self.base.predict.assert_called_once()


if __name__ == "__main__":
    unittest.main()
