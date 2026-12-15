# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the M5 adapter. No services, cv2 or simulator required."""
import os
import sys
import unittest
from concurrent.futures import Future
from unittest.mock import Mock, patch

import numpy as np
import task_m5
from skills import m5


PROMPT = "Take a bolt from the yellow parts bin and put it in the kit box."


class M5Tests(unittest.TestCase):
    def setUp(self):
        self.base = Mock(spec=["predict"])
        self.raw = np.zeros((32, len(m5.JOINT_NAMES)), dtype=np.float64)
        self.base.predict.return_value = self.raw
        self.q = np.zeros(self.raw.shape[1])
        self.images = {"camera_wrist_left": np.full((360, 640, 3), 150, dtype=np.uint8)}
        self.executor = Mock()
        for p in (patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
                  patch.object(task_m5, "ThreadPoolExecutor", return_value=self.executor),
                  patch.object(m5, "in_pickup_view", return_value=True)):
            p.start()
            self.addCleanup(p.stop)

    def step(self, policy):
        self.base.predict.reset_mock()
        result = policy.predict(self.images, self.q, PROMPT)
        self.base.predict.assert_called_once_with(self.images, self.q, PROMPT)
        return result

    def test_default_no_camera_cv2_or_api(self):
        self.images.clear()
        with patch.dict(sys.modules, {"cv2": None}), patch.dict(os.environ, {"OPENAI_API_KEY": "mock"}):
            self.assertIs(self.step(task_m5.M5Policy(self.base, {})), self.raw)
            self.executor.submit.assert_not_called()
            m5.in_pickup_view.assert_not_called()

    def test_lift_hold_changes_only_left_middle_in_executed_rows(self):
        self.q[m5.PINCH] = 0.9
        self.q[m5.MIDDLE] = 0.9
        self.raw[:, m5.PINCH] = 0.8
        self.raw[:, m5.MIDDLE] = 0.8
        before = self.raw.copy()
        expected = before.copy()
        expected[:16, m5.MIDDLE] += [0.05, 0.035]
        for mode in ("1", "2"):
            with self.subTest(mode=mode):
                out = self.step(task_m5.M5Policy(self.base, {"m5_lift_hold": mode}))
                np.testing.assert_allclose(out, expected)
                np.testing.assert_array_equal(self.raw, before)

    def test_lead_uses_own_future_pose(self):
        self.raw[2:, m5.PINCH] = 0.9
        fake = Mock()
        fake.inRange.return_value = np.ones((45, 80), dtype=np.uint8)
        fake.countNonZero.return_value = 3600
        with patch.dict(sys.modules, {"cv2": fake}):
            out = self.step(task_m5.M5Policy(self.base, {"m5_grasp_lead": "1"}))
        np.testing.assert_allclose(out[:2, m5.PINCH], 0.9)
        np.testing.assert_array_equal(out[2:], self.raw[2:])
        np.testing.assert_array_equal(out[:, m5._ARM], self.raw[:, m5._ARM])

    def test_retry_priority_wait_for_exit_and_reset(self):
        opts = {"m5_empty_retry": "2", "m5_lift_hold": "decision", "m5_grasp_lead": "1"}
        policy = task_m5.M5Policy(self.base, opts)
        fake = Mock()
        fake.cvtColor.return_value = np.full((21, 58), 128, dtype=np.uint8)
        with patch.dict(sys.modules, {"cv2": fake}):
            self.step(policy)  # Retain the measured open posture.
            self.q[m5.PINCH] = 0.9
            self.raw[:, m5.PINCH] = 0.9
            self.assertIs(self.step(policy), self.raw)
            self.assertFalse(policy._retry.used)
            m5.in_pickup_view.return_value = False
            out = self.step(policy)
            self.assertTrue(policy._retry.used)
            np.testing.assert_allclose(out[15, m5.PINCH], 0.0)
            np.testing.assert_array_equal(out[16:], self.raw[16:])
        self.executor.submit.assert_not_called()
        policy.reset()
        self.assertIsNone(policy._retry.last)
        self.assertIsNone(policy._retry.open_hand)
        self.assertFalse(policy._retry.used)

    def test_decision_missing_key_skips_network(self):
        self.q[m5.PINCH] = 0.9
        self.assertIs(self.step(task_m5.M5Policy(self.base, {"m5_lift_hold": "decision"})), self.raw)
        self.executor.submit.assert_not_called()

    def test_decision_never_reuses_late_reply_or_queues_duplicates(self):
        os.environ["OPENAI_API_KEY"] = "mock"
        self.q[m5.PINCH] = 0.9
        policy = task_m5.M5Policy(self.base, {"m5_lift_hold": "decision"})
        pending = Future()
        pending.set_running_or_notify_cancel()
        self.executor.submit.return_value = pending
        with patch.object(m5, "hold_lift") as hold:
            self.assertIs(self.step(policy), self.raw)
            policy.reset()
            self.assertIs(self.step(policy), self.raw)
            pending.set_result(("hold", 1.0))
            self.assertIs(self.step(policy), self.raw)
            hold.assert_not_called()
            self.executor.submit.assert_called_once()

    def test_decision_requires_current_confident_hold(self):
        os.environ["OPENAI_API_KEY"] = "mock"
        self.q[m5.PINCH] = 0.9
        for response in (("hold", 0.85), ("empty", 1.0), ("hold", 0.84), ("late", 0.0)):
            with self.subTest(response=response), patch.object(m5, "hold_lift") as hold:
                future = Future()
                future.set_result(response)
                self.executor.submit.return_value = future
                result = self.step(task_m5.M5Policy(self.base, {"m5_lift_hold": "decision"}))
                self.assertIs(result, hold.return_value if response == ("hold", 0.85) else self.raw)
