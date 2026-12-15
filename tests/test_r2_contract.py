"""Offline contract tests. Put submission and the supplied client on PYTHONPATH."""
import os
import unittest
from unittest import mock

import numpy as np
import wrapper


R2 = "Take the can in the third lane from the left out of the open refrigerator's second shelf and put it in the basket."
CAMERA_KEYS = ("camera_ego_left", "camera_ego_right", "camera_wrist_left", "camera_wrist_right")


class WrapperContract(unittest.TestCase):
    def setUp(self):
        # No API or OpenWAM transport in this suite, even on a configured machine.
        for guard in (
            mock.patch.dict(os.environ, {"OPENAI_API_KEY": ""}),
            mock.patch("socket.socket.connect", side_effect=AssertionError("unexpected network call")),
            mock.patch("socket.getaddrinfo", side_effect=AssertionError("unexpected DNS lookup")),
        ):
            guard.start()
            self.addCleanup(guard.stop)

        self.images = {k: np.full((360, 640, 3), 20 + 15 * i, dtype=np.uint8)
                       for i, k in enumerate(CAMERA_KEYS)}
        self.state = np.arange(-31, 31, dtype=np.float64) / 128
        self.actions = self.state[None, :] + np.arange(32)[:, None] / 1024
        self.base = mock.Mock(spec=["horizon", "predict"])
        self.base.horizon = 32
        self.base.predict.return_value = self.actions.copy()
        client = mock.patch.object(wrapper, "BaseClient", return_value=self.base)
        client.start()
        self.addCleanup(client.stop)
        self.policy = wrapper.Wrapper()
        self.policy.load(None, {})

    def test_info(self):
        info = self.policy.info()
        self.assertEqual(info["model_family"], "openwam")
        self.assertEqual(len(wrapper.JOINT_NAMES), 62)
        self.assertSequenceEqual(list(info["joint_names"]), list(wrapper.JOINT_NAMES))
        self.assertSequenceEqual(list(info["camera_set"]), list(wrapper.CAMERAS))
        self.assertCountEqual(info["camera_set"], CAMERA_KEYS)
        self.assertEqual(list(info["frame_hw"]), [360, 640])
        self.assertEqual(info["action_horizon"], 32)
        self.assertEqual(info["action_representation"]["type"], "absolute")
        self.base.predict.assert_not_called()

    def test_other_tasks_pass_through_even_for_release_pose(self):
        # Mimic opening the hand as the arm retracts, but outside the R2 task.
        expected = self.actions.copy()
        for name, values in (
            ("right_arm_1", -0.5),
            ("right_arm_3", np.linspace(-1.1, -1.45, 32)),
            ("right_middle_finger_pip", np.r_[np.linspace(1.1, 0.0, 10), np.zeros(22)]),
            ("right_ring_finger_pip", np.r_[np.linspace(1.1, 0.0, 10), np.zeros(22)]),
        ):
            expected[:, list(wrapper.JOINT_NAMES).index(name)] = values
        for prompt in ("Put the bags into the tote.", "Place the bolt in the empty kit compartment."):
            with self.subTest(prompt=prompt):
                self.base.predict.reset_mock()
                self.base.predict.return_value = expected.copy()
                out = self.policy.predict(self.images, self.state, prompt)
                self.base.predict.assert_called_once()
                np.testing.assert_array_equal(out, expected)

    def test_normal_r2_calls_base_once(self):
        out = self.policy.predict(self.images, self.state, R2)
        self.base.predict.assert_called_once()
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual(out.shape, (32, 62))
        self.assertTrue(np.isfinite(out).all())

    def test_bad_shape_holds_measured_pose(self):
        self.check_hold(self.actions[:, :-1])

    def test_bad_horizon_holds_measured_pose(self):
        self.check_hold(self.actions[:16])

    def test_nan_holds_measured_pose(self):
        bad = self.actions.copy()
        bad[5, 10] = np.nan
        self.check_hold(bad)

    def check_hold(self, invalid):
        self.base.predict.return_value = invalid
        expected = np.repeat(self.state[None, :], 32, axis=0)
        out = self.policy.predict(self.images, self.state, R2)
        self.base.predict.assert_called_once()
        self.assertIsInstance(out, np.ndarray)
        np.testing.assert_array_equal(out, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
