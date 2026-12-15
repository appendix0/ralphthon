# SPDX-License-Identifier: Apache-2.0
"""Keep one OpenWAM prediction per observation and protect the fallback."""
import sys

import numpy as np
from skills.common import DOF, EXECUTED, hold, valid


class OpenWAM:
    """Keep the original targets available if an optional correction fails."""

    def __init__(self, client):
        self.client = client
        self.begin()

    def begin(self):
        self.attempted = False
        self.original = None
        self.instruction = None

    @property
    def calls(self):
        return getattr(self.client, "calls", None)

    def predict(self, images, state, prompt):
        if self.attempted:
            raise RuntimeError("Only one OpenWAM request is allowed per observation")
        self.attempted = True
        self.instruction = prompt
        raw = self.client.predict(images, state, prompt)
        if valid(raw):
            self.original = raw.copy()
        return raw

    def run(self, policy, images, state, prompt):
        """Validate the selected policy's output without requesting a second plan."""
        q = np.asarray(state, dtype=np.float64)
        if q.shape != (DOF,) or not np.isfinite(q).all():
            if policy is not None:
                policy.reset()
            raise ValueError("Expected 62 finite measured joint angles")

        self.begin()
        error = None
        try:
            targets = (policy or self).predict(images, state, prompt)
        except Exception as exc:
            if policy is None:
                raise
            policy.reset()
            error = type(exc).__name__
            print(f"{type(policy).__name__} failed ({error}), skipping correction", file=sys.stderr)
            if not self.attempted:
                targets = self.predict(images, state, prompt)
            elif self.original is not None:
                targets = self.original
            else:
                # Transport failed or produced unusable targets. Never send twice.
                targets = hold(q)

        raw = self.original
        if raw is None or not valid(targets) or targets.dtype != raw.dtype:
            if policy is not None:
                policy.reset()
            error = error or ("invalid_base" if raw is None else "invalid_edit")
            targets = hold(q) if raw is None else raw
        changed = (raw is not None and
                   not np.array_equal(raw[:EXECUTED], targets[:EXECUTED]))
        return targets, {"prompt": self.instruction, "edited": changed, "fallback": error}
