"""Idle unload (Dec 6 2026): stdlib-only, no model, GPU or network."""
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ace_step_server as server


class IdleUnloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.unloads = []
        self.runtime = SimpleNamespace(output_dir=Path(self.directory.name), _model_id="synthetic", engine="v15",
                                       dtype="float32", checkpoint_dir="synthetic", last_used_at=0.0, _pipe="pipe",
                                       unload=self._unload)

    def _unload(self):
        self.unloads.append(True)
        loaded = self.runtime._pipe is not None
        self.runtime._pipe = None
        return loaded

    def tearDown(self):
        self.state.receipts.close()
        self.directory.cleanup()

    def make(self, idle="600"):
        with patch.object(threading.Thread, "start"), \
                patch.dict(os.environ, {"ACE_WATCHDOG": "0", "ACE_IDLE_UNLOAD_S": idle}):
            self.state = server.AppState(self.runtime)
        return self.state

    def test_unloads_only_after_the_idle_time_with_nothing_pending(self):
        state = self.make()
        now = state._started_at
        self.runtime.last_used_at = now
        with patch.object(server.time, "time", return_value=now + 599):
            self.assertFalse(state.unload_if_idle())
        with patch.object(server.time, "time", return_value=now + 601):
            self.assertTrue(state.unload_if_idle())
            self.assertFalse(state.unload_if_idle())  # nothing loaded any more
        self.assertTrue(state.idle_unloaded)

    def test_recent_model_use_or_pending_work_keeps_the_model(self):
        state = self.make()
        now = state._started_at
        self.runtime.last_used_at = now + 500  # an embed asked for a model lately
        with patch.object(server.time, "time", return_value=now + 700):
            self.assertFalse(state.unload_if_idle())
        state.enqueue({"prompt": "fixture", "seed": 0})
        self.runtime.last_used_at = 0.0
        with patch.object(server.time, "time", return_value=now + 10_000):
            self.assertFalse(state.unload_if_idle())
        self.assertEqual(self.unloads, [])

    def test_zero_never_unloads(self):
        state = self.make("0")
        with patch.object(server.time, "time", return_value=state._started_at + 10**6):
            self.assertFalse(state.unload_if_idle())


if __name__ == "__main__":
    unittest.main()
