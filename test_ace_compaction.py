"""CUDA context on fragmented shared memory: stdlib-only, no model, GPU or network."""
import os
import unittest
from unittest.mock import patch

import ace_step_server as server


class Torch:
    """`zeros` fails with each of `errors` in turn, then works."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.asked = 0

    def zeros(self, *_args, **_kwargs):
        self.asked += 1
        if self.errors:
            raise RuntimeError(self.errors.pop(0))


OOM = "CUDA error: out of memory"


class EnsureContextTests(unittest.TestCase):
    def ensure(self, torch, gib="12", touched=1 << 30):
        with patch.dict(os.environ, {"ACE_COMPACT_ON_OOM_GIB": gib}), \
                patch.object(server, "compact_memory", return_value=touched) as compact:
            try:
                server.ensure_cuda_context(torch)
            finally:
                self.compactions = [call.args[0] for call in compact.call_args_list]

    def test_a_context_that_comes_up_compacts_nothing(self):
        self.ensure(Torch())
        self.assertEqual(self.compactions, [])

    def test_out_of_memory_compacts_and_tries_again(self):
        torch = Torch(OOM, OOM)
        self.ensure(torch)
        self.assertEqual(self.compactions, [12 << 30] * 2)
        self.assertEqual(torch.asked, 3)

    def test_the_drivers_error_is_raised_when_compacting_does_not_help(self):
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.ensure(Torch(*[OOM] * 9))
        self.assertEqual(len(self.compactions), server.COMPACT_TRIES)
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.ensure(Torch(OOM), touched=0)  # no memory to spare: no second try
        self.assertEqual(len(self.compactions), 1)

    def test_never_for_another_error_or_when_not_asked_to(self):
        with self.assertRaisesRegex(RuntimeError, "no NVIDIA driver"):
            self.ensure(Torch("Found no NVIDIA driver"))
        self.assertEqual(self.compactions, [])
        for off in ("0", ""):
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                self.ensure(Torch(OOM), gib=off)
            self.assertEqual(self.compactions, [])


class CompactTests(unittest.TestCase):
    def test_it_leaves_the_reserve_and_touches_whole_pages(self):
        spare = 3 * server.HUGE_PAGE + 17
        with patch.object(server, "_mem_available_bytes", return_value=server.COMPACT_RESERVE_BYTES + spare):
            self.assertEqual(server.compact_memory(1 << 40), 3 * server.HUGE_PAGE)
            self.assertEqual(server.compact_memory(server.HUGE_PAGE), server.HUGE_PAGE)
        with patch.object(server, "_mem_available_bytes", return_value=server.COMPACT_RESERVE_BYTES):
            self.assertEqual(server.compact_memory(1 << 40), 0)


if __name__ == "__main__":
    unittest.main()
