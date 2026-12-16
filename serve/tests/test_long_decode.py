"""Long decode admission with a synthetic clock and the batch pipe fixture."""
import os
import threading
import unittest
from pathlib import Path
from unittest import mock

from serve.engine.process import ProcessEngine
from serve.engine.slots import AdmissionQueue, LongDecode
from serve.tests import test_parallel


class Windows(unittest.TestCase):
    def setUp(self):
        self.clock = 0
        self.t = LongDecode()

    def batch(self, width, tokens, size=150000, ticks=16):
        for key in range(3):
            self.t.leave(key)
        for key in range(width):
            self.t.arm(key, size)
            self.t.observe(key, 1, self.clock)
        for _ in range(ticks):
            self.clock += 0.25
            for key in reversed(range(width)):
                self.t.observe(key, tokens, self.clock)

    def test_consistently_slower_triples(self):
        self.batch(3, 8)
        self.batch(2, 24)
        self.assertTrue(self.t.delay(149000, self.clock))
        self.assertFalse(self.t.delay(75000, self.clock))
        self.assertFalse(self.t.delay(255000, self.clock))
        self.assertFalse(self.t.delay(150000, self.clock + 1))
        self.assertEqual(self.t.status(self.clock + 121)["recent_decode_tps"], {"2": [], "3": []})

    def test_one_bad_window_or_incomparable_context_is_insufficient(self):
        self.batch(3, 9, ticks=8)
        self.batch(2, 28)
        self.assertFalse(self.t.delay(150000, self.clock))
        self.batch(3, 9, size=235000)
        self.batch(2, 28)
        self.assertFalse(self.t.delay(150000, self.clock))

    def test_healthy_or_noisy_triples_do_not_wait(self):
        self.batch(3, 18)
        self.batch(3, 6, ticks=8)
        self.batch(2, 24)
        self.assertFalse(self.t.delay(150000, self.clock))
        self.batch(3, 17)
        self.assertFalse(self.t.delay(150000, self.clock))
        self.t.leave(2)
        self.t.observe(0, 1, self.clock)
        self.assertFalse(self.t.delay(150000, self.clock))

    def test_short_member_or_stall_excludes_window(self):
        self.batch(2, 24, size=5000)
        self.batch(2, 24, ticks=7)
        self.t.observe(0, 300, self.clock + 1)
        self.t.observe(1, 300, self.clock + 1)
        self.assertFalse(self.t.samples[2])
        self.t.arm(2, 120000)
        for tick in range(12):
            for k in (0, 1):
                self.t.observe(k, 32, self.clock + 2 + tick / 4)
        self.assertFalse(self.t.samples[2])
        self.t.leave(2)
        self.t.leave(1)
        self.t.observe(1, 32, self.clock + 6)
        self.assertEqual(list(self.t.active), [0])

    def test_each_member_must_make_progress(self):
        self.batch(2, 1, ticks=8)
        self.assertFalse(self.t.samples[2])
        self.batch(2, 16, ticks=8)
        self.assertEqual(len(self.t.samples[2]), 1)


class Admission(unittest.TestCase):
    def setUp(self):
        self.e = e = ProcessEngine.__new__(ProcessEngine)
        e.slot_cv = threading.Condition()
        e.admission = AdmissionQueue()
        e.waiting, e.gen = 0, 1
        e.alive = lambda: True
        e._send = mock.Mock()
        self.t = e.long_decode = LongDecode()
        self.t.delay = mock.Mock(return_value=True)
        self.held = {"handle": 12, "gen": 1}
        self.stop = threading.Event()
        self.g = e._wait_long(self.t, 160000, self.stop, self.held)

    def begin(self):
        self.assertIsNone(next(self.g))
        self.e._send.assert_called_once_with("PFREE 12")
        self.assertIsNone(self.held["handle"])
        self.assertEqual(self.e.queue_depth(), 1)
        self.assertEqual(self.e.decode_status()["long_decode"]["waiting"], 1)

    def finish(self, allowed):
        with self.assertRaises(StopIteration) as done:
            next(self.g)
        self.assertEqual(done.exception.value, allowed)
        self.assertEqual(self.e.queue_depth(), 0)
        self.assertEqual(self.t.waiting, 0)

    def test_cancel(self):
        self.begin()
        self.stop.set()
        self.finish(False)

    def test_close(self):
        self.begin()
        self.g.close()
        self.assertEqual(self.e.queue_depth(), 0)

    def test_replacement_discards_samples(self):
        self.begin()
        self.e.gen += 1
        self.e.long_decode = LongDecode()
        self.finish(True)
        self.assertEqual(self.e.decode_status()["long_decode"]["delayed"], 0)

    def test_maximum_wait(self):
        with mock.patch("serve.engine.process.time.monotonic", return_value=10) as clock:
            self.begin()
            clock.return_value += self.t.MAX_DELAY
            self.finish(True)

    def test_engine_death_while_freeing_prompt_does_not_leak_waiter(self):
        self.e._send.side_effect = RuntimeError("engine died")
        with self.assertRaisesRegex(RuntimeError, "engine died"):
            next(self.g)
        self.assertEqual(self.t.waiting, 0)
        self.assertEqual(self.e.queue_depth(), 0)
        self.assertIsNone(self.held["handle"])

    def test_already_released_prompt_is_not_freed_again(self):
        self.held["handle"] = None
        self.assertIsNone(next(self.g))
        self.e._send.assert_not_called()
        self.stop.set()
        self.finish(False)

    def test_recovery(self):
        self.begin()
        self.t.delay.return_value = False
        self.finish(True)


class Pipe(unittest.TestCase):
    start = test_parallel.ParallelService.start
    tearDown = test_parallel.ParallelService.tearDown
    chat = test_parallel.ParallelService.chat
    get = test_parallel.ParallelService.get

    def test_released_prompt_is_reacquired_and_freed(self):
        with mock.patch.dict(os.environ, BASALT_KV_ADMISSION="1"), mock.patch(
                "serve.engine.process.flag_value", side_effect=lambda args, key: {
                    "--kv-resident": "20480", "--max-running": "3"}.get(key)):
            self.start(3, continuous=True, multi=3)
        t = self.engine.long_decode
        t.MIN_PROMPT = 1
        with mock.patch.object(t, "delay", side_effect=[True, False]):
            self.assertEqual(self.chat("hello")["choices"][0]["message"]["content"], "ok, done.")
        status = self.get("/v1/status")["concurrency"]["long_decode"]
        self.assertEqual((status["delayed"], status["waiting"]), (1, 0))
        self.assertEqual((t.prompts, t.active), ({}, {}))
        self.assertEqual(Path(str(self.log) + ".free").read_text().split(), ["PFREE"] * 2)
        t.MIN_PROMPT = LongDecode.MIN_PROMPT
        with mock.patch.object(t, "delay", side_effect=AssertionError):
            self.assertEqual(self.chat("short")["choices"][0]["message"]["content"], "ok, done.")
