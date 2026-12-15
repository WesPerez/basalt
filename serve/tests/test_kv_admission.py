"""No device or engine process needed."""
import threading
import unittest

from serve.engine.process import ProcessEngine


class Capacity(unittest.TestCase):
    def setUp(self):
        self.e = e = ProcessEngine.__new__(ProcessEngine)
        e.slot_cv = threading.Condition()
        e.kv_pending, e.kv_active = [], {}
        e.info = {"elastic_kv_ceiling": 505460}
        e.gen = 1
        e.alive = lambda: True
        self.sent = []
        e._send = self.sent.append
        self.cancel = threading.Event()

    def enter(self, key, prompt):
        return self.e._kv_enter(key, prompt, 128000, self.cancel, {"handle": key, "gen": 1})

    def grant(self, gen):
        with self.assertRaises(StopIteration) as done:
            next(gen)
        self.assertTrue(done.exception.value)

    def test_triple(self):
        for i in range(3):
            self.grant(self.enter(i, 156000))
        self.assertEqual(len(self.e.kv_active), 3)
        self.assertFalse(self.sent)

    def test_large_waits(self):
        for i in range(2):
            self.grant(self.enter(i, 190000))
        pending = self.enter(2, 190000)
        self.assertIsNone(next(pending))
        self.assertEqual(self.sent, ["PFREE 2"])
        self.e._kv_leave(0)
        self.grant(pending)
        self.assertEqual(set(self.e.kv_active), {1, 2})
        self.assertEqual(self.e.kv_pending, [])

    def test_cancel_and_close(self):
        self.grant(self.enter(0, 260000))
        for i in (1, 2):
            pending = self.enter(i, 260000)
            self.assertIsNone(next(pending))
            if i == 1:
                pending.close()
            else:
                self.cancel.set()
                with self.assertRaises(StopIteration) as done:
                    next(pending)
                self.assertFalse(done.exception.value)
            self.assertFalse(self.e.kv_pending)
            self.assertEqual(set(self.e.kv_active), {0})
