"""Exercise RAM-only idle reclaim and the model settings using synthetic service state."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from serve.config import build_parser, model_settings
from serve.engine.flags import flag_value
from serve.engine.mock import MockEngine
from serve.idle_cache import IdleCacheGuard
from serve.models.qwen4 import Qwen4, Qwen4Template
from serve.models.qwen4_desktop import DesktopService
from serve.tests.test_qwen4_encoder import Tok


SETTINGS = json.loads((Path(__file__).parent / "fixtures/qwen4_desktop_cache.json").read_text(encoding="utf-8"))


class IdleCache(unittest.TestCase):
    def setUp(self):
        tok = Tok()
        self.engine = MockEngine(tok, "", batch=3)
        self.engine.conversation = {"parked": 1, "bytes": 1024**3}
        self.engine.clear_cache = Mock(return_value={"ram_mib": 1024})
        self.service = DesktopService(self.engine, tok, Qwen4Template(), dialect=Qwen4(), cache_settings=SETTINGS)
        self.guard = self.service.idle_cache
        self.memory = Mock(return_value=(12288, 3000))
        self.incoming = Mock(return_value=False)

    def tick(self, now):
        return self.guard.check(self.service, now, self.memory, self.incoming)

    def test_release_and_cooldown(self):
        self.tick(0)
        self.tick(4)
        self.engine.clear_cache.assert_not_called()
        self.assertEqual(self.tick(5), {"ram_mib": 1024})
        self.tick(64)
        self.engine.clear_cache.assert_called_once_with(timeout=3)

    def test_timeout_does_not_repeat_command(self):
        self.engine.clear_cache.side_effect = TimeoutError
        self.tick(0)
        with self.assertRaises(TimeoutError):
            self.tick(5)
        self.tick(7)
        self.tick(15)
        self.engine.clear_cache.assert_called_once()

    def test_no_disk_cache_or_disabled_cache(self):
        for override in ({"conversation-cache-disk-mib": 1}, {"conversation-cache-dir": "disk"},
                         {"conversation-cache-mib": 0}, {"conversation-cache-min-commit-mib": 0}):
            self.guard = IdleCacheGuard({**SETTINGS, **override})
            self.tick(1)
            self.tick(7)
        self.guard = self.service.idle_cache
        self.engine.spawn = ("engine", ["--conversation-cache-disk-mib", "1"])
        self.tick(10)
        self.tick(16)
        self.engine.spawn = None
        self.engine.conversation["disk_files"] = 0
        self.tick(19)
        self.tick(25)
        self.engine.clear_cache.assert_not_called()

    def test_queued_running_and_incoming_reset_quiet_period(self):
        self.tick(0)
        self.service.status["queued"] = 1
        self.tick(6)
        self.service.status["queued"] = 0
        self.service.live_reqs["request"] = 1
        self.tick(10)
        self.tick(16)
        self.service.live_reqs.clear()
        self.incoming.return_value = True
        self.tick(20)
        self.tick(26)
        self.incoming.return_value = False
        self.tick(30)
        self.tick(34)
        self.engine.clear_cache.assert_not_called()
        self.tick(35)
        self.engine.clear_cache.assert_called_once()

    def test_check_again_after_memory_sample(self):
        self.tick(0)
        self.incoming.side_effect = [False, True]
        self.tick(5)
        self.engine.clear_cache.assert_not_called()

    def test_missing_transient_and_low_physical_memory(self):
        for now, sample in [(0, (None, 1)), (8, (0, 0)), (10, (8192, 1000)), (14, (8192, 8192)),
                            (16, (5120, 8192)), (20, (5120, 8192))]:
            self.memory.return_value = sample
            self.tick(now)
        self.engine.clear_cache.assert_not_called()
        self.tick(21)
        self.engine.clear_cache.assert_called_once()

    def test_empty_loading_sleep_and_shutdown(self):
        self.engine.conversation["bytes"] = 0
        self.tick(0)
        self.tick(6)
        self.engine.conversation["bytes"] = 1024**3
        self.service.loading = True
        self.tick(8)
        self.tick(14)
        self.service.loading = False
        self.engine.asleep = True
        self.tick(15)
        self.tick(22)
        self.engine.asleep = False
        self.service.stopping.set()
        self.tick(24)
        self.tick(30)
        self.engine.clear_cache.assert_not_called()
        self.memory.assert_not_called()

    def test_cache_fixture_parses_as_model_settings(self):
        with TemporaryDirectory() as folder:
            config = Path(folder) / "model.json"
            config.write_text(json.dumps({"version": 2, "models": [{"model": "test.basalt", **SETTINGS}]}),
                              encoding="utf-8")
            (args, _, words, _), = model_settings(build_parser(), ["--config", str(config)])
        for name in ("conversation-cache-mib", "conversation-cache-slots", "checkpoint-pool-mib",
                     "conversation-cache-min-commit-mib", "conversation-cache-max-process-mib"):
            self.assertEqual(flag_value(words, "--" + name), str(SETTINGS[name]))
        self.assertFalse(args.skipped)
