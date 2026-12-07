"""Tests for llama_server_monitor."""

import unittest
from unittest import mock

from llama_server_monitor import LlamaServerConfig, LlamaServerMonitor, classify_model_tier


class _FakeResponse:
    def __init__(self, status_code: int, payload=None):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class LlamaServerMonitorTests(unittest.TestCase):
    def test_classify_model_tier(self):
        self.assertEqual(classify_model_tier("qwen3.5-9b", 9.0, ["-ngl", "0"]), "ollama_ram")
        self.assertEqual(classify_model_tier("qwen3.5-9b", 9.0, ["--n-gpu-layers=0"]), "ollama_ram")
        self.assertEqual(classify_model_tier("qwen3.8-27b", 27.0, []), "ollama_heavy")
        self.assertEqual(classify_model_tier("gemma4-12b", 12.0, []), "ollama_fast")
        self.assertEqual(classify_model_tier("custom-32b", 0.0, []), "ollama_heavy")

    def test_adaptive_polling_and_slot_lifecycle(self):
        cfg = LlamaServerConfig(
            poll_active_sec=0.25,
            poll_loaded_sec=0.5,
            poll_idle_sec=1.5,
            poll_unreachable_sec=5.0,
        )
        mon = LlamaServerMonitor(cfg, notification_timeout_sec=15)

        with mock.patch.object(mon._session, "get", side_effect=OSError("down")):
            self.assertEqual(mon._poll_once(now_tick=10.0), 5.0)

        models_idle = _FakeResponse(200, {"data": [{"id": "qwen3.5-4b", "status": {"value": "unloaded"}}]})
        with mock.patch.object(mon._session, "get", return_value=models_idle):
            self.assertEqual(mon._poll_once(now_tick=11.0), 1.5)

        models_loaded = _FakeResponse(
            200,
            {"data": [{"id": "qwen3.8-27b", "status": {"value": "loaded"}, "meta": {"n_params": 27e9}}]},
        )
        slots_busy = _FakeResponse(200, [{"id": 0, "is_processing": True}])
        with mock.patch.object(mon._session, "get", side_effect=[models_loaded, slots_busy]):
            self.assertEqual(mon._poll_once(now_tick=12.0), 0.25)
        reachable, snap = mon.get_snapshot()
        self.assertTrue(reachable)
        self.assertEqual(snap, {"llama:qwen3.8-27b:0": "ollama_heavy"})

        slots_idle = _FakeResponse(200, [{"id": 0, "is_processing": False}])
        with mock.patch.object(mon._session, "get", side_effect=[models_loaded, slots_idle]):
            mon._poll_once(now_tick=13.0)
        _, snap = mon.get_snapshot()
        self.assertEqual(snap, {"llama:qwen3.8-27b:0": "local_done"})

        with mock.patch.object(mon._session, "get", side_effect=[models_loaded, slots_idle]):
            self.assertEqual(mon._poll_once(now_tick=30.0), 0.5)
        _, snap = mon.get_snapshot()
        self.assertEqual(snap, {})


if __name__ == "__main__":
    unittest.main()
