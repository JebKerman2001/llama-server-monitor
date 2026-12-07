"""Live llama-server /v1/models + /slots poller with adaptive polling intervals."""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass

import requests

log = logging.getLogger(__name__)


@dataclass(slots=True)
class LlamaServerConfig:
    enabled: bool = True
    url: str = "http://127.0.0.1:8080"
    poll_active_sec: float = 0.25
    poll_loaded_sec: float = 0.5
    poll_idle_sec: float = 1.5
    poll_unreachable_sec: float = 5.0


def _has_ngl_zero(args: list | None) -> bool:
    """Return True if llama-server args explicitly disable GPU offload (-ngl 0)."""
    if not isinstance(args, list):
        return False
    i = 0
    while i < len(args):
        arg = str(args[i]).strip()
        if arg in ("-ngl", "--n-gpu-layers") and i + 1 < len(args):
            if str(args[i + 1]).strip() == "0":
                return True
            i += 2
            continue
        if arg.startswith("--n-gpu-layers=") and arg.split("=", 1)[1].strip() == "0":
            return True
        i += 1
    return False


def classify_model_tier(model_id: str, n_params_b: float = 0.0, args: list | None = None) -> str:
    """Classify a llama-server model into ollama_ram / ollama_fast / ollama_heavy."""
    if _has_ngl_zero(args):
        return "ollama_ram"
    if n_params_b >= 20.0:
        return "ollama_heavy"
    if n_params_b > 0.0:
        return "ollama_fast"
    match = re.search(r"(?:^|[:\-_])(\d+(?:\.\d+)?)b(?=$|[:\-_])", model_id, re.IGNORECASE)
    if match and float(match.group(1)) >= 20.0:
        return "ollama_heavy"
    return "ollama_fast"


class LlamaServerMonitor(threading.Thread):
    """Background daemon polling llama-server router /v1/models and /slots."""

    def __init__(
        self,
        cfg: LlamaServerConfig | None = None,
        notification_timeout_sec: int = 15,
    ):
        super().__init__(daemon=True, name="llama-server-monitor")
        self._cfg = cfg or LlamaServerConfig()
        self._notification_timeout_sec = notification_timeout_sec
        self._session = requests.Session()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._reachable = False
        self._snapshot: dict[str, str] = {}
        self._active_slots: dict[str, str] = {}
        self._done_slots: dict[str, float] = {}
        self._next_wait_sec = self._cfg.poll_idle_sec

    @property
    def server_url(self) -> str:
        raw_host = self._cfg.url.strip().rstrip("/")
        return raw_host if "://" in raw_host else f"http://{raw_host}"

    def update_config(self, cfg: LlamaServerConfig, notification_timeout_sec: int) -> None:
        self._cfg = cfg
        self._notification_timeout_sec = notification_timeout_sec

    @staticmethod
    def _has_ngl_zero(args: list | None) -> bool:
        return _has_ngl_zero(args)

    @classmethod
    def classify_model_tier(cls, model_id: str, n_params_b: float, args: list | None) -> str:
        return classify_model_tier(model_id, n_params_b, args)

    def select_poll_interval(self, reachable: bool, has_loaded: bool) -> float:
        """Choose adaptive poll delay based on server reachability and activity."""
        if not reachable:
            return self._cfg.poll_unreachable_sec
        if self._active_slots or self._done_slots:
            return self._cfg.poll_active_sec
        if has_loaded:
            return self._cfg.poll_loaded_sec
        return self._cfg.poll_idle_sec

    def _poll_once(self, now_tick: float | None = None) -> float:
        tick = time.monotonic() if now_tick is None else now_tick
        reachable = False
        models_data: list[dict] = []
        base_url = self.server_url

        try:
            resp = self._session.get(f"{base_url}/v1/models", timeout=0.25)
            if resp.status_code == 200:
                reachable = True
                data = resp.json()
                if isinstance(data, dict) and isinstance(data.get("data"), list):
                    models_data = [m for m in data["data"] if isinstance(m, dict)]
        except Exception:
            reachable = False

        loaded_models: list[tuple[str, str]] = []
        if reachable:
            active_model_ids: set[str] = set()

            for entry in models_data:
                model_id = str(entry.get("id") or "").strip()
                if not model_id:
                    continue
                status = entry.get("status") if isinstance(entry.get("status"), dict) else {}
                status_val = str(status.get("value") or "").strip().lower()
                args = status.get("args") if isinstance(status.get("args"), list) else []
                meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
                n_params_b = float(meta.get("n_params") or 0.0) / 1e9
                tier = self.classify_model_tier(model_id, n_params_b, args)

                if status_val == "loading":
                    active_model_ids.add(model_id)
                    load_key = f"llama:{model_id}:0"
                    self._active_slots[load_key] = tier
                    self._done_slots.pop(load_key, None)
                elif status_val == "loaded":
                    active_model_ids.add(model_id)
                    loaded_models.append((model_id, tier))

            for slot_key in [k for k in self._active_slots]:
                parts = slot_key.split(":", 2)
                if len(parts) >= 2 and parts[0] == "llama" and parts[1] not in active_model_ids:
                    self._active_slots.pop(slot_key, None)
                    self._done_slots[slot_key] = tick

            for model_id, tier in loaded_models:
                try:
                    s_resp = self._session.get(
                        f"{base_url}/slots",
                        params={"model": model_id},
                        timeout=0.25,
                    )
                    if s_resp.status_code == 503:
                        load_key = f"llama:{model_id}:0"
                        self._active_slots[load_key] = tier
                        self._done_slots.pop(load_key, None)
                        continue
                    if s_resp.status_code == 200:
                        slots = s_resp.json()
                        if isinstance(slots, list):
                            for s in slots:
                                if not isinstance(s, dict):
                                    continue
                                slot_id = s.get("id")
                                if slot_id is None:
                                    continue
                                slot_key = f"llama:{model_id}:{slot_id}"
                                if s.get("is_processing"):
                                    self._active_slots[slot_key] = tier
                                    self._done_slots.pop(slot_key, None)
                                elif slot_key in self._active_slots:
                                    self._active_slots.pop(slot_key, None)
                                    self._done_slots[slot_key] = tick
                except Exception as exc:
                    log.debug("Failed polling slots for %s: %s", model_id, exc)

        for done_key in [
            k for k, ts in self._done_slots.items()
            if (tick - ts) > self._notification_timeout_sec
        ]:
            self._done_slots.pop(done_key, None)

        snap: dict[str, str] = {k: "local_done" for k in self._done_slots}
        snap.update(self._active_slots)
        with self._lock:
            self._reachable = reachable
            self._snapshot = snap

        self._next_wait_sec = self.select_poll_interval(reachable, bool(loaded_models))
        return self._next_wait_sec

    def run(self) -> None:
        while not self._stop_event.is_set():
            wait_sec = self._cfg.poll_idle_sec
            try:
                wait_sec = self._poll_once()
            except Exception as exc:
                log.debug("LlamaServerMonitor poll error: %s", exc)
            self._stop_event.wait(wait_sec)

    def get_snapshot(self) -> tuple[bool, dict[str, str]]:
        with self._lock:
            return self._reachable, dict(self._snapshot)

    def stop(self) -> None:
        self._stop_event.set()
