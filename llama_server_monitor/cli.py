"""CLI for llama-server-monitor."""

from __future__ import annotations

import argparse
import json
import os
import time

from .monitor import LlamaServerConfig, LlamaServerMonitor


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llama-server-monitor",
        description="Poll llama-server /v1/models and /slots with tier classification.",
    )
    parser.add_argument(
        "--url",
        default=os.environ.get("LLAMA_SERVER_URL", "http://127.0.0.1:8080"),
        help="llama-server base URL (default: http://127.0.0.1:8080).",
    )
    parser.add_argument("--once", action="store_true", help="Poll once and exit.")
    parser.add_argument("--watch", action="store_true", help="Continuously print slot changes.")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    args = parser.parse_args(argv)

    mon = LlamaServerMonitor(LlamaServerConfig(url=args.url))

    if args.watch and not args.once:
        last = None
        try:
            while True:
                wait_sec = mon._poll_once()
                reachable, snap = mon.get_snapshot()
                cur = (reachable, snap)
                if cur != last:
                    if args.json:
                        print(json.dumps({"reachable": reachable, "slots": snap}), flush=True)
                    else:
                        print(f"reachable={reachable} slots={snap}", flush=True)
                    last = cur
                time.sleep(wait_sec)
        except KeyboardInterrupt:
            return 0

    mon._poll_once()
    reachable, snap = mon.get_snapshot()
    if args.json:
        print(json.dumps({"reachable": reachable, "slots": snap}))
    else:
        print(f"reachable={reachable} slots={snap}")
    return 0 if reachable else 1
