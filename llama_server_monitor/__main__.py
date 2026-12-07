"""Entrypoint for `python -m llama_server_monitor`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
