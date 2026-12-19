# llama-server-monitor

Native Rust monitor and CLI for `llama.cpp`'s `llama-server` multi-model router (`/v1/models` and `/slots`).

## Features
- **Adaptive polling**: Fast polling (`0.25s`) during loading/active inference, moderate (`0.5s`) when models are warm-loaded, slow (`1.5s`) when idle, and backoff (`5.0s`) when unreachable.
- **Tier classification**: Classifies models into `ollama_util` (`--embeddings` / `--reranking` / decision models via `--tags decision` or `output_modalities: ["decisions"]`), `ollama_ram` (`-ngl 0` / `--n-gpu-layers 0`), `ollama_fast` (`<20B`), and `ollama_heavy` (`>=20B`).
- **Completion hold**: Tracks `local_done` state for a configurable timeout after a slot finishes processing.

## Build & CLI Usage

```bash
cargo build --release
./target/release/llama-server-monitor --once --json
./target/release/llama-server-monitor --watch --url http://127.0.0.1:8080
```

## Tests

```bash
cargo test
```
