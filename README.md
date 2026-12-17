# llmgw

Lightweight, single-binary Rust local-first LLM inference gateway and CLI.

Built for homelab + laptop Tailscale setups (e.g. an always-on Linux GPU box + an Apple Silicon Mac) with optional cloud overflow (OpenRouter, OpenCode Go, etc.).

## Features
- **Zero-translation pass-through** for `/v1/chat/completions`, `/v1/messages`, and `/v1/embeddings` (preserves SSE streaming, `chat_template_kwargs`, `preserve_thinking`, `reasoning_content`, `top_k`, `min_p`, and tool calls).
- **LAN-latency gating (`max_rtt_ms`)** so remote/asleep/coffee-shop Tailscale nodes are automatically excluded without breaking local traffic.
- **Primary + overflow + KV-cache stickiness** (`blake3` hash of model + system prefix + first user message) so multi-turn threads stay warm on one node while concurrent turns spill to the second node.
- **Decision / role aliases** (e.g. `model = "decision"`) with per-route `upstream_model` rewriting and `default_extra_body` merging (e.g. `enable_thinking = false` for instant structured decisions).
- **External / cloud overflow** via `api_key_env` (reads process env or `~/.config/agent-keys/.env`) + passive circuit breaker (`health_check = false`).
- **Live CLI management:** `llmgw status`, `llmgw models`, `llmgw drain <node>`, `llmgw undrain <node>`, `llmgw reload`.

## Quick Start

```bash
cargo build --release
cp target/release/llmgw ~/.local/bin/llmgw
mkdir -p ~/.config/llmgw
cp examples/red5.toml ~/.config/llmgw/config.toml
llmgw serve
```

In another terminal:
```bash
llmgw status
llmgw models
llmgw drain red5    # cleanly shift traffic to overflow nodes before training/evals
llmgw undrain red5
```
