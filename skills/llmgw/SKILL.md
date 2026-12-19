---
name: llmgw
description: Operate, configure, and troubleshoot Patrick's local-first Rust LLM inference gateway (llmgw) across red5 and Patrick's MegaMac, including routing, decision models, draining before GPU training/evals, and adding external cloud overflow (OpenRouter, OpenCode Go).
---

# llmgw — Local-First LLM Inference Gateway

`llmgw` is a single-binary Rust reverse-proxy gateway and CLI (`https://github.com/patleeman/llmgw`) running identically on **both `red5` and `Patrick's MegaMac`** at `http://127.0.0.1:4000/v1`.

Every local client (`pi`, BB Studio `Pi` threads, Claude Code, scripts) points at `http://127.0.0.1:4000/v1`. Each machine prefers its own local GPU/oMLX backend first and transparently overflows over Tailscale to the other machine (or optional cloud backends) when busy, drained, or down.

---

## Topology & Endpoints

| Machine | Gateway Listen | Tailnet Gateway (`/v1` only) | Local Backend | Backend Tailscale Endpoint | Service Unit |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`red5`** (Linux) | `127.0.0.1:4000` | `https://red5.tail5a01ec.ts.net:4000/v1` | `llama-server` (`127.0.0.1:8080/v1`) | `https://red5.tail5a01ec.ts.net:8080/v1` | `systemd --user`: `~/.config/systemd/user/llmgw.service` |
| **`MegaMac`** (macOS) | `127.0.0.1:4000` | *(optional via `llmgw tailscale on`)* | `oMLX` (`127.0.0.1:8100/v1`) | `https://patricks-megamac.tail5a01ec.ts.net:8100/v1` | `launchd`: `~/Library/LaunchAgents/com.patrick.llmgw.plist` |

- **Binary:** `~/.local/bin/llmgw` (both machines)
- **Config:** `~/.config/llmgw/config.toml` (both machines)
- **Source repo:** `/data/src/llmgw` (`red5`), `~/workingdir/src/llmgw` (`MegaMac`)
- **Pi / BB provider:** `llmgw` in `~/.pi/agent/models.json` on both machines (`llmgw/qwen4-35b-a3b`, `llmgw/decision`, plus OpenCode Go models)
- **BB Studio Smart Queue / Decisions:** wired to `http://127.0.0.1:4000/v1/systemone` (`jev-1.14`, fallback `pi/llmgw/decision`)

### Supported Pass-Through APIs
- `GET /v1/models` — merged list of currently routable models
- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming + non-streaming, preserves `chat_template_kwargs`, `preserve_thinking`, `reasoning_content`, `top_k`, `min_p`, tool calls)
- `POST /v1/messages` — Anthropic Messages pass-through
- `POST /v1/embeddings` — Embeddings pass-through
- `POST /v1/systemone` — OpenCode SystemOne decision-model pass-through (`jev-1.14`, `gemini-decision-2`, used by BB Studio Smart Queue / Decisions)
- `POST /v1/audio/transcriptions` — Multipart speech-to-text pass-through (`transcribe` → MegaMac oMLX `Qwen3-ASR-0.6B-8bit` primary, `red4-whisper` GTX 1050 Ti CUDA `whisper-large-v3-turbo` fallback on `100.69.111.53:8081`; 100% local, 0 CPU/VRAM on `red5`)
- `GET /healthz` — Liveness check
- Response headers added on every routed call: `x-llmgw-backend` and `x-llmgw-upstream-model`

---

## Day-to-Day CLI Commands

```bash
llmgw status              # Live table: status (UP/AWAY/DOWN/DRAINED), priority, in-flight, RTT, reqs
llmgw status --json       # Machine-readable status JSON
llmgw stats               # Aggregate stats (24h default): local vs cloud %, tokens, p50/p95 latency, by backend/model/protocol
llmgw stats -w 7d --json  # Custom window (1h, 24h, 7d, 30d, all) or JSON output (persisted in ~/.local/state/llmgw/events.jsonl)
llmgw models              # List currently routable model IDs
llmgw drain red5          # Shift traffic off red5 before taste-bench / training (zero errors)
llmgw undrain red5        # Re-enable red5 when GPU is free
llmgw reload              # Hot-reload ~/.config/llmgw/config.toml without dropping active streams
llmgw tailscale on        # Expose /v1 tailnet-only via Tailscale Serve (:4000); keeps /admin loopback-only
llmgw tailscale off       # Stop exposing /v1 on the tailnet
llmgw tailscale status    # Show current tailscale serve status
```

### Always Drain Before Exclusive GPU Jobs on `red5`
Before stopping `llama-qwen4.service` for `taste-bench` or LoRA training:
```bash
llmgw drain red5
# ... run training / eval ...
llmgw undrain red5
```
Traffic automatically shifts to `megamac` (if online on LAN) or any configured cloud overflow.

---

## How Routing Works
1. **Active health probe (every 10s):** Polls `{base_url}/models` for backends with `health_check = true`.
2. **LAN-latency gate (`max_rtt_ms = 250`):** If a remote Tailscale node exceeds `max_rtt_ms`, it is marked `AWAY` and excluded — so taking MegaMac offline or onto hotel Wi-Fi never stalls `red5`.
3. **KV-cache sticky affinity:** Hashes `(model, system prompt prefix, first user message)` via `blake3` (15-min TTL) so multi-turn sessions stay warm on the same node when it has capacity.
4. **Primary + Overflow:** Picks the lowest `priority` node with `in_flight < max_concurrent`. Concurrent requests spill to the next priority tier.
5. **Pre-stream failover:** If a backend refuses connection or returns `502`/`503`/`504` before streaming begins, `llmgw` trips a 30s passive circuit breaker and retries the next healthy backend transparently.

---

## Adding Models, Decision Aliases, Multi-GPU Backends & Cloud Overflow

Edit `~/.config/llmgw/config.toml` and run `llmgw reload`.

### 1. Decision / Fast Local Alias (Non-Thinking)
```toml
[models."decision"]
routes = [
  { backend = "red5-cuda", upstream_model = "qwen4-9b", default_extra_body = { chat_template_kwargs = { enable_thinking = false }, temperature = 0.2 } },
  { backend = "red5",      upstream_model = "qwen4-35b-a3b", default_extra_body = { chat_template_kwargs = { enable_thinking = false }, temperature = 0.2 } },
  { backend = "megamac",   upstream_model = "qwen4-35b-a3b", default_extra_body = { chat_template_kwargs = { enable_thinking = false }, temperature = 0.2 } },
]
```
`default_extra_body` only fills keys the caller omitted, so caller overrides always win.

### 2. Multi-GPU `red5` (e.g., 2× R9700 ROCm + 3090 Ti CUDA via OCuLink)
Add a second local backend entry pointing to the second server port:
```toml
[backends.red5-cuda]
base_url = "http://127.0.0.1:8081/v1"
priority = 1
max_concurrent = 4
first_byte_timeout_secs = 20
```

### 3. External Cloud Overflow (OpenCode Go & OpenRouter)
`opencode-go` and `opencode-go-anthropic` are already configured on both `red5` and `MegaMac` using `OPENCODE_GO_API_KEY` from `~/.config/agent-keys/.env` (mode `0600`, synced from `~/.local/share/opencode/auth.json`).

OpenCode Go requires a descriptive `User-Agent` (set automatically to `llmgw/<version>`) and a stable per-conversation `x-opencode-session` header (`session_header = "x-opencode-session"` forwards incoming client session headers or `llmgw`'s stable conversation sticky key):

```toml
[backends.opencode-go]
base_url = "https://opencode.ai/inference/go/openai/v1"
api_key_env = "OPENCODE_GO_API_KEY"
session_header = "x-opencode-session"
priority = 90
health_check = false          # passive circuit breaker only, no polling
max_concurrent = 16
first_byte_timeout_secs = 60

[backends.opencode-go-anthropic]
base_url = "https://opencode.ai/inference/go/anthropic/v1"
api_key_env = "OPENCODE_GO_API_KEY"
auth_header = "x-api-key"
auth_prefix = ""
session_header = "x-opencode-session"
priority = 90
health_check = false
max_concurrent = 16
first_byte_timeout_secs = 60

[backends.opencode-go-systemone]
base_url = "https://opencode.ai/inference/go/systemone/v1"
api_key_env = "OPENCODE_GO_API_KEY"
priority = 90
health_check = false
max_concurrent = 16
first_byte_timeout_secs = 10

# Optional OpenRouter overflow (add OPENROUTER_API_KEY to ~/.config/agent-keys/.env)
# [backends.openrouter]
# base_url = "https://openrouter.ai/api/v1"
# api_key_env = "OPENROUTER_API_KEY"
# priority = 100
# health_check = false
# max_concurrent = 16
# extra_headers = { "HTTP-Referer" = "https://github.com/patleeman/llmgw", "X-Title" = "llmgw" }
```
Lock to strictly local-only at any time with `llmgw drain opencode-go`.

---

## Service Management & Updates

### `red5` (Linux / systemd)
```bash
systemctl --user status llmgw.service
journalctl --user -u llmgw.service -n 50 --no-pager
systemctl --user restart llmgw.service
```

### `MegaMac` (macOS / launchd)
```bash
launchctl print gui/$(id -u)/com.patrick.llmgw
tail -n 50 ~/.llmgw/logs/stderr.log
launchctl kickstart -k gui/$(id -u)/com.patrick.llmgw
```

### Rebuilding After Code Changes
```bash
cd /data/src/llmgw   # or ~/workingdir/src/llmgw on MegaMac
git pull && cargo build --release
install -m 755 target/release/llmgw ~/.local/bin/llmgw.new && mv -f ~/.local/bin/llmgw.new ~/.local/bin/llmgw
# then restart systemd (red5) or launchctl kickstart (MegaMac)
```

---

## Model Tier Policy (Static Role Split — No Mid-Thread Routing)

Never auto-route or switch models mid-thread (it breaks 90%+ KV prompt caching). Pick the tier **once** at thread/automation/worker creation using `llmgw` role aliases rather than concrete model IDs:

| Role / Surface | Default Model | Underlying Local Model | Use For |
| --- | --- | --- | --- |
| **Chief of Staff (`bot_main`) workers** | `pi / llmgw/worker` (`medium`) | `qwen4-35b-a3b` | Routine ops, file edits, scraping, brief assembly, quick lookups (`60+ tok/s`). |
| **Kepler (`bot_kbspv4d1sx`) workers** | `pi / llmgw/smart` (`medium`) | `muse-glimmer-1.5` | Research coding, eval harnesses, dataset audits, ablations (5/5 on real commits, 0 tool errors, concise traces). |
| **Scheduled automations** | `pi / llmgw/smart` (`medium`) | `muse-glimmer-1.5` | Daily reports, monitors, deal radar, recurring summaries. |
| **Background plumbing** | `llmgw/decision`, `llmgw/transcribe`, `local-gateway` | `qwen4-35b-a3b`, `Qwen3-ASR` / `red4-whisper` | Titles, commit messages, dictation, Smart Queue fallback. |
| **Main / high-judgment / multi-repo** | Cloud frontier (`antigravity / gemini-4-neon`, `codex`, `claude`) | Cloud | Chief of Staff Main, Kepler Main, ambiguous strategy, external emails, complex multi-repo architecture. |

### Rules
1. Always reference role aliases (`llmgw/worker`, `llmgw/smart`, `llmgw/decision`, `llmgw/transcribe`) in automations, bot configs, and scripts so swapping models later is a 1-line edit in `~/.config/llmgw/config.toml` + `llmgw reload`.
2. Concrete model names (`llmgw/qwen4-35b-a3b`, `llmgw/muse-glimmer-1.5`) stay routable strictly for head-to-head A/B evals (`pi-model-packs/evals/{worker,orchestrator,neon-replay}-bench.ts`).
3. Escalation from `llmgw/smart` to cloud frontier is manual only — start scoped repo threads local, escalate only if a thread hits a wall.
