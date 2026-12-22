# Architecture

How kestrel is built: the layers, the modules, the data flow, and the
constraints that shaped them. For the data structures themselves see
[data-model](data-model.md); for provider-by-provider behavior see
[providers](providers.md).

## One-paragraph overview

Kestrel is a single static-friendly Rust binary that answers two questions
about every local AI model on one machine — *what's on disk?* and *what's
loaded right now?* — without a daemon, without loading weights, and without
network access. Twelve provider adapters normalize runtimes as different as
Ollama and raw GGUF folders into one schema; a reconciliation engine merges
disk truth with runtime truth; a fit calculator predicts whether a model will
fit in VRAM before you load it; and every command speaks table, JSON, JSONL,
CSV, and single-line compact output with deterministic exit codes.

## The five layers

```text
┌──────────────────────────────────────────────────────────────────────┐
│  Interfaces: CLI · TUI (kestrel top) · --compact status bars ·       │
│              optional daemon (SQLite history) and proxy (router)     │
├──────────────────────────────────────────────────────────────────────┤
│  Core engine: reconcile · storage dedupe · fit calculator ·  exit-   │
│  code-mapped errors · snapshot assembly                              │
├──────────────────┬────────────────────────┬──────────────────────────┤
│  Runtime probes  │  Disk scanners         │  Hardware telemetry      │
│  (HTTP + /proc)  │  (zero-load headers)   │  (NVML, sysinfo, /proc)  │
├──────────────────┴────────────────────────┴──────────────────────────┤
│  Opt-in stores: SQLite ring buffer (daemon) · proxy telemetry DB     │
└──────────────────────────────────────────────────────────────────────┘
```

The rule the layers enforce: **probes never mutate**. Discovery, parsing, and
telemetry are read-only; all state changes live in `ops/` and require explicit
user action (with `--yes` in non-interactive shells for destructive ones).

## Module map (actual layout)

Every file below exists in `src/` today. The one-line header comment at the
top of each file mirrors this table.

| Module | Purpose |
|---|---|
| `main.rs` | Entrypoint, clap dispatch, deterministic exit codes |
| `cli.rs` | Full command tree, flags, global output options |
| `config.rs` | TOML config, XDG paths, `TuiPrefs` (tui.toml), profiles |
| `model.rs` | Canonical schemas (`Provider`, `ModelAsset`, `LoadedInstance`, `Snapshot`) |
| `error.rs` | Typed errors → exit codes 0–5 |
| `reconcile.rs` | Links `LoadedInstance` ↔ `ModelAsset` across ranked match tiers |
| `lib.rs` | Library root — everything is `use kestrel::…` from the thin binary |
| `parsers/gguf.rs` | Zero-load GGUF binary header parser (metadata KV, params, ctx) |
| `parsers/safetensors.rs` | Zero-load safetensors JSON header + `config.json` quant detection |
| `parsers/companions.rs` | mmproj projectors, LoRA adapters, tokenizer files, split shards |
| `providers/ollama.rs` | Ollama adapter (`/api/tags`, `/api/ps`, `/api/show`, control verbs) |
| `providers/lmstudio.rs` | LM Studio adapter (native v1 → v0 fallback) |
| `providers/llama_cpp.rs` | llama.cpp adapter (`/health`, `/props`, `/slots`, `/proc` discovery) |
| `providers/vllm.rs` | vLLM adapter (OpenAI dialect, Prometheus metrics) |
| `providers/sglang.rs` | SGLang adapter (`/ready`, `/metrics`) |
| `providers/hf_cache.rs` | Hugging Face cache (env-precedence resolver, symlink/Xet handling) |
| `providers/localai.rs` | LocalAI adapter |
| `providers/jan.rs` | Jan adapter |
| `providers/gpt4all.rs` | GPT4All adapter |
| `providers/raw_dir.rs` | Loose-weights directory scanner |
| `providers/custom.rs` | Declarative TOML + executable plugin adapters |
| `providers/discover.rs` | Process/listening-socket scanner for non-default ports |
| `providers/mod.rs` | `ProviderAdapter` trait + registry assembly |
| `hw/mod.rs` | Hardware collector trait + platform dispatch + gauge data |
| `hw/linux.rs` | NVML (runtime-loaded), `/proc` PID attribution, disks |
| `hw/macos.rs` | Unified memory, sysctl/vm_stat |
| `hw/windows.rs` | NVML + RAM stubs (compile-safe) |
| `hw/fit.rs` | Pre-load VRAM/RAM + KV-cache fit calculator |
| `ops/lifecycle.rs` | load/unload/free/pull, llama.cpp spawn, TTL parsing |
| `ops/storage.rs` | Disk breakdown, 2-stage BLAKE3 dedupe, safe `rm`, hardlinks |
| `ops/bench.rs` | TTFT/tok/s suite, saved baselines |
| `ops/doctor.rs` | Health + security audit, provider ping matrix |
| `ops/logs.rs` | Unified log tailing, OOM/CUDA/error classification |
| `ops/snippet.rs` | env/curl/Python snippets from live endpoints |
| `ops/hub.rs` | ollama.com + Hugging Face catalogs, For-You suggestions |
| `ops/service.rs` | systemd control (sudo via stdin, never logged) |
| `ui/mod.rs` | TUI event loop, input thread, mouse, panic-safe restore |
| `ui/render.rs` | Adaptive zone layout, hub render, click geometry |
| `ui/widgets.rs` | Segmented VRAM bars, sparklines, badges |
| `ui/theme.rs` | Palette, `NO_COLOR`/256-color fallbacks |
| `ui/format.rs` | Table/JSON/CSV formatters, human sizes |
| `daemon.rs` | `[feature = "daemon"]` SQLite ring buffer + alerts |
| `proxy.rs` | `[feature = "proxy"]` 127.0.0.1 OpenAI/Anthropic router |

## Data flow of one command

`kestrel status` is the canonical path every read command follows:

1. **Dispatch** — `main.rs` parses the command tree (`cli.rs`) and calls the
   handler with the global `OutputOpts`.
2. **Concurrent collection** — `collect_snapshot` in `main.rs` runs:
   - one tokio task per `ProviderAdapter` (via `JoinSet`), each returning a
     `ProviderScan` (its `Provider`, `ModelAsset`s, `LoadedInstance`s);
   - one task for the lean hardware collect (NVML + RAM only — full disk/PID
     attribution is `kestrel hw`'s job).
   Total wall time is the slowest adapter, not the sum. A failing adapter
   degrades to a warning string; the snapshot always completes.
3. **Reconciliation** — `reconcile::reconcile(models, loaded)` links loaded
   instances to disk assets (see [data-model](data-model.md#reconciliation)).
4. **Formatting** — the `Snapshot` renders as a table, versioned JSON
   (`schema_version: "1.0"`), JSONL, CSV, or a one-line compact bar.
5. **Exit code** — `0` OK, `3` if warnings collected, `1` on hard failure.

State-changing commands (`load`, `pull`, `rm`) go through `ops/`, which talks
to provider control APIs or the filesystem and logs the action to
`~/.local/state/kestrel/kestrel.log`.

## The `ProviderAdapter` contract

Every adapter implements one trait (`providers/mod.rs`):

```rust
#[async_trait]
pub trait ProviderAdapter: Send + Sync {
    fn id(&self) -> String;
    async fn scan(&self) -> KestrelResult<ProviderScan>;
    // control verbs (load/unload/pull/delete) have default
    // "unsupported" impls — adapters override only what they can do
}
```

`ProviderScan` bundles everything one provider knows in a single pass:
optional `Provider` row, disk `ModelAsset`s, and live `LoadedInstance`s.
Control verbs that an adapter doesn't override return
`KestrelError::UnsupportedByProvider` — kestrel never fails silently when a
runtime can't do something (e.g. `load` is wired for ollama and llama.cpp
only; asking LM Studio returns an explicit error).

Adapters must be safe to scan concurrently and must never block longer than
a short loopback timeout; unreachable runtimes degrade, never abort.

## Feature flags

```toml
[features]
default = []                  # lean, zero-daemon, no axum
daemon = ["dep:rusqlite"]     # SQLite history + alerts
proxy = ["dep:axum"]          # loopback OpenAI/Anthropic router
full = ["daemon", "proxy"]    # release builds
```

Default builds stay small and stateless. The release CI builds with
`--features full`; daily use works fine without.

## Performance design

| Target | How it's met |
|---|---|
| One-shot commands < 50 ms warm | No daemon; concurrent adapter scans; lean hardware path; NVML loaded once per process |
| TUI idle < 1% CPU | Hardware rides the fast tick (250–2000 ms, user-configurable), provider API probes ride a slower cadence, disk scans run ~30 s in a background task, renders are driven by keypresses + a 250 ms heartbeat |
| Big models don't stall scans | GGUF parser reads headers only, with bounded arrays (100k+-entry tokenizer vocabs no longer block); safetensors never reads tensors |
| Repeated hub browsing is instant | ollama.com/HF page fetches cached 10 min; suggestion evaluation fans out 8-way concurrent |
| Multi-GB pulls don't abort | No whole-request timeout on `/api/pull` (connect timeout only) |

`KESTREL_TIMING=1` prints per-phase timings to stderr for profiling.

## Crate choices and why

| Concern | Crate | Why |
|---|---|---|
| CLI | `clap` 4 (derive) + `clap_complete` | Derived command tree stays in sync with docs; dynamic completions |
| TUI | `ratatui` (re-exported `crossterm`) | One crossterm version in the tree — no feature-unification conflicts |
| Async | `tokio` (multi-thread) | `JoinSet` per-adapter scans; control ops block on a local runtime |
| HTTP | `reqwest` + `rustls` | No OpenSSL linkage — keeps the binary static-friendly |
| Schema | `serde` / `serde_json` / `toml` | Canonical versioned envelopes; hand-edited `config.toml` |
| Errors | `thiserror` + `tracing` | Typed errors map 1:1 to exit codes; logs go to stderr only |
| Hashing | `blake3` | 3-chunk sampled hashing makes multi-GB dedupe SSD-friendly |
| Hardware | `nvml-wrapper` (runtime-loaded), `sysinfo` | Missing NVIDIA drivers never crash startup |
| Watch | `walkdir`, `notify` | Cross-platform scanning; FS-watch hooks for background refresh |
