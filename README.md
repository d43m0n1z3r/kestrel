<div align="center">

# ⣿⣿ KESTREL ⣿⣿

**The local AI fleet command center.**
*htop · nvtop · ncdu · docker — for every model on your machine.*

[![Rust](https://img.shields.io/badge/rust-1.88+-dea584?style=flat-square&logo=rust&logoColor=white)](https://rustup.rs)
[![Tests](https://img.shields.io/badge/tests-243%20passing-4c1?style=flat-square)](https://github.com/d43m0n1z3r/kestrel)
[![License: MIT](https://img.shields.io/badge/license-MIT-a2d2ff?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-linux%20%7C%20macos%20%7C%20windows-lightgrey?style=flat-square)](https://github.com/d43m0n1z3r/kestrel)

</div>

---

**Kestrel** unifies every local AI model on your machine — Ollama, llama.cpp,
LM Studio, vLLM, SGLang, Hugging Face caches, loose GGUF folders — into one
live terminal dashboard and a single, scriptable CLI. One keypress loads a
model, one glance tells you what's eating your VRAM, one command reclaims it.

> ⚡ **Zero-daemon by default.** Every core command is stateless and
> offline-first. The optional background collector is a *subcommand*, not a
> resident service you didn't ask for.

---

## ✨ Highlights

| | |
|---|---|
| 🖥️ **Live TUI** | 3-zone command center: gauges, model table, storage, servers, logs — full mouse support |
| 🔍 **Disk truth** | Header-only parsing of GGUF / safetensors / MLX / ONNX — content-hashed, deduped, never loads weights |
| 🎯 **Fit calculator** | Will it fit? KV-cache math + est tok/s (memory-bound) before you load |
| 🤖 **Hub** | Browse **ollama.com** and **Hugging Face**, score every tag against *your* machine, pull without leaving the terminal |
| 🚨 **Fleet control** | Load / unload / free-all, start / stop / restart servers (sudo flow built in), one-click eviction |
| 📝 **Always-saved logs** | Every action + captured server stderr in `~/.local/state/kestrel` — nothing hidden |
| 🔒 **Secret hygiene** | `--api-key` flags are recorded as booleans, never values. Sudo passwords never touch argv, logs, or flashes |
| ⏱️ **Fast** | < 50 ms one-shot commands, < 1 % idle CPU in the TUI, no OpenSSL — **7.4 MB** stripped binary |

---

## 🚀 Quick Start

### Install (prebuilt binaries)

**Linux / macOS**
```bash
curl --proto '=https' --tlsv1.2 -fsSL \
  https://raw.githubusercontent.com/d43m0n1z3r/kestrel/main/install.sh | sh
```

**Windows (PowerShell)**
```powershell
irm https://raw.githubusercontent.com/d43m0n1z3r/kestrel/main/install.ps1 | iex
```

Both install the latest release with a SHA-256 checksum check, to
`~/.local/bin` (Linux/macOS) or `~\bin\kestrel` (Windows, added to PATH).
Pin a version with `KESTREL_VERSION=v0.1.0` / `$env:KESTREL_VERSION`.
Supported: Linux x86_64/aarch64, macOS Intel/Apple Silicon, Windows x86_64.
If [cargo-binstall](https://github.com/cargo-bins/cargo-binstall) is installed,
`cargo binstall kestrel` resolves to the same release binaries.

### Build from source

```bash
git clone https://github.com/d43m0n1z3r/kestrel && cd kestrel
cargo install --path .                    # lean, read-only core
cargo install --path . --features full    # + daemon (SQLite) & proxy (axum)
```

> ⚠️ **`cargo install kestrel` is NOT this project.** An unrelated crates.io
> crate squats the name (v0.0.1, library-only). Install from a release or
> from source.

First flight:

```bash
kestrel top        # the dashboard (try the mouse — click tabs, scroll lists)
kestrel status     # one-shot overview
kestrel fit qwen35-4b:256k --ctx 131072  # will it fit? at what speed?
#   (works with ollama tags, HF-cache repos, or direct file paths)
```

```bash
# The Hub — browse registries, scored against YOUR machine
kestrel top        # → [6] Hub → [f] For You
#   phi3:latest   3.7B   2.2 GB   ~61 t/s GPU · 34 % VRAM   GPU   score 77
# or from the shell: `kestrel suggest`
```

---

## 🖥️ The Dashboard

```
╭ GPU · NVIDIA GeForce RTX 4050 ────╮╭ CPU · Intel i7-13620H ╮╭ MEM ─────╮╭ DISK · / ──╮
│██████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░││███░░░░░░░░░░░░░░░░░░░░││████████░░░││███████░░░░░│
╰───────────────────────────────────╯╰───────────────────────╯╰───────────╯╰────────────╯
╭ Active Models (2) ─────────────────────────────────────╮╭ Model Details ──────────────╮
│MODEL              PROV      STATE    VRAM   CTX   TOK/S ││ params     3.7B             │
│phi3:latest        ollama    ● READY  2.2G   4k    61.2  ││ est tok/s ~61 GPU · 11 CPU  │
│Ternary-Bonsai-4B  llama.cpp ● READY  0B     256k  -     ││ est %vram  34% of 6.4 GB    │
╰────────────────────────────────────────────────────────╯╰─────────────────────────────╯
╭ [1] Inventory  [2] Storage & Dupes  [3] Slots  [4] GPUs & PIDs  [5] Logs  [6] Hub ─╮
```

### Keys

| Key | Action | Key | Action |
|-----|--------|-----|--------|
| `j/k` ↑/↓ | move (mouse + wheel too) | `1–6` | tabs: Inventory · Storage · Slots · GPUs · Logs · Hub |
| `m` | focus models | `Tab` | cycle focus |
| `/` | filter models & inventory | `\` | Hub search box |
| `s` | sort | `l` / `u` | load / unload *(confirm modal)* |
| `D` | delete model *(two-step confirm)* | `P` | pull / update |
| `E` | free ALL VRAM *(confirm modal)* | `p` / `c` | ping providers · copy id |
| `r` | refresh | `H` | hardware refresh cadence (250/500/1000/2000 ms, saved) |
| `→/←` | Hub: tags ⇄ list | `q` | quit |

**Mouse:** click rows, tabs and the Hub's `[b]rowse`/`[f]or you`/`[o]llama`/`[h]f`
controls; wheel scrolls the list under the cursor.

---

## 🕹️ The Hub — browse, score, pull

Tab `[6]` is a live catalog of **every model you could run**, from two
registries:

- **`[o]` Ollama** — ollama.com library: per-tag size, native context window,
  capability chips (tools / vision / thinking), description.
- **`[h]` Hugging Face** — public API, GGUF repos ranked by downloads, full
  file trees (multi-part weights included).

**`[f]` For You** evaluates the catalogs *against your machine* — GPU, CPU,
RAM and disk — and ranks every candidate with:

- **(est) tok/s** — memory-bandwidth model, GPU and CPU paths
- **(est) %VRAM** — weights as a share of your card
- **FIT** — `GPU` / `MIXED` / `CPU` / `NO`, from VRAM + RAM + disk
- **SCORE** — fit 50 + capability 30 + speed 20 + context 5

`P` pulls any entry through ollama (including `hf.co/…:…` direct-GGUF pulls),
behind a confirm modal, with live progress.

*Estimates are labeled `est` and shown honestly: the dense-model ceiling —
MoE models beat it, partial offload lands between the two numbers.*

---

## ⌨️ CLI

Every subcommand is scriptable, JSON-capable (`--json`, `--jsonl`, `--csv`)
and exits `0` ok / `1` runtime / `2` args / `3` degraded / `4` unreachable / `5` OOM.

```bash
kestrel status [--compact]          # fleet overview
kestrel top                         # live dashboard
kestrel ls [--unique|--all-refs]    # inventory (name, quant, size, integrity)
kestrel inspect <model>             # header dump: arch, params, ctx, tensors
kestrel fit <model> --ctx 32768     # <model> = ollama tag, HF-cache repo, or file path
kestrel hub search <query>          # browse the catalogs (ollama.com + Hugging Face)
kestrel hub tags <model>            # every downloadable variant with sizes
kestrel suggest [--limit 20]        # For-You: models scored for THIS machine
kestrel load <model> [--ttl 15m]    # warm it (confirm-less, explicit)
kestrel unload <model>              # evict / SIGTERM the server
kestrel free [--keep m]             # emergency VRAM reclaim
kestrel pull ollama:<tag>           # stream a pull with progress
kestrel pull hf:<user>/<repo>:<Q>   # HF gguf repos via ollama's hf.co support
kestrel rm <model> --yes            # delete (guarded by --yes)
kestrel providers                   # discovered backends + capabilities
kestrel hw                          # NVML, RSS, per-PID VRAM, disks
kestrel logs [target] [-f]          # unified, classified (OOM/CUDA/error)
kestrel bench / compare / doctor    # throughput · side-by-side · health check
kestrel daemon start|status         # optional SQLite ring buffer + alerts
kestrel proxy                       # optional 127.0.0.1 OpenAI/Anthropic router
```

---

## 🔌 Providers

| Provider | Disk | Live | Load/Unload | Notes |
|----------|:----:|:----:|:-----------:|-------|
| Ollama | ✅ | ✅ | ✅ | `/api/tags`, `/api/ps`, native control plane |
| llama.cpp | ✅ | ✅ | ✅ | `llama-server` discovery, `/props`, `/slots`, per-PID VRAM |
| LM Studio | ✅ | ✅ | ➖ | vendor log paths |
| vLLM | ➖ | ✅ | ➖ | port discovery, /metrics |
| SGLang | ➖ | ✅ | ➖ | port discovery |
| Hugging Face cache | ✅ | ➖ | ➖ | symlinks resolved to real blobs |
| LocalAI | ✅ | ✅ | ➖ | corrupt-file forensics |
| Raw dirs | ✅ | ➖ | ➖ | `[scan].extra_dirs`, ignore globs |
| Custom | ✅ | ✅ | ➖ | drop a TOML in `adapters/` |

---

## ⚙️ Configuration

`~/.config/kestrel/config.toml` (hand-authored; TUI prefs live separately in
`tui.toml` so kestrel never rewrites your file):

```toml
[general]
poll_interval_ms = 1000

[scan]
extra_dirs = ["~/models"]              # loose GGUF homes
ignore_globs = ["**/tmp/**"]

[providers.llama_cpp]
ports = [9931, 8080]

[profiles.coding]                      # named stacks
models = ["nanbeige-4.3-3b:64k"]
```

---

## 🏗️ Architecture

```
src/
├── main.rs                 # dispatch
├── cli.rs                  # subcommands, flags, output modes
├── model.rs                # canonical schemas (asset/instance/snapshot)
├── reconcile.rs            # disk ⇄ live linking + asset merging
├── parsers/                # GGUF · safetensors · MLX · ONNX (header-only)
├── providers/              # adapters + /proc & socket discovery
├── hw/                     # NVML, sysinfo, fit calculator
├── ops/                    # lifecycle · storage · hub · service · logs
├── ui/                     # TUI: layout, theme, geometry, mouse
├── daemon.rs               # optional collector (SQLite ring buffer + alerts)
└── proxy.rs                # optional 127.0.0.1 OpenAI/Anthropic router
```

**Design rules:** header-only parsing (never load weights), graceful
degradation everywhere (missing driver ≠ crash), secrets never serialized,
`--yes` guards every destructive verb.

---

## 🛠️ Development

```bash
cargo build --release --features full   # everything
cargo test                              # 243 tests, 4 targets
KESTREL_TIMING=1 kestrel status         # per-phase latency profile (stderr)
```

**Binary footprint:** ~**7.4 MB** stripped (release, `--features full`) —
9.9 MB raw before stripping. `cargo install` strips automatically. The
Hub's For-You evaluation fetches candidate pages **8-way concurrent**
(~12 s cold, ~instant warm from cache).

---

## 🤝 Contributing

PRs welcome. Fork → branch → add tests → `cargo test` → open the PR.
Good first areas: AMD/Intel GPU telemetry, more provider adapters,
terminal-compat matrices.

## 📖 License

MIT — see [LICENSE](LICENSE).
