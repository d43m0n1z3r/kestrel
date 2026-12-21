# Kestrel - AI Model Management CLI

**htop** + **nvtop** + **docker ps** + **ncdu**, purpose-built for local AI models.

[![Rust Version](https://img.shields.io/badge/rust-1.88+-blue.svg?style=solid&logo=rust)](https://rustup.rs)
[![CI Status](https://github.com/daemonizer/kestrel/actions/workflow/status.svg?branch=main)](https://github.com/daemonizer/kestrel/actions/workflows/ci)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=solid&logo=opensource)](https://opensource.org/licenses/MIT)

## 🚀 Quick Start

> **Note:** `cargo install kestrel` installs an **unrelated crates.io crate** that
> squats the name (v0.0.1, library-only, no binaries). Install kestrel from source:

```bash
git clone <this-repo> && cd kestrel
cargo install --path .          # installs `kestrel` onto your PATH
# with optional power features:
cargo install --path . --features full   # adds `daemon` + `proxy` subcommands
```

The daemon is a **subcommand**, not a flag, and requires the `daemon` feature:

```bash
kestrel daemon start            # background collector (SQLite ring buffer)
kestrel daemon status
kestrel proxy                   # 127.0.0.1 OpenAI/Anthropic router (feature: proxy)
```

## 📋 Features

- **Unified Model Management:** Monitor all local AI models regardless of provider
- **Real-time TUI:** Interactive command center with live updates
- **Zero-DAEMON by default:** All core commands are stateless
- **Offline-first:** Never hits the network unless explicitly requested
- **Multi-provider support:** Ollama, LM Studio, llama.cpp, vLLM, SGLang, Hugging Face, and more
- **Hardware awareness:** GPU memory, disk usage, health checks

## 🏗️ Architecture

```
kestrel/
├── Cargo.toml
├── README.md
├── src/
│   ├── main.rs                    # Entry point, CLI dispatch
│   ├── cli.rs                     # Subcommands, flags, output
│   ├── config.rs                  # TOML config, OS paths
│   ├── model.rs                   # Canonical schemas
│   ├── providers/                 # Ollama, llama.cpp, vLLM, etc.
│   ├── hw/                        # Hardware detection (NVML, ROCm, etc.)
│   ├── ui/                        # TUI interface
│   └── ops/                       # Lifecycle, storage, diagnostics
└── tests/
    └── fixtures/
```

## 🛠️ Development

```bash
cargo build --release                 # default: lean read-only build
cargo build --release --features full # daemon (SQLite) + proxy (axum router)
cargo test                            # 202 tests across 3 targets
KESTREL_TIMING=1 kestrel status       # per-phase wall-time profile (stderr)
```

## 🎨 TUI Interface

### Interactive Mode
```
kestrel top
kestrel status
kestrel health
```

### Compact Mode (tmux/Starship/Waybar)
```bash
kestrel --compact
kestrel --format json
kestrel --json
```

## 🏭 Configuration

Create `~/.config/kestrel/config.toml`:

```toml
[kestrel]
worktree = ".kestrel"
compact = true
format = "compact"
daemon = false
proxy = false
watch = false
no_interaction = true
no_color = false
verbose = false

[profiles]
[profiles.default]
name = "default"
```

## 🔍 Supported Providers

- **Ollama:** `curl http://localhost:11434/api/v1/tags`
- **LM Studio:** HTTP API for model management
- **llama.cpp:** Direct GGUF model loading
- **vLLM:** High-performance inference server
- **SGLang:** Fast serving engine
- **Hugging Face:** Model hub cache
- **LocalAI:** Multi-model runtime
- **Raw Dir:** Loose weight folders

## ⚙️ Performance Targets

| Metric | Target |
|--------|--------|
| One-shot startup | < 50ms |
| Idle CPU usage | < 1% |
| Binary footprint | Compact, no OpenSSL |

## 📚 License

MIT License - see [LICENSE](LICENSE)

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests
4. Run `cargo test`
5. Submit a pull request

## 📖 Documentation

- [CLI Documentation](./README.md#cli-documentation)
- [API Reference](./src/api.md)
- [Developer Guide](./docs/development.md)
