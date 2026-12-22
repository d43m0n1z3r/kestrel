# Development guide

How the repo is laid out, how to build and test it, how releases ship, and the
conventions the codebase holds itself to.

## Repo layout

```
src/
  main.rs        entrypoint: clap dispatch, exit codes, per-command impls (thin layer)
  lib.rs         module wiring
  cli.rs         full command tree + global output flags (clap derive)
  config.rs      TOML config, tui.toml prefs, custom-adapter struct
  error.rs       KestrelError → deterministic exit codes
  model.rs       core data model (Snapshot, ModelAsset, LoadedInstance, …)
  reconcile.rs   merges provider assets + loaded instances into one snapshot
  hw/            hardware: mod.rs (trait + NVML/sysinfo helpers), linux.rs,
                 macos.rs, windows.rs, fit.rs (fit calculator + speed estimates)
  ops/           action layer: lifecycle, storage, bench, doctor, logs, snippet,
                 hub, service
  providers/     one adapter per runtime (ollama, llama_cpp, lmstudio, vllm, sglang,
                 localai, gpt4all, jan, hf_cache, raw_dir, custom, discover)
  parsers/       GGUF + safetensors header parsing, companion files
  daemon.rs      [feature daemon] SQLite ring buffer + alerts
  proxy.rs       [feature proxy] axum router
  ui/            TUI: mod.rs (event loop), render.rs (layout + drawing),
                 theme.rs, widgets.rs, format.rs
tests/
  integration_cli.rs   end-to-end CLI tests against the library
  mock_providers.rs    mock HTTP provider servers (no real models/GPUs)
  common/mod.rs        shared test helpers
  fixtures/            test data (see fixtures/README.md)
install.sh             POSIX installer (Linux/macOS)
install.ps1            PowerShell installer (Windows)
.github/workflows/     release.yml
```

## Build variants

Features (Cargo.toml): `default = []`, `daemon = ["dep:rusqlite"]`,
`proxy = ["dep:axum", "dep:rusqlite"]`, `full = ["daemon", "proxy"]`.

```sh
cargo build                       # lean CLI+TUI, no daemon/proxy
cargo build --features daemon     # + SQLite history & alerts
cargo build --features proxy      # + axum router
cargo build --features full       # everything (what releases ship)
cargo install --path . --features full   # local install from source
```

`rusqlite` uses the `bundled` feature (self-contained SQLite, no system dep). Edition
2024, MSRV 1.88. The release profile is `lto = "thin"`, `strip = true`,
`codegen-units = 1`.

## Test strategy

- **Unit tests** live inline (`#[cfg(test)] mod tests`) next to the code they cover —
  every module in `src/` carries them (~212 lib tests total). Pure functions (fit
  math, dedupe hashing, TTL parsing, HTML scrapers, exit-code mapping) are tested
  exhaustively, including edge cases like stale-NVML saturation and CRLF-safe tailing.
- **Integration tests** (`tests/`): `integration_cli.rs` drives the library end to
  end; `mock_providers.rs` spins up **mock HTTP providers** (`tests/common/mod.rs`
  helpers) so ollama/llama.cpp dialects are exercised without real servers.
- **No GPU/model servers in tests or CI — mocks only.** Tests must never spawn a real
  model server or depend on NVIDIA hardware: the machine this repo is developed on has
  a 6 GB laptop GPU, and tests must pass anywhere. Mock servers or tiny CPU fixtures
  only.
- `tempfile` is the only dev-dependency; tests that touch process-global state (env
  vars) serialize on a static `Mutex` (`ENV_LOCK`).

```sh
cargo test                        # whole suite
cargo test --features full        # including daemon/proxy units
cargo test --test integration_cli
```

## Release process

1. Tag `v*` and push — `.github/workflows/release.yml` triggers on tags
   (`workflow_dispatch` also available).
2. **5-target build matrix** (`fail-fast: false`):

   | Target | Runner | Toolchain |
   |---|---|---|
   | `x86_64-unknown-linux-musl` | ubuntu-latest | `cross` |
   | `aarch64-unknown-linux-musl` | ubuntu-latest | `cross` |
   | `aarch64-apple-darwin` + `x86_64-apple-darwin` | `macos-15-intel` | native cargo, both targets |
   | `x86_64-pc-windows-msvc` | windows-latest | native cargo |

   **Why `macos-15-intel` builds both darwin targets:** the arm64 hosted runner pool
   repeatedly failed job acquisition ("capacity constraints" — twice on 2026-12-22),
   and an Intel Xcode toolchain cross-compiles `aarch64-apple-darwin` fine. One pinned
   Intel runner, two universal binaries.
3. All builds use `--features full`. Each target is packaged as
   `kestrel-<version>-<target>.tar.gz` (unix) or `.zip` (Windows) containing the
   binary + README + LICENSE, plus a **`.sha256` sidecar** for each archive.
4. Artifacts merge into `dist/` and `softprops/action-gh-release` publishes them with
   install instructions in the body.
5. **Installers** download the matching asset, verify the sha256 sidecar (skipping
   gracefully when absent), extract, and install:
   - `install.sh` (POSIX sh): detects OS/arch, resolves the latest release via the
     GitHub API, installs to `~/.local/bin` (overridable with `KESTREL_INSTALL_DIR`,
     pinnable with `KESTREL_VERSION`), prints PATH guidance.
   - `install.ps1`: same flow for Windows (`~\bin\kestrel`, user-PATH update).
6. **cargo-binstall** works out of the box via the `[package.metadata.binstall]`
   section (`pkg = "kestrel-{version}-{target}"`) — the release layout matches.

## CI notes

- **Windows packaging runs under pwsh with bash-compatible steps** where possible: the
  "Collect artifacts" step explicitly sets `shell: bash` — the lesson learned is that
  mixing pwsh-only steps with default-shell assumptions breaks on Windows runners, so
  any step that must run on all matrices pins `shell: bash` and guards file copies
  (`cp kestrel-* dist/ 2>/dev/null || true`).
- **`cfg(unix)` gates**: unix-only functionality (hardlink dedupe, SIGPIPE restore,
  process groups, `statm`, journald, `/proc` pid checks, `/proc/mounts` drive
  grouping) is gated with `#[cfg(unix)]` / `#[cfg(target_os = "linux")]` with
  non-unix fallbacks that compile cleanly — the Windows target must never rot.
- `cross` handles the musl targets; no system package installation is needed.
- Hardware code must degrade, not fail: NVML absence, missing `/proc`, and unreadable
  mounts all produce valid (empty) results by design, which is what keeps CI green on
  GPU-less runners.

## Code conventions

- **Error types → exit codes.** Everything returns `KestrelResult<T>`; the
  `KestrelError` variants map 1:1 to the deterministic exit codes (see
  `docs/cli.md`). Never `unwrap()` in command paths, never `std::process::exit`
  outside `main.rs`, and prefer `UnsupportedByProvider` (a clear message, exit 1)
  over silently no-oping on unimplemented providers.
- **Secret hygiene.** API keys are referenced by env-var *name* only (`api_key_env`);
  sudo passwords go over stdin to `sudo -S` and are redacted (`••••••`) from errors;
  tracing writes to stderr only and never logs env/key material. There are unit tests
  asserting snippets contain no `sk-`/`Bearer` and that error redaction works — keep
  them green.
- **Degradation over failure.** Scans skip unreachable adapters into `warnings`; the
  hardware layer returns empty snapshots instead of erroring; logging never fails an
  operation. New code should follow the same shape: collect what works, report the
  rest.
- **Honesty in output.** Estimates are labeled `est`; untracked metrics print
  "not tracked yet"; unimplemented verbs say so. Don't fake a number.
- **Small targeted commits.** One command/feature or one fix per commit; keep the
  doc comments (`SPEC.md` §-references are being replaced by `docs/`) accurate as you
  go; don't reformat unrelated code.
- **Tests next to code.** Inline `#[cfg(test)]` for units, `tests/` for integration;
  no test may spawn a real model server or require a GPU (mocks only).
