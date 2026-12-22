# Kestrel Documentation

**Kestrel** is a Rust CLI + TUI that gives you one live view of every local AI
model on your machine — Ollama, llama.cpp `llama-server`, LM Studio, vLLM,
SGLang, the Hugging Face cache, and loose GGUF folders. It parses model files
header-only (never loading weights), reconciles disk truth with runtime truth
into a single deduplicated inventory, computes will-it-fit VRAM/KV-cache
estimates, and controls loading/unloading through provider-native APIs where a
provider supports it. Core commands are stateless, offline-first, and finish
in under 50 ms; the SQLite collector and the OpenAI/Anthropic proxy are opt-in
`--features`, not resident services.

This folder is the product documentation. It replaces the former design spec
(`SPEC.md`) and is maintained against the actual code in `src/` — module and
doc-comment references in these pages point at real files. For installation,
the quickstart, the key/command cheatsheet, and the highlights, see the
[top-level README](../README.md).

## Documents in this folder

| Doc | What it covers | Who should read it |
|-----|----------------|--------------------|
| [architecture.md](architecture.md) | The 5-layer system design (interfaces → core engine → probes → shared contracts → opt-in store), the real `src/` module layout with a one-line role for every file, the data flow of `kestrel status` end to end (JoinSet-parallel adapter scans, lean hardware collect, reconcile, format), the `ProviderAdapter` trait contract and the `UnsupportedByProvider` rule, feature flags (`daemon`/`proxy`/`full`), performance design (sub-50 ms one-shot, < 1 % idle TUI CPU, NVML runtime loading, budgets and caching), and the crate choices with rationale. | Everyone. New contributors read this second, right after the quickstart. |
| [data-model.md](data-model.md) | The canonical schemas in `src/model.rs`: the `Snapshot` envelope (`schema_version: "1.0"`) with a real annotated example, every field of `Provider` / `ModelAsset` / `LoadedInstance` / `ProviderRef`, all enums and the `Capability` bitflags, the `canonical_id` format and the `:unknown` never-deduped rule, and the reconciliation engine (`src/reconcile.rs`): merge keys, the ranked instance↔asset matching tiers, and why the unmapped fallback exists (no ghost rows). | Contributors touching `parsers/`, `providers/`, `reconcile.rs`, or output formatting — and anyone scripting against `--json` / `--jsonl` output. |
| [providers.md](providers.md) | The provider matrix as implemented in `src/providers/`: default ports, endpoints probed, disk paths scanned, env-var overrides (including the exact HF-cache precedence chain), read-only vs control-capable, the quirks the code handles (ollama runners masquerading as llama.cpp servers, alias models sharing weights blobs, `/proc`-based non-default-port discovery, corrupt-file forensics), and the custom TOML/exec plugin format (`~/.config/kestrel/adapters/*.toml`) with a real example. Ends with an adapter-authoring checklist. | Contributors adding adapters, and operators with non-standard setups (custom ports, remote hosts, exotic caches, self-hosted servers). |
| [cli.md](cli.md) | Every subcommand and flag in `src/cli.rs`, output modes, exit codes, and scripting patterns. | Users writing scripts or shell integrations; anyone wiring kestrel into status bars. |
| [hardware-and-fit.md](hardware-and-fit.md) | How kestrel reads your machine (`src/hw/` — NVML, sysinfo, PID attribution, platform collectors) and how the fit calculator predicts memory and throughput (`src/hw/fit.rs`). | Contributors to telemetry, users debugging fit predictions, and anyone porting to new GPU stacks. |
| [operations.md](operations.md) | Lifecycle and ops: load/unload/free/pull semantics per provider, storage hygiene (dedupe, safe `rm`), ping/bench/compare, logs, doctor, env/snippet, the Hub and For-You scoring, service control, and the opt-in `daemon` and `proxy`. | Operators running kestrel day-to-day, and contributors touching `ops/`. |
| [tui.md](tui.md) | `kestrel top` in full: the six tabs, layout, keymap, mouse zones, input quirks (Backspace flavors, key debug log), polling cadence, and `tui.toml`. | Users living in the dashboard; contributors to `ui/`. |
| [configuration.md](configuration.md) | Every `config.toml` field as parsed in `src/config.rs`, `tui.toml`, environment variables with precedence chains, the `~/.local/state/kestrel` layout, and the custom-adapter TOML contract. | Anyone tuning kestrel or running it on a non-default setup. |
| [development.md](development.md) | Building (default vs `--features`), the test strategy, the release pipeline (5-target matrix, macos-15-intel rationale, installers), CI lessons, and code conventions. | Contributors. |

## Start here

1. **User** — install and fly:
   [../README.md](../README.md) → `kestrel top` (try the mouse) →
   `kestrel status` → `kestrel fit <model> --ctx 32768` →
   `kestrel top` → tab `[6]` Hub → `[f]` For You. Skim
   [providers.md](providers.md) only if a backend you run isn't detected —
   it lists every port, path, and env var the scanners use.

2. **Operator** — understand what kestrel touches and how to script it:
   - [architecture.md](architecture.md) for the layers and the data flow of a
     command — what happens between you typing `kestrel status` and the JSON
     appearing.
   - [data-model.md](data-model.md) for the `--json` envelope you'll consume:
     field semantics, the `warnings` degradation channel, and the exit codes
     (0 ok · 1 runtime · 2 args · 3 degraded · 4 unreachable · 5 OOM).
   - [providers.md](providers.md) for the operational surface: where your
     model caches live, which env vars redirect them
     (`OLLAMA_MODELS`, `HF_HUB_CACHE`, …), and how to point kestrel at a
     non-default host or port in `config.toml`.
   - `KESTREL_TIMING=1 kestrel status` prints per-phase latency to stderr —
     useful when a scan feels slow (it's almost always one slow adapter, and
     the timing line names it).

3. **Contributor** — all of the above, then open the code:
   1. `src/lib.rs` — the layer map and feature gates.
   2. `src/model.rs` — the shared vocabulary everything else speaks.
   3. `src/providers/mod.rs` — the adapter trait; the smallest meaningful
      change is usually a new adapter (checklist at the end of
      [providers.md](providers.md)).
   4. The module you're changing; every module header explains its contract
      and cites the tests that pin it.

   Build and test:

   ```bash
   cargo build --release --features full   # everything (daemon + proxy)
   cargo test                              # full suite, 4 test targets
   KESTREL_TIMING=1 kestrel status         # per-phase latency profile
   ```

   House rules the codebase enforces, and PRs are expected to keep:
   - **Header-only parsing** — never read weights to answer a question.
   - **Graceful degradation** — a missing driver or unreachable server is a
     warning row, not a crash; `Snapshot.warnings` is the channel.
   - **Secret hygiene** — API keys are recorded as booleans (`--api-key`
     presence, `api_key_env` names); values never touch argv, logs, output,
     or `Debug` impls.
   - **`--yes` guards every destructive verb**, preview is the default.
   - **No silent unsupported verbs** — anything a provider can't do returns
     `UnsupportedByProvider` with a clear message (exit 1).

## Keeping these docs honest

These documents describe the code as it ships, including known limitations
stated plainly (for example: load control is wired for ollama + llama.cpp
only, and reconcile's alias tier is designed but not yet implemented). When a
PR changes a documented behavior — a schema field, an exit code, a provider
port or path, a capability — update the matching page in the same PR. If a
section here disagrees with the code, the code wins; fix the doc and say so
in the PR description.
