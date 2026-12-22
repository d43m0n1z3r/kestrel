# Configuration reference

Everything kestrel reads: `config.toml`, `tui.toml`, environment variables, the state
directory, and the custom-adapter TOML contract.

## Locations

| File | Path (Linux) | Purpose |
|---|---|---|
| Main config | `~/.config/kestrel/config.toml` | scan paths, providers, profiles, alerts |
| TUI prefs | `~/.config/kestrel/tui.toml` | hardware tick cadence (written by the TUI only) |
| Bench baselines | `~/.config/kestrel/bench/*.json` | saved `bench` results for `compare` |
| Daemon DB | `~/.config/kestrel/daemon.sqlite3` | feature `daemon` samples/events |
| Proxy DB | `~/.config/kestrel/proxy.sqlite3` | feature `proxy` request telemetry |
| Custom adapters | `~/.config/kestrel/adapters/*.toml` | declarative provider adapters |

Path resolution (`Config::path()`): `$XDG_CONFIG_HOME/kestrel/config.toml` when set,
else `~/.config/kestrel/config.toml` (Linux), `~/Library/Application Support/kestrel/`
(macOS), `%APPDATA%\kestrel\` (Windows).

Missing file → built-in defaults; invalid TOML → defaults (offline-first, never fails
startup). `Config::load_strict()` exists for callers that need the error.

## `config.toml`

Every section/field as parsed by `src/config.rs` (all fields have defaults — the file
is optional and partial):

```toml
[general]
poll_interval_ms = 1000        # daemon collect cadence (clamped ≥ 250 ms)
disk_scan_interval_sec = 30    # reserved cadence knob
stale_days = 60                # `disk` stale-file threshold

[scan]
extra_dirs = []                # additional model roots, `~/` expanded
ignore_globs = ["**/tmp/**", "**/.git/**"]

[providers.ollama]
enabled = true                 # default true for every provider section
host = "http://127.0.0.1:11434"  # optional; overrides OLLAMA_HOST, defaults 127.0.0.1:11434

[providers.llama_cpp]
enabled = true
ports = [9931, 8080]           # preferred llama-server ports (then 9931, then ephemeral)
extra_model_dirs = []          # per-provider extra scan roots

[profiles.coding]
unload_others = true           # evict everything before applying
models = [                     # each entry: model (required), rest optional
  { model = "qwen3:14b", provider = "ollama", ctx = 32768, ttl = "30m" },
  { model = "/models/gemma-3-1b.gguf" },
]

[alerts]
vram_high_pct = 92             # daemon VRAM alert threshold
disk_free_min_gb = 20          # daemon + doctor disk headroom minimum
```

Notes:

- `providers` is a map — any provider id accepted (`ollama`, `llama_cpp`, `lmstudio`,
  `vllm`, …). Unknown keys in a section are rejected by the TOML parser (strict serde),
  so typos fail `load_strict` but degrade to defaults in the normal path.
- `[general].poll_interval_ms` is consumed by the daemon loop; the **TUI** cadence is
  separate (`tui.toml` / `H` key) and `--interval` on `kestrel top` is per-invocation.
- Profiles are applied with `kestrel profile apply <name>`; `unload_others` first runs
  the equivalent of `unload --all`, then loads each model in order (first failure
  aborts the profile).

### `kestrel config init` / `config edit`

- `init` writes the starter TOML shown above; refuses to overwrite an existing file
  (exit 1).
- `edit` creates the starter file if missing, then opens `$EDITOR` (default `vi`);
  exit mirrors the editor's status.

## `tui.toml`

See `docs/tui.md`. One field: `[tui] hw_interval_ms` (snapped to
250/500/1000/2000). Written **only** by the TUI's `H` key; `config.toml` is never
rewritten by the TUI.

## Environment variables

| Variable | Honored by | Semantics |
|---|---|---|
| `OLLAMA_HOST` | lifecycle (load/unload/free/pull/delete), proxy | Ollama base URL; **precedence:** `[providers.ollama].host` > `OLLAMA_HOST` > `127.0.0.1:11434`. Scheme/port normalized (`localhost:11435` → `http://localhost:11435`, port-less → 11434) |
| `OLLAMA_MODELS` | storage (managed-store detection) | Ollama models root; `blobs/` + `manifests/` under it are never mutated by dedupe/rm. Fall back: `~/.ollama/models`, then `/usr/share/ollama/.ollama/models` |
| `HF_HUB_CACHE` | storage (orphan blob scan, managed roots, doctor) | HF hub cache root; **precedence:** `HF_HUB_CACHE` > `~/.cache/huggingface/hub`. `HUGGINGFACE_HUB_CACHE` is *not* read by kestrel — if it differs from `HF_HUB_CACHE`, `doctor` warns |
| `NO_COLOR` | TUI theme (and `--no-color` elsewhere) | disable color |
| `KESTREL_STATE_DIR` | logs/state | override the state directory (see below) |
| `XDG_STATE_HOME` | logs/state | `$XDG_STATE_HOME/kestrel` when `KESTREL_STATE_DIR` unset |
| `KESTREL_KEY_DEBUG` | TUI | set to log every key event to `kestrel.log` (tag `[key]`) |
| `KESTREL_TIMING` | snapshot collection | print `[timing]` spans (hw lean, per-adapter scan, joins, total) to stderr |
| `RUST_LOG` | tracing | tracing filter (default `warn`); output goes to **stderr only** and never includes env/key material |
| `EDITOR` | `kestrel config edit` | editor binary (default `vi`) |
| `KESTREL_VERSION`, `KESTREL_INSTALL_DIR` | install scripts only | pin release / install prefix (not read by the binary) |

## State layout: `~/.local/state/kestrel/`

State dir resolution: `$KESTREL_STATE_DIR` > `$XDG_STATE_HOME/kestrel` >
`~/.local/state/kestrel`.

| File | Writer | Contents |
|---|---|---|
| `kestrel.log` | `log_event()` | append-only event log, one RFC3339 line per event: `[load]`, `[unload]`, `[free]`, `[pull]`, `[delete]`, `[service]`, `[key]` (when `KESTREL_KEY_DEBUG=1`) |
| `llama_cpp-<port>.log` | spawned llama-server | **stderr of each llama-server instance**, appended; the primary diagnostic for a server that died at startup (last `E srv`/`error` line is surfaced by `load`) |
| `keys.log`* | — | documented as a debug sink; key debug currently appends to `kestrel.log` under the `[key]` tag rather than a separate file |

Writes are best-effort: a full disk or read-only filesystem silently disables logging
rather than failing the operation. All of these files are tail sources for
`kestrel logs` and the TUI Logs tab.

## Custom adapters (TOML contract)

Drop one TOML file per adapter into `~/.config/kestrel/adapters/`; each parses into
`CustomAdapter` (`config::Config::load_adapters` reads every `*.toml`, skipping
invalid files):

```toml
id = "koboldcpp"                  # required: provider id used in reports/routes
kind = "custom"                   # optional kind label
dialect = "openai"                # optional API dialect ("openai" | "anthropic")
base_url = "http://127.0.0.1:5001/v1"  # required
models_endpoint = "/models"       # optional model-list endpoint
health_endpoint = "/api/v1/model" # optional liveness endpoint
api_key_env = "KOBOLD_API_KEY"    # env var *NAME* holding the key — never the key itself
extra_model_dirs = ["~/kobold-models"]
command = "koboldcpp"             # optional launch command
```

Contract rules:

- `api_key_env` must be the **name** of an environment variable; kestrel never accepts
  or stores key material, and never prints the value.
- `~/` in directory fields is expanded.
- Invalid adapter files are skipped silently — a broken TOML cannot take down a scan.
- Custom adapters participate in the provider registry like built-ins: they appear in
  `providers`/`ping`/`doctor` output with their declared endpoints. **Load/unload
  control is not wired for them** — only ollama + llama.cpp have lifecycle verbs
  (`UnsupportedByProvider` elsewhere, per `docs/cli.md`).
