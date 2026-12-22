# CLI reference

Every subcommand and flag in `src/cli.rs`, as shipped in kestrel 0.1.2. The binary is a
thin dispatch layer (`src/main.rs`); all behavior lives in the `kestrel` library.

## Global output flags

Shared by every subcommand (`--global = true` in clap, so they can appear before or after
the subcommand):

| Flag | Effect |
|---|---|
| `--json` | Versioned JSON envelope on stdout (pretty-printed) |
| `--jsonl` | Streaming JSON lines — one record per line (per model for `ls`, per provider for `providers`, per hub entry for `hub search`) |
| `--csv` | CSV table on stdout (header row included) |
| `--compact` | Single-line status bar output, designed for tmux/Starship/Waybar |
| `--no-color` | Disable all color (also honors the `NO_COLOR` env var) |

**Conflicts:** `--json`, `--jsonl`, `--csv`, and `--compact` are mutually exclusive — clap
rejects any combination at parse time (exit code 2). `--no-color` combines with anything.
`--jsonl` implies JSON mode (`json_mode()` returns true for both `--json` and `--jsonl`).

## Deterministic exit codes

Defined in `src/error.rs` (`KestrelError::exit_code`) and `src/main.rs`:

| Code | Meaning | Emitted by |
|---|---|---|
| 0 | OK | everything on success |
| 1 | Runtime error (also: unsupported-by-provider, parse, config, IO, HTTP, JSON errors) | any command; `doctor` when a check FAILs; `config init` when config already exists; `config edit` when the editor exits non-zero |
| 2 | Invalid argument | bad flags/sizes/units, unknown profile, missing model matches, `unload` without model or `--all`, `compare` with <2 models |
| 3 | Degraded | `status` with scan warnings; `ping` when some (not all) providers are down/auth-required; `doctor` when warnings exist; `suggest` when nothing fits |
| 4 | Provider unreachable | `ping` when every row is Unreachable/AuthRequired; `bench`/`snippet` when no live endpoint matches |
| 5 | Insufficient memory (OOM) | `fit` when the verdict is `OomRisk`; `load` when ollama rejects with an OOM body |

SIGPIPE is restored to default on unix, so `kestrel ls | head` exits cleanly instead of
panicking.

## JSON envelope

`--json` on snapshot commands (`status`, and per-object for `providers`/`ls`/`hw`) emits
the `Snapshot` struct (`schema_version`, `generated_at`, `host`, `providers`, `models`,
`loaded`, `warnings`):

```json
{
  "schema_version": "1",
  "generated_at": "2026-12-22T12:00:00Z",
  "host": {
    "os": "linux",
    "gpus": [{"index": 0, "name": "NVIDIA GeForce RTX 4050", "vram_used_bytes": 5300000000, "vram_total_bytes": 6141000000}],
    "ram_used_bytes": 8000000000, "ram_total_bytes": 16000000000
  },
  "providers": [],
  "models": [],
  "loaded": [],
  "warnings": ["lmstudio: connection refused"]
}
```

`--csv` on `status`/`hw` emits `(section,key,value)` rows; `--csv` on `ls` emits the
models table; `--compact` prints `● 2 loaded | 14.2/24 GB | 48 t/s | 1 warn` (the `○`/`●`
glyph reflects whether anything is loaded; tok/s is never negative).

## Model resolution rules

Commands that take a `<model>` (`inspect`, `fit`, `rm`, `env`, `snippet`, `bench`,
`compare`, `load`, `unload`) resolve in this order:

1. **File path** — if the argument is an existing file, it is parsed directly
   (`parsers::parse_any`: GGUF or safetensors) with human-readable failures for
   directories, empty and truncated files. A sampled content hash (3-chunk BLAKE3) is
   attached so the canonical id is complete.
2. **Installed inventory** — scan every provider adapter and match `display_name`,
   `canonical_id`, or provider `local_ref` (exact match first, then substring).
3. **Hub catalogs** (`fit` only) — `resolve_remote`: an `ollama.com/library/<name>` page
   scrape (tags carry size + context), or for `hf.co/<repo>[:<file>]` the Hugging Face
   repo tree API. These become a *synthetic* asset scored from catalog sizes — see
   `docs/hardware-and-fit.md` for the honesty caveats.

Nothing outside `fit` hits the Hub catalogs; e.g. `rm` only matches what is on disk.

## Destructive-op safety rules

- **Preview is the default.** `rm` and `dedupe --link` print exactly what would happen
  and change nothing unless confirmed. `--dry-run` forces preview even when `--yes` is
  present.
- **`--yes` is the confirmation.** In a non-interactive shell (stdin is not a TTY) an
  actual delete without `--yes` is refused with an `InvalidArgument` error (exit 2).
- **Managed stores are never touched.** Ollama's `blobs/`+`manifests/` and the HF hub
  cache are refused at the storage layer for hardlinking and `rm` path deletion; the
  provider's own API (e.g. `DELETE /api/delete`) is used instead where it exists.
- **No secrets, ever.** API keys are only ever referenced by env-var *name*
  (`api_key_env`); sudo passwords travel over stdin to `sudo -S` and are redacted
  (`••••••`) from any error output; `kestrel env`/`snippet` never print key material.

---

## Commands

### `kestrel status`
One-shot snapshot: hardware + live models + warnings. Exit 3 when any adapter or the
hardware collector warned.

```sh
kestrel status --compact        # ● 2 loaded | 14.2/24 GB | 48 t/s | 1 warn
kestrel status --json | jq '.models | length'
```

### `kestrel top [--interval 1s]`
Interactive TUI (blocking; requires a TTY). `--interval` accepts `1s`, `500ms` style
spans (`s`/`ms` units only; a bare number is a parse error). Full guide:
`docs/tui.md`.

### `kestrel ls [filters]`
Unified disk + live inventory. Filters (unknown values *exclude* rather than error —
`ls` is a filter, not a validator; `--min-size` bad values are arg errors):

| Flag | Values / effect |
|---|---|
| `--provider <id>` | substring match on provider refs |
| `--state <s>` | `loaded` \| `disk` \| `orphan` (no provider refs) \| `corrupt` \| `duplicate` |
| `--format <f>` | substring of format label (`gguf`, `safetensors`, …) |
| `--quant <q>` | case-insensitive substring (`q4`, `q8_0`, …) |
| `--modality <m>` | `vision`, `embed`, … (debug-name substring) |
| `--capability <c>` | `tools`, `thinking`, `fim`, `json-schema` |
| `--min-size <n>` | human size: `500MB`, `4GB`, `1.5TB`, plain bytes |
| `--max-vram <n>` | max VRAM footprint among matching loaded instances |
| `--unused-days <n>` | only files untouched for ≥ n days (mtime-based) |
| `--group-by <k>` | `provider` \| `family` \| `quant` \| `drive` → grouped count+size table |
| `--unique` | default view: collapse shared assets across provider refs |
| `--all-refs` | show every provider ref |

```sh
kestrel ls --state loaded
kestrel ls --quant q4 --min-size 4GB --group-by drive
kestrel ls --jsonl | jq 'select(.quantization=="Q8_0")'
```

### `kestrel inspect <model>`
Zero-load deep header & runtime metadata for a **file path** (GGUF/safetensors parsing
only — no provider scan). Errors clearly for directories/empty files.

```sh
kestrel inspect /models/qwen3-4b-q4_k_m.gguf --json
```

### `kestrel providers`
Detected runtimes: id, kind, status, bind address, port, version, auth flag.

```sh
kestrel providers --csv
```

### `kestrel hw`
Full hardware snapshot: GPU/VRAM, RAM, per-PID VRAM/RSS attribution, unattributed VRAM,
per-mount free space. (Lean hardware only in `status`; this is the deep path.)

```sh
kestrel hw --json | jq '.unattributed_vram_bytes'
```

### `kestrel fit <model> [--ctx N] [--kv-quant f16] [--parallel 1]`
Pre-load VRAM/RAM fit & offload calculator. `--ctx` defaults to the asset's native
context (else 4096); `--kv-quant` is `f16|q8_0|q4_0`; `--parallel` is 1..256. Exit 5 on
`OomRisk`, else 0. Math and caveats: `docs/hardware-and-fit.md`.

```sh
kestrel fit qwen3:14b --ctx 32768 --kv-quant q8_0
# fit: PartialOffload { recommended_ngl: 18 } | est 12.40 GB | kv 2.10 GB
```

### `kestrel load <model> [--provider] [--ctx] [--gpu] [--ttl] [--parallel]`
Load/warm a model via the native adapter. **Wired for ollama + llama.cpp only** —
anything else returns `UnsupportedByProvider` (exit 1) rather than pretending.

- `--provider ollama|llama_cpp` forces the route; otherwise auto-resolved (colon-shaped
  non-path refs → ollama; absolute `.gguf` paths → llama.cpp; else provider inventory).
- `--ttl 15m` becomes ollama `keep_alive` seconds (units `s/m/h/d`; bare = seconds).
- `--ctx N` becomes ollama `options.num_ctx`, or llama-server `-c`.
- `--gpu max|auto|cpu|layers:N` and `--parallel` are accepted for CLI symmetry; only
  llama.cpp placement flags could honor them — ollama manages placement server-side, and
  a note is printed when `--gpu` has no effect.
- Ollama OOM rejections map to exit 5.

```sh
kestrel load qwen3:14b --ttl 30m --ctx 16384
kestrel load /models/gemma-3-1b.gguf     # spawns llama-server, logs to state dir
```

### `kestrel unload [<model>] [--provider] [--all]`
Cleanly unload: llama.cpp instances get `SIGTERM` to their tracked pid; ollama models are
evicted via `POST /api/generate {"keep_alive":0}`. `--all` empties the ollama ps list.
Only ollama + llama.cpp are wired. Without `<model>`/`--all` → exit 2.

```sh
kestrel unload qwen3:14b
kestrel unload --all
```

### `kestrel free [--keep <model>] [--force]`
Emergency parallel VRAM reclaim: evict every loaded ollama model except `--keep`
(substring match). `--force` is accepted for symmetry; eviction is always graceful.
Prints reclaimed estimate, count, elapsed.

```sh
kestrel free --keep coder
```

### `kestrel service <start|stop|restart> <provider>`
Manage tracked/service runtimes. **Not wired yet** — returns `UnsupportedByProvider`
("no tracked subprocess table yet"). Use the TUI's server controls ([4] tab, `S`/`x`/`R`)
which drive `systemctl` (with an in-TUI sudo prompt) and llama.cpp `SIGTERM`.

### `kestrel profile <apply <name> | list>`
Switch a multi-model preset from `config.toml` (`[profiles.<name>]` with
`unload_others` and `models = [{model, provider, ctx, ttl}]`). Unknown profile → exit 2
with a pointer to the config path. `list` prints configured profiles.

```sh
kestrel profile apply coding
```

### `kestrel pull <ref>`
Download/register. **Wired for ollama only**: `ollama:<tag>`, a bare tag
(`qwen3:14b` — anything with a colon not matching a known prefix falls through to
ollama), or `hf:<repo>` which rides ollama's `hf.co/<repo>` pull support. Explicit
`vllm:`/`sglang:`/`lmstudio:`/`localai:`/`llama_cpp:` prefixes are refused with a clear
"not implemented". Progress renders on stderr only when stderr is a TTY; final line
reports transferred total.

```sh
kestrel pull qwen3:8b
kestrel pull hf:ggml-org/gemma-3-1b-it-GGUF
```

### `kestrel import <path> [--provider]`
Validate a local model file (parse + integrity) and optionally register it. Provider
registration is not implemented: `ollama`/`hf` explain the manual flow (`ollama create`
with a Modelfile), other providers → exit 1. Without `--provider` the file is validated
and you're told how to make it visible via `[scan].extra_dirs`.

### `kestrel disk`
Usage breakdown summary + reclaim report: duplicate groups (first 20), stale files
(older than `[general].stale_days`), incomplete `.incomplete`/`.part` downloads, and HF
orphan blobs.

```sh
kestrel disk
```

### `kestrel dedupe [--link] [--dry-run] [--yes]`
Exact-duplicate finder + safe cleanup. Preview is default; `--link` replaces duplicates
with hardlinks (same filesystem only, managed stores refused). Actual linking requires
`--yes` in non-interactive shells (`dry_run || !yes` → preview).

```sh
kestrel dedupe              # preview
kestrel dedupe --link --yes # apply
```

### `kestrel rm <model> [--dry-run] [--yes]`
Safe delete with real reclaimed-byte calculation (bytes shared with surviving assets are
subtracted; shared blobs are kept and only the provider ref is removed). Matches by
canonical id, display name, or provider ref substring. Ollama refs go through
`DELETE /api/delete`; direct file deletion refuses managed stores. Preview default,
`--yes` guard as above.

```sh
kestrel rm "qwen2.5:0.5b"        # preview with real reclaim numbers
kestrel rm "qwen2.5:0.5b" --yes  # apply
```

### `kestrel ping [provider]`
Fast liveness & readiness matrix (parallel scans; rows filtered by substring). Exit 0
all running · 3 mixed · 4 all unreachable/auth-required. Also prints loaded instances
under each provider.

```sh
kestrel ping
kestrel ping ollama
```

### `kestrel bench <model> [--suite <name>]`
Cross-provider TTFT/tok/s micro-benchmark against a **loaded, Ready** instance with a
live endpoint (OpenAI dialect, streaming, fixed prompt, max_tokens 128, 3 passes;
reported: warm TTFT median, gen tok/s mean, p95). `--suite` is accepted but only the
standard suite exists. Baseline saved to `~/.config/kestrel/bench/<model>.json`. Cold
load and VRAM delta are not tracked yet (honest `not tracked yet` in output).

```sh
kestrel load qwen3:4b && sleep 3 && kestrel bench qwen3:4b
```

### `kestrel compare <m1> <m2> …`
Side-by-side specs (size/quant/ctx from disk truth) + saved bench baseline columns
(TTFT ms / tok/s / p95, `-` when never benched). Needs ≥ 2 models (exit 2 otherwise).

```sh
kestrel compare qwen3:4b gemma3:4b
```

### `kestrel logs [target] [-f] [--lines N]`
Unified tailing with OOM/CUDA/error highlighting. Sources: journald unit `ollama`
(+ when target is `ollama`), `~/.ollama/logs/*.log`, LM Studio server logs,
`~/.local/state/kestrel/` files (`kestrel.log`, `llama_cpp-<port>.log`). `-f` follows
only the ollama journald unit. Default 100 lines; read window capped at 64 KiB per file.

```sh
kestrel logs ollama -f
kestrel logs llama_cpp --lines 200
```

### `kestrel doctor`
Drivers, env vars, integrity, 0.0.0.0 security audit. Checks: env consistency
(`HF_HUB_CACHE` vs `HUGGINGFACE_HUB_CACHE` conflict; `OLLAMA_MODELS` existence), disk
headroom vs `[alerts].disk_free_min_gb`, per-provider bind exposure (unauthenticated
`0.0.0.0`/`::` listener = FAIL), stale pids of loaded instances, broken symlinks in the
HF cache. Exit 1 on any FAIL, 3 on warnings, else 0.

```sh
kestrel doctor --json | jq '.summary'
```

### `kestrel env <model>` / `kestrel snippet <model>`
API exports and copy-paste clients for a model. Prefers a loaded Ready instance's
endpoint; falls back to an installed ollama ref (with a "NOT LOADED — first request
auto-loads" note). Prints `OPENAI_BASE_URL`/`MODEL_ID` exports; `snippet` also prints
curl and Python OpenAI-client snippets. The key is always read from your environment,
never printed.

```sh
eval "$(kestrel env qwen3:4b)"
kestrel snippet qwen3:4b
```

### `kestrel completions <shell>`
Dynamic shell completions via clap_complete (`bash|zsh|fish|powershell|elvish`).

```sh
kestrel completions bash > ~/.local/share/bash-completion/completions/kestrel
```

### `kestrel config <init | edit>`
`init` writes the starter TOML (refuses to overwrite; exit 1 if it exists). `edit`
creates the starter file if missing, then opens `$EDITOR` (default `vi`).

### `kestrel hub <search | tags>`
Browse the model catalogs behind the TUI Hub.

- `hub search <query> [--source all|ollama|hf]` — ollama.com library scrape + HF
  `/api/models?filter=gguf` search; `all` merges ollama first. Empty-query ollama search
  falls back to the curated offline list (marked `(offline — curated list)`).
- `hub tags <model>` — every downloadable variant: ollama tag cards (`name:tag`, size,
  context) or `hf.co/<repo>` GGUF file listing.

Both honor all output modes (10-minute caches; see `docs/operations.md`).

```sh
kestrel hub search "qwen3" --source ollama
kestrel hub tags gemma3 --csv
```

### `kestrel suggest [--limit 20]`
Ranked model suggestions for this machine — the TUI Hub "For You" tab on the CLI.
Scores the curated catalog against live hardware (fit 50 / params 30 / speed 20 /
ctx 5 points). Exit 3 when nothing fits and the catalog is unreachable.

```sh
kestrel suggest --limit 10
```

### `kestrel daemon <start | stop | status>` *(feature: `daemon`)*
SQLite history + alerts. `start` spawns a detached collector (`kestrel __run`, hidden);
`status` reports running/pid, db path, sample/event/alert counts, 14-day retention;
`stop` SIGTERMs it and clears the pid file. See `docs/operations.md`.

### `kestrel proxy start [--port 8080] [--ttl 30m]` *(feature: `proxy`)*
127.0.0.1 OpenAI/Anthropic router with auto-wake and TTL eviction. See
`docs/operations.md`.

```sh
kestrel proxy start --port 8081 --ttl 15m
```

### Hidden: `kestrel __run` *(feature: `daemon`)*
The daemon collector body; spawned detached by `daemon start`, blocks until SIGTERM.
Not for direct use.
