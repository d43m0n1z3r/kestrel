# Providers

All provider support lives in `src/providers/`. Every adapter implements the
`ProviderAdapter` trait (`id()` + one combined `scan()` returning
`ProviderScan { provider, assets, loaded }`) and is registered by
`providers::registry(cfg)` when `[providers.<key>].enabled` is true (default
true). Scans are header-only, bounded, and degrade to a `status: unreachable`
row instead of failing the snapshot.

## Matrix at a glance

| Adapter | Module | Default port | Endpoints probed | Disk paths scanned | Load/Unload | Read-only? |
|---------|--------|-------------:|------------------|--------------------|:-----------:|:----------:|
| Ollama | `ollama.rs` | 11434 | `/api/version`, `/api/tags`, `/api/show` (POST), `/api/ps` | manifests + blobs (see below) | ✅ | No |
| LM Studio | `lmstudio.rs` | 1234 | `/api/v1/models`, `/api/v0/models` | `~/.lmstudio/models`, `~/.cache/lm-studio/models` | ➖ | Yes |
| llama.cpp | `llama_cpp.rs` | 9931, 8080 + discovery | `/health`, `/props`, `/slots` | none (paths come from `/props` + `/proc`) | ✅ | No |
| vLLM | `vllm.rs` | 8000 | `/v1/models`, `/metrics` | none | ➖ | Yes |
| SGLang | `sglang.rs` | 30000 | `/health`, `/v1/models`, `/metrics` | none | ➖ | Yes |
| HF cache | `hf_cache.rs` | — | — | `models--*` hub cache (see below) | ➖ | Yes |
| LocalAI | `localai.rs` | 8080 | `/v1/models` | `[providers.localai].extra_model_dirs` | ➖ | Yes |
| Jan | `jan.rs` | — (host opt-in; 1337 documented) | `/v1/models` if host set | `~/jan/models` | ➖ | Yes |
| GPT4All | `gpt4all.rs` | — (host opt-in; 4891 documented) | `/v1/models` if host set | `nomic.ai/GPT4All` app-data dirs | ➖ | Yes |
| Raw dirs | `raw_dir.rs` | — | — | `[scan].extra_dirs` + `[providers.raw_dir].extra_model_dirs` | ➖ | Yes |
| Custom | `custom.rs` | per-adapter | per-adapter | per-adapter | ➖ | Yes |

Load control notes: capability *bits* are reported per provider (e.g. LocalAI
advertises `LOAD`), but the actual `kestrel load` / `unload` routing in
`ops::lifecycle` currently supports **ollama and llama.cpp only** — every
other provider gets a clear `UnsupportedByProvider` error (exit 1), never a
silent no-op.

## Adapter details

### Ollama (`ollama.rs`)

- **Host precedence:** `[providers.ollama].host` > `OLLAMA_HOST` env >
  `http://127.0.0.1:11434`. Bare hosts are normalized (`localhost:11435` →
  `http://localhost:11435`; `127.0.0.1` → default port appended).
- **Live scan:** `/api/version` → version; `/api/tags` → assets (digest, size,
  quantization level, family); per-model POST `/api/show` enriches with
  capabilities, param count, native context length, and the weights digest;
  `/api/ps` → loaded instances with `size_vram`, `expires_at` (keep-alive TTL)
  and context length. `size_vram == 0` maps to state `loading`.
- **Disk scan:** walks `manifests/` under each root (depth 3–5), rebuilding
  the tag name from the path components (`library/...` collapses to
  `name:tag`), summing layer sizes, and resolving each layer digest to its
  `blobs/sha256-<hex>` path.
- **Disk roots, in order:** `OLLAMA_MODELS` env > `~/.ollama/models` >
  `/usr/share/ollama/.ollama/models` (system install).
- **Capabilities:** `LIST_DISK | LIST_LIVE | LOAD | UNLOAD | PULL | DELETE |
  LOGS`. This is the only provider with a full control plane (pull, delete,
  load with `--ttl`, and the `hf.co/…` direct-GGUF pull path).
- **Quirks handled:**
  - *Aliases sharing weights.* Models created with `FROM <blob-sha256-…>`
    (aliases over the same weights) get their identity re-keyed to the
    **weights digest** extracted from the Modelfile, so the alias and the base
    model reconcile to one asset instead of two. A `FROM <model-name>`
    Modelfile is correctly *not* treated as a blob.
  - *Instance identity.* Loaded instances carry a digest suffix
    (`ollama:<tag>#<digest>`); reconciliation strips it to match the bare
    provider ref.
  - Malformed JSON from any endpoint parses to empty vectors, never panics.
  - Enrichment never overwrites richer fields already parsed from headers.

### LM Studio (`lmstudio.rs`)

- Host from `[providers.lmstudio].host`, else `http://127.0.0.1:1234`.
- Probes `/api/v1/models` first, then the richer `/api/v0/models` (includes
  per-model loaded state and quant info).
- Disk: `~/.lmstudio/models`, `~/.cache/lm-studio/models`, plus
  `[providers.lmstudio].extra_model_dirs` (tilde-expanded).
- Read-only; loaded instances come from the v0 API, not process discovery.

### llama.cpp (`llama_cpp.rs`)

- **Ports:** `[providers.llama_cpp].ports` (starter config: `[9931, 8080]`),
  plus **`/proc`-based non-default-port discovery**: `discover::scan_processes`
  finds `llama-server`/`llama-cli` processes and their `--port` flags, and
  `scan_listening_ports` parses `/proc/net/tcp(6)` for loopback/wildcard
  listeners. Total probe list is capped at 16 and probed concurrently.
- **Probes:** `/health` (a 503 is still a live instance — state `loading`);
  `/props` for `model_path` and `n_ctx`; `/slots` for `slots_total`/
  `slots_busy` (busy = `is_processing`). `/props` and `/slots` are fetched
  concurrently.
- **Identity:** instance id is `path:<model_path>` (falling back to
  `llama_cpp:<port>`), which is exactly what reconciliation tier 2 matches.
- **Per-PID VRAM:** the server pid is found via `/proc`, attributed with NVML
  (`hw::pid_vram_totals_for`) into `vram_bytes` + `gpu_indices`.
- **Quirks handled:**
  - *Ollama runners masquerading as llama.cpp servers.* Ollama internally
    spawns llama.cpp-derived workers whose model paths look like
    `blobs/sha256-<64 hex>` (71-char names). `is_ollama_blob` filters those
    out, `is_ollama_family` walks up to 4 `/proc` ancestors checking for an
    ollama parent, and ollama-family listening ports are excluded from the
    probe list. Without this, every loaded ollama model would double-report as
    a llama.cpp instance.
  - `--api-key` in a discovered cmdline is recorded as a boolean only — the
    value never enters any struct (tested: it doesn't even appear in `Debug`).

### vLLM (`vllm.rs`)

- Host from `[providers.vllm].host`, else `http://127.0.0.1:8000`.
- `/v1/models` for model ids; `/metrics` parsed as Prometheus text
  (`parse_prometheus`) for runtime stats. No disk scan, read-only.
- This module also hosts the shared helpers other adapters reuse:
  `http_client` (2 s timeout), `extract_model_ids`, `port_of`,
  `bind_addr_of`, `parse_prometheus`.

### SGLang (`sglang.rs`)

- Host from `[providers.sglang].host`, else `http://127.0.0.1:30000`.
- `/health` + `/v1/models` + `/metrics`, reusing the vLLM helpers.
- Distinguishes `running` vs `degraded` via the health endpoint; auth-state
  detection on 401/403.

### Hugging Face cache (`hf_cache.rs`)

- **Cache-root precedence chain (exact):**
  1. `HF_HUB_CACHE`
  2. `HUGGINGFACE_HUB_CACHE`
  3. `HF_HOME` → `<HF_HOME>/hub`
  4. `XDG_CACHE_HOME` → `<XDG_CACHE_HOME>/huggingface/hub`
  5. `HOME` or `USERPROFILE` → `~/.cache/huggingface/hub`
  (an empty value skips to the next candidate)
- `[providers.hf_cache].extra_model_dirs` adds more roots.
- Scans `models--<org>--<name>/snapshots/<commit>/` for model files
  (`safetensors`, `gguf`, `bin`, `onnx`, `mlx`); snapshot symlinks are
  resolved to the real blobs so files are counted once per repo. Broken
  symlinks are counted and reflected in `integrity_status`
  (`broken_symlink`).
- **Budget:** 4000 files hard cap so a gigantic cache can never stall the
  snapshot. Disk-only, no live component.

### LocalAI (`localai.rs`)

- Host from `[providers.localai].host`, else `http://127.0.0.1:8080`;
  `/v1/models` for live ids; disk scan of
  `[providers.localai].extra_model_dirs` (budget 2000 files).
- **Corrupt-file forensics:** unparseable files in a scanned dir become
  `corrupt:<name>` assets with `integrity_status: corrupt` — surfaced honestly
  rather than skipped. This `scan_model_dir` + `corrupt_asset` machinery is
  reused by the Jan, GPT4All, raw_dir, and custom disk-only adapters.

### Jan (`jan.rs`)

- Disk: `~/jan/models` (`USERPROFILE` respected on Windows); budget 2000.
- Live probe at `/v1/models` **only if** `[providers.jan].host` is configured
  (documented default `http://127.0.0.1:1337`). Without a host, the adapter is
  disk-only and reports `running`/`stopped` based on whether the models root
  exists.

### GPT4All (`gpt4all.rs`)

- Disk: OS app-data candidates — `%LOCALAPPDATA%\nomic.ai\GPT4All`
  (+ `AppData\Local` fallback) on Windows,
  `~/Library/Application Support/nomic.ai/GPT4All` on macOS,
  `$XDG_DATA_HOME/nomic.ai/GPT4All` or `~/.local/share/nomic.ai/GPT4All`
  on Linux; budget 2000.
- Live probe at `/v1/models` only if `[providers.gpt4all].host` is configured
  (documented default `http://127.0.0.1:4891`).

### Raw dirs (`raw_dir.rs`)

- Roots: `[scan].extra_dirs` + `[providers.raw_dir].extra_model_dirs`.
- `[scan].ignore_globs` excludes matches; glob support is pragmatic — a glob
  is reduced to its literal parts and a path is ignored when any part
  matches.
- Parses every model file header-only; garbage files become `corrupt` assets
  (via the LocalAI helpers). Budget 2000 files. This is the escape hatch that
  makes *any* folder of GGUFs visible to `ls`, `fit`, and `rm`.

### Process & socket discovery (`discover.rs`)

Shared infrastructure, not an adapter:

- **`scan_processes()`** — walks `/proc`, matches executable names against
  needles (`llama-server`, `llama-cli`, `ollama`, `vllm`, `sglang`, `mlx_lm`,
  `koboldcpp`), caps at 512 servers, and parses safe flags: `-m/--model`,
  `-c/--ctx-size`, `-ngl/--n-gpu-layers/--gpu-layers`, `--alias`, `-p/--port`,
  and `--api-key` **as presence only**. Ollama children are excluded by
  checking their parent's cmdline.
- **`scan_listening_ports()`** — parses `/proc/net/tcp` and `/proc/net/tcp6`,
  keeping only state `0A` (LISTEN) on local addresses (`127.0.0.1`, `0.0.0.0`,
  `::1`, `::`), returning `(inode, port)` pairs; `socket_inode_owners()` maps
  socket inodes back to pids so llama.cpp can exclude ollama-owned ports.
- Best-effort by design: unreadable `/proc` entries are skipped, not errors.

## Custom adapters (`custom.rs`)

Drop a `*.toml` file into `~/.config/kestrel/adapters/` (i.e.
`Config::adapters_dir()`); each file is one `CustomAdapter`. `CustomAdapterSet`
is always registered and fans out to every plugin.

A custom adapter runs in the **first mode that applies**:

1. **`command`** — spawn the executable (whitespace-split argv), 5 s timeout,
   `kill_on_drop`; it must print kestrel's canonical JSON to stdout
   (`{"provider": {...}, "models": [...], "loaded": [...]}`). Parsing is
   lenient: missing sections are fine, malformed entries are skipped, a
   missing provider id falls back to the adapter id, and non-JSON output
   yields an empty (not erroring) scan.
2. **`base_url`** — HTTP poll of `models_endpoint` (default `/v1/models`,
   OpenAI dialect) with optional `Authorization: Bearer` from
   `api_key_env`; optional `health_endpoint` refines status (200 → running,
   503 → degraded, 401/403 → auth required).
3. **`extra_model_dirs`** — disk-only scan (LocalAI scanner, budget 2000).
4. Nothing set — contributes nothing.

The TOML schema (from `src/config.rs::CustomAdapter`):

| Key | Meaning |
|-----|---------|
| `id` | Adapter/provider id used everywhere. |
| `kind` | Optional label (e.g. `custom`). |
| `dialect` | `openai` (default) \| `anthropic` \| `ollama` \| `native`. |
| `base_url` | HTTP root (mode 2). |
| `models_endpoint` | Defaults to `/v1/models`. |
| `health_endpoint` | Optional health probe. |
| `api_key_env` | **Name** of the env var holding the key — the value never appears in config, output, or errors. |
| `extra_model_dirs` | Disk roots (mode 3), tilde-expanded. |
| `command` | Executable producing canonical JSON (mode 1). |

Real example (this exact TOML is in the `config.rs` test suite):

```toml
id = "koboldcpp"
kind = "custom"
dialect = "openai"
base_url = "http://127.0.0.1:5001/v1"
models_endpoint = "/models"
health_endpoint = "/api/v1/model"
api_key_env = "KOBOLD_API_KEY"
extra_model_dirs = ["~/kobold-models"]
```

For the exec/plugin path, the minimal viable stdout is equally small —
`{"provider": {"id": "koboldcpp", "status": "running"}, "loaded": [ …one
LoadedInstance… ]}` parses fine; unknown fields are ignored and invalid
entries are dropped individually.

## Adding an adapter (contributor checklist)

1. Create `src/providers/<name>.rs`, implement `ProviderAdapter` for an
   adapter struct constructed from `&Config`.
2. Register it in `providers/mod.rs::registry` behind the `enabled()` check.
3. Add a `ProviderKind` variant in `src/model.rs` and a `label()` badge.
4. Respect the house rules: 2 s HTTP timeouts, file-count budget, no secret
   values, header-only parsing, degrade to a `Provider` row instead of `Err`
   whenever you have anything useful to report.
5. Unreachable ≠ dead: return `status: unreachable`; 401/403 →
   `auth_required`.
6. Add unit tests mirroring the existing adapters (payload-parsing tests with
   embedded JSON, malformed-input tests, host-precedence tests) and, if you
   touch identity/reconciliation behavior, tests in `src/reconcile.rs`.
7. Update the matrix and details section above, plus the table in
   [../README.md](../README.md#-providers).
