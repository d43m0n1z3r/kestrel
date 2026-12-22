# Operations: lifecycle, storage, bench, logs, hub, daemon, proxy

The action layer of kestrel (`src/ops/`, plus the opt-in `daemon` and `proxy` features).
What is wired — and what is honestly not — is stated per section.

## Load / unload / free (`ops/lifecycle.rs`)

**Wired for ollama + llama.cpp only.** `resolve_route()` decides: an explicit
`--provider ollama|llama_cpp` wins; a colon-shaped non-path ref (`qwen3:14b`) routes to
ollama; an absolute `.gguf` path routes to llama.cpp; otherwise the provider inventory
is scanned for a matching asset/instance and its kind decides. Anything else (vLLM,
LM Studio, LM Studio, custom adapters…) returns `UnsupportedByProvider` — never silent.

### Ollama

- **Load**: `POST /api/generate` with `{"model", "keep_alive": <secs>,
  "options": {"num_ctx": N}}`. `--ttl` parses units `s/m/h/d` (bare number = seconds;
  `15m` → 900). HTTP 300 s timeout. A response body containing `out of memory`/`oom`
  maps to `InsufficientMemory` (exit 5); other failures are `ProviderUnreachable`
  (exit 4).
- **Unload / free**: `GET /api/ps`, then per model `POST /api/generate` with
  `keep_alive: 0` (the body is pre-escaped JSON — model names with colons/quotes are
  safe). `free` computes evictable VRAM from the last scan, evicts in parallel with an
  optional `--keep` substring, and logs the event. Both unload paths log to the state
  dir (`[unload] ollama \`qwen3:14b\``).
- Ollama base URL precedence: `[providers.ollama].host` in config > `OLLAMA_HOST` env >
  `127.0.0.1:11434`. Scheme and port are normalized (`10.0.0.9:1234` →
  `http://10.0.0.9:1234`, port-less hosts get 11434).

### llama.cpp

- **Binary discovery**: `llama-server` on `PATH`, else the newest
  `~/.local/share/llama-cpp/*/llama-server` by mtime (its parent dir is prepended to
  `LD_LIBRARY_PATH`).
- **Port picking**: configured `[providers.llama_cpp].ports`, then 9931, skipping ports
  seen listening (via the port scan) or unbindable; final fallback is an ephemeral
  `:0` bind.
- **Spawn**: detached process group (`process_group(0)`), stdin/stdout null, **stderr
  appended to `~/.local/state/kestrel/llama_cpp-<port>.log`** — never `/dev/null`, so
  `kestrel logs llama_cpp` can tail it. After a 1.2 s liveness check, an immediate
  exit surfaces the last `E srv`/`error` line from the log as the failure reason.
  Already-loaded paths are detected and reported instead of double-spawning, and a
  note warns when other llama.cpp instances are already running (RAM pressure).
- **Unload**: `SIGTERM` to the instance's tracked pid (`kill -TERM`).
- `--ctx` becomes `-c <n>`.

## Pull (`pull` command + `pull_ollama_progress`)

**Ollama only** (including `hf:<repo>` riding ollama's `hf.co/` support — same path the
TUI Hub uses). `POST /api/pull` with `stream:true` and **no whole-request timeout** (a
multi-GB pull legitimately runs long; only the connect timeout is 5 s). NDJSON progress
lines are parsed for `status`/`completed`/`total`/`error`; `error` aborts with a clear
message. Progress renders on stderr as `\rkestrel: pull <tag> — status 42.0%` only when
stderr is a TTY; the final stdout line reports the transferred total.

## Storage hygiene (`ops/storage.rs`)

### `kestrel disk`

Walks the scan roots (`[scan].extra_dirs` + per-provider `extra_model_dirs` +
defaults `~/.ollama/models`, `~/.lmstudio/models`, `~/.cache/huggingface/hub`; depth ≤ 6)
and reports: duplicate groups + reclaimable bytes, `.incomplete`/`.part` bytes, HF
orphan blob count+bytes (blobs not referenced by any cache symlink), and stale files
(mtime older than `[general].stale_days`, default 60).

### 2-stage BLAKE3 dedupe

`find_exact_duplicates()`:

1. **Size groups** — group every file by exact byte size (singletons dropped).
2. **Sampled hash** — per candidate, `sample_hash()`: files ≤ 12 MiB are hashed whole;
   larger files hash **3 × 4 MiB sampled chunks** (start, middle, end) with BLAKE3.
   Hashes keyed by `(size, hash)`; groups of ≥ 2 are duplicates. Unreadable files are
   skipped, never fatal. (A differing byte inside an unsampled gap of a >12 MiB file
   can in principle alias — full hashing only happens implicitly through `rm`'s
   content hashes for parsed models.)
3. Reclaim math per group: `(Σ sizes) − max(size)` — keep one copy.

### Hardlink mode (`dedupe --link`)

Unix-only (non-unix returns `UnsupportedByProvider`). For each group, the first path is
the keep-side; every other member is replaced by a hardlink to it, **but only if**:

- it is on the **same filesystem** (`st_dev` equality — cross-device members are
  skipped, not failed),
- it is **not under a managed store** (see below — managed members are skipped and left
  untouched),
- it still exists (vanished members are skipped).

Reclaimed bytes = Σ replaced file sizes. Preview is the default; `--yes` confirms in
non-interactive shells.

### Managed stores (refusal rule)

Ollama's `blobs/` + `manifests/` (location from `OLLAMA_MODELS`, else
`~/.ollama/models`, else `/usr/share/ollama/.ollama/models`) and the HF hub cache
(`HF_HUB_CACHE` or `~/.cache/huggingface/hub`) are **never mutated** by hardlinking or
`rm` path deletion — providers manage their own blob stores. `delete_paths()` and
`hardlink_group()` both check and skip.

### `kestrel rm`

Matches models by canonical id / display name / provider-ref substring across all
adapters. **Real reclaimed bytes** = apparent size minus bytes whose content hash is
shared with a surviving asset (shared blobs are kept; only the provider ref goes).
Deletion order: direct file deletion via `delete_paths` (managed-refusing), then the
provider API for ollama refs (`DELETE /api/delete`, which releases the tag for the
store's GC). Preview default + `--yes` guard as in `docs/cli.md`.

## Ping

`ping_scan()` runs all provider adapters in sequence (each adapter scans concurrently
internally) and reports provider rows + loaded instances. Exit codes: 0 all running ·
3 some degraded · 4 all unreachable/auth-required · 4 also when the filtered provider
matches nothing.

## Bench & compare (`ops/bench.rs`)

- **Suite**: one fixed prompt ("Hello"), OpenAI dialect, streaming, `max_tokens: 128`,
  **3 passes**. Per pass: TTFT = first `data:` line with non-empty
  `choices[0].delta.content` (keepalives and `[DONE]` excluded); tokens = count of such
  lines; elapsed = wall time. Reported: warm TTFT (median of 3), gen tok/s (Σ tokens ÷
  Σ elapsed), gen tok/s p95 (per-run tok/s, 95th percentile). Cold load and VRAM delta:
  `None` (not tracked yet).
- **Endpoint resolution**: prefer the Ready instance's `endpoint_url`; fall back to the
  provider's first `base_url`. Model id: ollama `instance_id` → tag before `#`, else
  `model_asset_id`.
- **Baselines**: saved as pretty JSON at `~/.config/kestrel/bench/<sanitized-model>.json`
  (non-alphanumerics → `_`). `compare` loads baselines per model name and prints the
  matrix (size/quant/ctx from disk truth, `-` for missing numbers).
- 30 s client timeout per pass; upstream HTTP errors are `ProviderUnreachable`.

## Logs (`ops/logs.rs`)

- **Sources**: journald unit `ollama` (via `journalctl -u ollama -n N --no-pager`),
  `~/.ollama/logs/*.log`, LM Studio server logs
  (`~/Library/Application Support/LM Studio/server-logs` on macOS, `~/.lmstudio/
  server-logs` elsewhere), and kestrel's own state files (`kestrel.log`,
  `llama_cpp-*.log`, sorted). A non-`ollama` target substring-filters the file list;
  no match → all files.
- **Classification** per line (first match wins, case-insensitive):
  `Oom` (`out of memory`, `oom`, `cuda_error_out_of_memory`) beats `Cuda` (any `cuda`),
  then `Nan`, then `Error` (`error`, `panic`, `failed`), else `Info`. The summary line
  reports error/oom counts.
- **Tail**: read window capped at the last 64 KiB per file (a 200 KB line still
  yields the final line); `-n/--lines` 1..1_000_000.
- **Follow**: `-f` is supported **only** for the ollama journald unit (`kestrel logs
  ollama -f`); anything else errors with a clear message.
- **kestrel's own event log** (`log_event`): append-only, RFC3339 timestamps, never
  fatal (disk-full/read-only ignored). load/unload/free/pull/delete/service/key events
  land here.

## Doctor (`ops/doctor.rs`)

Checks (each produces ok/warn/fail with detail):

| Check | Warn | Fail |
|---|---|---|
| `env` | `HF_HUB_CACHE` and `HUGGINGFACE_HUB_CACHE` both set and differ; `OLLAMA_MODELS` points at a non-existent dir | — |
| `disk:headroom` | best-mount free GB < `[alerts].disk_free_min_gb` | — |
| `security:bind` | `0.0.0.0`/`::` listener **with** auth enabled | unauthenticated `0.0.0.0`/`::` listener |
| `process:pid` | loaded instance's pid no longer exists (stale PID) | — |
| `integrity:symlinks` | n broken symlinks in the HF cache (depth ≤ 5) | — |

Exit: 1 on any FAIL · 3 on warnings · else 0.

## env / snippet generation (`ops/snippet.rs`)

Resolves a Ready instance endpoint (or an installed ollama ref, with a
"NOT LOADED — ollama loads it on the first request; pre-warm with `kestrel load`"
note), derives the base URL (`/v1` suffix stripped, trailing slashes trimmed), and
emits:

- `env`: `export OPENAI_BASE_URL=<base>/v1`, `export MODEL_ID=<id>`, plus an explicit
  comment that `OPENAI_API_KEY` must come from your own environment — **never printed
  by kestrel**.
- `snippet`: additionally a streaming `curl -N` one-liner and a Python
  `openai.OpenAI` snippet reading `os.environ["OPENAI_API_KEY"]`.

## Hub & suggest (`ops/hub.rs`)

- **Sources**: ollama.com (`/library` + `/search?q=` HTML scrape for model hrefs;
  model pages give tag cards with size / context / modalities parsed from the size
  rows) and Hugging Face (`/api/models?filter=gguf&limit=50&sort=downloads` for search;
  `/api/models/<repo>/tree/main?recursive=true` for GGUF file listings, 401/gated
  repos get a specific error). Request timeout 6 s, user agent `kestrel/0.1`.
- **Caches (10-minute TTL, process-global Mutex maps)**: one search result per
  `(query, source)`; per-model page maps; per-repo HF file lists. An empty-query
  ollama search failure falls back to the **curated offline catalog** (20 hand-picked
  families, `live: false`).
- **Suggest**: catalog candidates (16 per source; 200 MB–80 GB size band; disk-fit
  gate) evaluated concurrently with an **8-way semaphore** over the page/tag fetches.
  Classification: `GPU` when size + 600 MiB compute buffer ≤ total VRAM; `MIXED` when
  `size × 10 ≤ RAM × 7`; `CPU` when `size × 10 ≤ RAM × 9`; else `NO` (also when the
  disk can't hold the file).
- **Scoring (max 105)**: fit 50 (`GPU`)/28 (`MIXED`)/12 (`CPU`)/0 · params
  `min(B,70)/70 × 30` · speed `min(gpu_tok_s,60)/60 × 20` · ctx 5 when ≥ 32K.
  Deduplicated per base model name, top 40. Params come from the ~0.6 B/param catalog
  estimate — see `docs/hardware-and-fit.md`.
- **Resolution for `fit`**: `resolve_by_name` (installed inventory, exact then
  substring) → `resolve_remote` (ollama tag page or `hf.co/<repo>[:<file>]`, picking
  the requested file or the largest GGUF).

## Service control (`ops/service.rs`)

- `unit_for()`: only `ollama` maps to a systemd unit today; llama.cpp/vLLM/etc. have
  none. The **CLI `kestrel service` subcommand is not wired** (`UnsupportedByProvider`);
  the **TUI** is the working surface: `systemctl --no-pager <verb> ollama` directly, or
  via `sudo -S -p '' systemctl …` when the direct call fails — **the sudo password is
  piped over stdin, never in argv, and is redacted to `••••••` in any error output**.
  A password modal (masked `●` buffer) collects it in the TUI.
- llama.cpp has no service: the TUI's `x` on a llama.cpp row calls
  `stop_llama_cpp_servers()` — `SIGTERM` to every `llama-server` process not in the
  ollama family.

## Daemon (feature `daemon`, `src/daemon.rs`)

Opt-in collector. `daemon start` spawns the same binary detached as `kestrel __run`
(null stdio, own process group), records a pid file, and verifies via
`/proc/<pid>/comm == kestrel` + `cmdline` contains `__run` (stale/foreign pid files are
ignored).

- **SQLite ring buffer** at `~/.config/kestrel/daemon.sqlite3` (WAL):
  `samples(ts, vram_used/total, ram_used/total, loaded_count, gen_tps)` and
  `events(ts, kind, detail)` with ts/kind indexes. `kind` ∈ `load | unload | crash |
  alert:vram | alert:disk | daemon`.
- **Retention: 14 days** — old samples and events are deleted on every insert.
- **Loop**: every `max([general].poll_interval_ms, 250)` ms → lean hardware collect +
  provider scans; inserts a sample; diffs the loaded-model set into load/unload events;
  `InstanceState::Error` → `crash` event + best-effort desktop notification
  (`notify-send`, Linux only, never fatal).
- **Alerts**: VRAM ≥ `[alerts].vram_high_pct` (default 92%) and disk free <
  `[alerts].disk_free_min_gb` (default 20 GB) — edge-triggered (one event when the
  threshold is crossed, reset when it clears) + notifications.
- `daemon status` reports running/pid, db path, sample/event/alert counts, retention;
  `daemon stop` SIGTERMs and clears the pid file.

## Proxy (feature `proxy`, `src/proxy.rs`)

Opt-in localhost router. `kestrel proxy start [--port 8080] [--ttl 30m]` binds
**127.0.0.1 only** (axum):

| Route | Behavior |
|---|---|
| `GET /v1/models` | current route table as an OpenAI-style list |
| `POST /v1/chat/completions` | OpenAI-dialect forward |
| `POST /v1/messages` | Anthropic-dialect forward (501 when the target provider doesn't expose it) |
| `GET /stats` | per-model request count, avg latency, errors (in-memory) |
| `GET /health` | `ok` |

- **Routes** rebuild every **2 s** from live provider scans: Ready/Busy instances →
  `{model_id → provider base_url + dialect}`; model id is the ollama tag (before `#`)
  or `model_asset_id`. Unreachable providers are excluded.
- **Auto-wake**: a request for an unrouted model sends ollama a non-streaming
  `/api/generate` ping (120 s timeout) to load it, rebuilds routes, and retries — only
  ollama targets are marked `wakeable`.
- **TTL eviction**: every 30 s, wakeable models idle longer than `--ttl` get
  `keep_alive: 0` eviction.
- **Telemetry**: every request appends `(ts, model, provider, latency_ms, status,
  tokens)` to `~/.config/kestrel/proxy.sqlite3` (WAL); tokens parsed from
  `usage.completion_tokens` / `usage.output_tokens` when present.
- Errors are JSON `{"error": {"message", "type": "kestrel_proxy_error"}}` with 400
  (bad body), 404 (no provider serves the model), 502 (upstream failure), 501 (wrong
  dialect).
