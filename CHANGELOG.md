# Changelog

All notable changes to this project will be documented in this file.
Format loosely follows [Keep a Changelog](https://keepachangelog.com/); the
detailed engineering log follows the versioned sections.

## [0.1.2] — 2026-12-22

First fully published release (the v0.1.0/v0.1.1 tags never produced
assets — see the CI notes below).

### Added

- **`kestrel hub search <query> [--source all|ollama|hf]`** — the TUI Hub's
  browse tab on the CLI: searches ollama.com and Hugging Face (keyless,
  10-min cache, offline curated fallback), full `--json/--jsonl/--csv`.
- **`kestrel hub tags <model>`** — every downloadable variant of a model
  (ollama tags or `hf.co/<user>/<repo>` files) with size + native context.
- **`kestrel suggest [--limit N]`** — the Hub's *For You* on the CLI: catalog
  candidates scored against this machine (est tok/s, %VRAM, FIT, SCORE) via
  the same evaluator the TUI uses.
- **`kestrel pull hf:<user>/<repo>[:<quant>]`** — HF gguf repos now pull from
  the CLI (through ollama's `hf.co` support), with live progress on stderr
  when interactive.
- **`fit` resolves model names, not just paths**: an ollama tag resolves
  through the installed inventory (real sizes/params from `/api/show`), and
  not-yet-pulled models are scored from the Hub catalogs (per-tag size +
  native ctx; ~Q4 param estimate, labeled est). `kestrel fit llama3.1:8b`
  works without the model installed.
- **`env` / `snippet` for installed-but-not-loaded models** — ollama serves
  any installed tag on first request; snippets now render against the base
  URL with an explicit "NOT LOADED" note instead of erroring.
- **`ls --group-by drive`** — mount-point attribution via `/proc/mounts`
  (was documented but unimplemented).
- **`hw --csv`** — machine-readable hardware output.
- **`compare`** marks unresolvable models `(not found)` instead of silent
  all-dash rows.

### Fixed

- `pull vllm:x` and other known provider prefixes were **misrouted to
  ollama** (misleading HTTP 400 from the wrong server) — now an honest
  "not implemented" error.
- `pull` had **no progress display** — multi-GB pulls sat silent for
  minutes; now streams status/percent to stderr.
- `fit ""` returned a confusing hub-catalog error — proper invalid-argument.
- `inspect`/`import` on empty, truncated, or directory inputs returned raw
  io errors ("failed to fill whole buffer") — now actionable messages.
- `ls --min-size garbage` **silently ignored** the filter (dangerous for
  capacity planning) — size filters validate at the argument parser.
- `load --gpu …` was silently ignored by providers that manage placement
  themselves — prints an explanatory note now.
- `status --compact` printed `-0 t/s` for idle loaded models.
- `logs --lines 0` produced an odd one-line result — rejected at parse time.
- HF "Invalid username or password" (their 401 for missing/private repos)
  now reads "repo not found, private, or gated (401)".

### Changed

- Argument validation tightened: `fit --parallel` is 1..=256, `logs
  --lines` ≥ 1, `suggest --limit` 1..=40.
- CI: one macOS runner builds both darwin targets — the earlier release
  attempts died when the arm64 hosted runner couldn't be acquired ("job not
  acquired … capacity constraints"); fewer acquisitions, same artifacts.

## [0.1.1] — never published

Windows cross-compile fix (`std::os::unix::fs::MetadataExt` use gated behind
`#[cfg(unix)]` in storage). The tag built clean on all five targets but the
release was never published (artifact-collection shell bug, fixed in the
same window). Superseded by 0.1.2.

## [0.1.0] — tag never published

Initial tag; linux/macOS built, windows failed on the unix-only metadata
call (fixed in 0.1.1). Full feature history below.

---

# Engineering log (pre-release development)

### UX round 21 — For-You evaluation ~5× faster

- The For-You evaluation fetched ~56 candidate pages **sequentially**
  (45–60 s on a cold cache). Candidate pages/trees are now fetched
  **8-way concurrent** (tokio JoinSet + semaphore) and scored as they
  land — **~12 s cold**, instant warm from cache. Same ranking verified
  (phi3:latest 77 → …).

### UX round 20 — hub polish: For-You depth, clickable title, HF file cards

- **For-You pool is 40 models** (was 15) and scrolls with j/k/wheel/click.
- **HF files get full per-file cards** in the details pane: params (est from
  size), size, (est) tok/s GPU+CPU, (est) %VRAM, sub-agents — ctx shows the
  honest values (unknown on HF; the GPU-fit suggestion still computed).
- **The Hub title controls are clickable**: [b]rowse, [f]or you, e
  re-evaluate, [o] ollama, [h] hf — each maps to its key equivalent, so the
  whole Hub is drivable by mouse. Title segments highlight the active
  mode/source.
- Fixed a stale-geometry edge: clicking during the "evaluating…" phase hit
  the previous pane's leftover rect instead of doing nothing.

### UX round 19 — hub fixes: For-You clicks, HF in suggestions, HF arrows

- **Clicks now select in For You** — the mouse handler moved the hidden
  browse selection instead of the suggestion selection; browse and For-You
  both select what you click.
- **For You includes Hugging Face**: the evaluation merges both catalogs
  (ollama + HF, cached) instead of only the tab you were on; HF repos
  contribute their gguf files (0.2–80 GB band, best candidate per family).
  Verified: `audio-cpp/audio.cpp-gguf`, `SC117/Qwen3.8-Flash-Next`,
  `turintech/gemma-4-E2B-it` now scored alongside ollama models.
- **→/← works on HF**: the arrow checked the ollama page cache, which is
  always empty on HF — it now checks the source's own details (file tree).
  Switching source also auto-primes the first entry's details, so → works
  without a ⏎. Title shows the active source in both sub-modes.

### UX round 18 — Hugging Face in the Hub

- **Second Hub source: Hugging Face** (`h` toggles, `o` back to ollama).
  Browse is the public keyless API — GGUF repos ranked by downloads with a
  `dl · likes` popularity line; selecting a repo fetches its file tree
  (recursive, cached 10 min) and lists every `.gguf` with its size; `P`
  pulls `hf.co/<repo>:<file>` through the standard ollama API (native
  direct-GGUF pull). `/` search queries HF too.
- **Robustness fixes surfaced by live testing**: HF repo ids contain `/` —
  the URL encoder was percent-encoding it and HF's router answered
  "Invalid repo name"; `/` is now path-safe. Multi-part weights
  (`-00001-of-00003.gguf`) list per part; parse errors carry the response
  preview instead of a bare type mismatch.
- For-You evaluation stays ollama-catalog based (HF repos lack the
  per-tag context/size rows it scores on).

### UX round 17 — machine suggestions, tag cards, provider column, hw cadence

- **Hub · For You (`f`)**: machine-based model suggestions in a sub-tab.
  `f` evaluates once and SAVES the report for navigation (disk, GPU, RAM,
  CPU), `e` re-evaluates, `b` returns to browse. The top-24 registry models
  are page-scraped (cached 10 min), every tag scored against the machine:
  **(est) tok/s** (GPU + CPU via the memory-bandwidth model), **(est)
  %VRAM**, **FIT** (GPU / MIXED / CPU / NO from VRAM+RAM+disk), and a
  composite **SCORE** (fit 50 + params 30 + speed 20 + ctx 5). Verified
  live on this machine: `phi3:latest` 3.7B → ~61 t/s GPU, 34% VRAM, GPU,
  score 77.
- **Tag cards in browse**: selecting a tag (→ or click) shows a card with
  the model description, params (est from size), that tag's size, (est)
  tok/s, (est) %VRAM, caps (page chips + modalities), the page's real
  **ctx max**, a **ctx suggestion** for this GPU/RAM, and the sub-agents
  line.
- **Browse columns**: MODEL + PROVIDER (description moved into the
  details/cards).
- **Hardware cadence control**: `H` cycles 250/500/1000/2000 ms, applies
  live (the refresher ticks no slower than the cadence), and saves to
  `~/.config/kestrel/tui.toml` (separate file — your config.toml is never
  rewritten). Footer shows the current value.

### UX round 16 — hub scrolling that behaves like a page

- **Tag variants auto-fetch on selection** — a click (or j/k move) now
  populates the details pane's tag list immediately; ⏎ is only needed as an
  explicit re-fetch. A 10-minute tags cache keeps back-and-forth navigation
  from re-hitting the registry. Verified: one click on `nomic-embed-text`
  → tags (3) appear without ⏎; `k` to `llama3.1` → tags (4) follow.

- **Hub wheel-scroll semantics reworked** (the old behavior pinned the
  highlight at the bottom edge on the way down, then walked it back up
  through the whole viewport on the way up — jarring in both directions).
  The Hub list now keeps a manual viewport: **the wheel scrolls the content
  and the highlight holds its screen position** (like a web page with a
  sticky cursor), only dragging the highlight when it would fall out of
  view. `j/k` keep cursor-move semantics with edge-scrolling. Clicks map
  through the window offset, and search/refetch resets the viewport.
  Verified: 20 wheel-downs → 5 up (content moves, highlight holds) → 25 up
  (back at the top, exactly one highlighted row throughout).

### UX round 15 — hub search box, backspace fix

- **Backspace in text inputs worked on some terminals only** (observed:
  fine in VS Code, dead in the user's standalone terminal unless Ctrl was
  held). Root cause chain, fully mapped: terminals sending Backspace as
  `0x08` make crossterm parse it as `Char('h')` + CONTROL (there is no
  0x08→Backspace mapping), so the chord guard ignored it — while the same
  terminal sends `0x7f` for Ctrl+Backspace, which is why THAT worked. The
  chord guard now maps Ctrl+H back to Backspace (its historical byte
  value), keeps real Backspace with stray chords working, and treats the
  Delete sequence (`CSI 3~`) as backspace inside single-line inputs.
  Verified by injecting all three byte flavors: `0x7f`, `0x08`, `CSI 3~`.
- **Clicking while in the `/` filter or Hub `\` search box now dismisses
  the input and applies the click** (select the row you clicked) instead of
  forcing an Esc first.
- **`KESTREL_KEY_DEBUG=1 kestrel top`** appends every key event to
  `~/.local/state/kestrel/keys.log` — the diagnostic path if a terminal
  ever sends yet another encoding.
- **Hub has its own search box (`\`)**: a visible `\ search: …▏` line inside
  the Hub tab — Enter applies a live registry search, Esc cancels, the box
  persists showing the applied query. The global `/` filter is now only for
  the Active Models and Inventory/Storage lists; on Hub it points to `\`.

### UX round 14 — keymap conflicts resolved, contextual guide, mouse support

- **`s` conflict fixed**: services now use `S` start / `x` stop / `R` restart
  on the Servers tab — the global `s` (sort) works everywhere again with no
  guards.
- **`/` scoped honestly**: it filters (and searches, on Hub) only where a
  filterable list exists — Models, Inventory/Storage, Hub. On Slots/GPUs/
  Logs it flashes "nothing to filter on this tab" instead of doing nothing.
- **Contextual footer**: the bottom hint now changes with focus — Models
  (j/k · / · s · l/u · E · p · c · r · q), Inventory (l/u · D · P · m),
  Servers (j/k · S/x/R), Hub (→/← · ⏎ · [/] · P · r) — every key documented
  exactly where it applies; filter mode shows "enter apply · esc cancel".
- **Hub list⇄tags navigation**: `→` focuses the tag list (j/k then moves the
  tag selection), `←` returns to the model list; the details pane shows the
  focus state ("focused" vs "→ focus").
- **Mouse support**: left click selects rows (Models, Inventory, Storage,
  Servers, Hub), switches tabs by clicking their titles, and picks Hub tags;
  the wheel scrolls whichever list is under the cursor. Rendered pane
  geometry (including table scroll offsets) is captured each frame for
  hit-testing; capture is enabled at startup and disabled on exit. Verified
  live by injecting SGR mouse events: row clicks, tab clicks, wheel scrolls.

### UX round 13 — hardware detail, service control, Hub

- **Hardware section grows up**: new `DISK · /` gauge box beside MEM (GPU ·
  CPU · MEM · DISK), and the [4] Hardware table gains OS (pretty name),
  HOST (hostname + kernel) and DISK rows. Root-disk numbers are cached 10 s
  so the FUSE/NTFS statvfs sweep never rides the 1 s TUI tick.
- **Servers are manageable in [4]**: the Servers table is selectable (j/k)
  with `s` start · `x` stop · `R` restart, each behind the confirm modal.
  ollama maps to its systemd unit; kestrel-spawned llama.cpp servers stop by
  SIGTERM (same user, no sudo; start stays "load a model from [1]"); units
  unknown to kestrel say so honestly. When systemd denies the unprivileged
  call, a **sudo password modal** opens (masked `●` input, piped to
  `sudo -S` stdin — never in argv, logs, or flashes; redacted from errors).
  Notably: on this machine polkit's allow_active lets systemctl run without
  a password, so the modal stays dormant here.
- **Hub tab [6]** answers "pull models I don't have": a live searchable
  directory of the ollama registry (`ollama.com/search` scrape, 10-min
  cache, offline curated fallback). j/k browse, `/` search, Enter fetches
  the model's tag variants (live), `[`/`]` pick a tag, `P` pulls it through
  the standard ollama API with the usual confirm modal + progress flash.
  `D` remains local-only by design. Verified live: catalog fetched (200
  models), gemma3 filter, llama3.1 tags (latest/8b/70b/405b), pull modal.
  (Deleted? still local-only — correct, you can't remove what isn't there.)

### UX round 12 — aggressive wordmark

- **ANSI-Shadow block banner** replaces the thin smshadow header: heavy
  solid-block `KESTREL` letterforms (6 rows) with a bold→dim vertical fade
  for depth, over a `═══◆═══  L O C A L   A I   F L E E T   C O N T R O L
  ═══◆═══` tagline. Shown on terminals ≥30 rows (tagline from 33), hidden
  below that so small windows keep their rows.
- **Fix: the banner read "KESTRE!"** — the hand-copied "L" was actually the
  font's `!` glyph (bar-gap-dot instead of stem-base). The banner is now
  rendered from the canonical `ANSI Shadow.flf` (xero/figlet-fonts) and the
  exact output embedded.

### UX round 11 — banner, always-on details pane, GPUs tab redesign

- **ASCII wordmark** (figlet `smshadow`, accent-colored, centered) above the
  GPU/CPU/MEM gauges; hidden on short/narrow terminals where rows matter
  more than art.
- **Always-on details pane**: the Enter-toggled drawer is gone. On ≥100-col
  terminals the right side is a persistent 48-col pane that automatically
  follows the focused selection — Models focus → instance details (params,
  caps, est tok/s, sub-agents included); Inventory/Storage → asset details;
  other tabs → quiet placeholder. Nothing selected → "nothing selected" with
  a how-to hint. Below 100 cols the pane hides (tables keep full width).
- **GPUs & PIDs tab redesigned** into two bordered tables — *Hardware*
  (CPU/MEM/GPU rows with load bars, used/total, temp, power) and *Servers*
  (provider, status glyph, PID, port, bind) — replacing the single loose
  column.
- **Footer gained `esc back`** next to the `/` filter hint; removed the
  obsolete `⏎ details` hint (details are automatic now).

### UX round 10 — modal confirmations for every state-changing key

- **Centered confirmation modals** replace the two-press delete flash: `D`
  (delete, red ⚠ styling + "cannot be undone"), `P` (pull/update),
  `l` (load), `u` (unload/stop server) and `E` (free-all) now all ask first.
  Only `y`/Enter run the action; `n`/Esc cancels; **every other key —
  including `q` and `/` — is swallowed** so a mis-key behind the modal can
  neither quit the TUI nor fire anything. Verified live: all five modals
  render, cancel leaves nothing executed.

### UX round 9 — one row per real model, aliases, inventory management

- **`ls` dropped models with `:unknown` ids** (observed: bonsai-4b vanished —
  both bonsai Q2_0 GGUFs share the non-content-derived canonical id, and the
  CLI's unique-dedupe collapsed them). Dedupe now skips `:unknown` ids, same
  rule as the reconcile merge.
- **Aliases grouped by real weights identity**: ollama tags built from the
  same GGUF share the weights blob even though their manifest digests differ
  (observed: `qwen3-vl-4b:64k` and `:32k` both `FROM sha256-a702ad9a…`).
  `/api/show`'s modelfile FROM line now becomes the asset's content hash —
  same weights = **one inventory row**, all tags listed as `alias` lines in
  the Asset Details drawer. `FROM <model-name>` custom Modelfiles are left
  untouched. Canonical ids are now weights-derived (`gguf:gemma4:Q4_K_M:
  6dd7ac24` = the blob ollama actually loads).
- **Running ollama instances now link to their asset** (reconcile tier 3
  strips the `#suffix` from instance ids — the Model Details drawer shows
  params/caps/est-tok-s for loaded ollama models too).
- **Inventory management keys** (tab [1]/[2]):
  - `D` delete with **two-press confirm** ("⚠ press D again within 6s") —
    ollama tags via `DELETE /api/delete`, loose GGUFs unlinked from disk;
    refuses to delete weights a running instance holds. Logged to the event
    log.
  - `P` pull/update for ollama tags — streams progress into the flash line,
    final "pulled … (N GB)" on completion (no TUI corruption; the CLI
    `kestrel pull` keeps its `\r` progress).

### UX round 8 — richer model/asset details

- **Parameters**: `params` line in both drawers. GGUF sources in priority
  order: `general.parameter_count` (raw), the hi/lo u32 pair, and now
  `general.size_label` (`"4B"`/`"4.3B"`/`"8x7B"` → 56B; observed missing
  parameter_count on Ternary-Bonsai Q2_0). Ollama models get theirs from
  `/api/show` (`details.parameter_count`, `model_info.general.parameter_count`,
  or the `"9.2B"`/`"640M"` string).
- **Estimated decode speed**: `est tok/s ~111 t/s GPU · ~21 t/s CPU (est)` —
  the memory-bound ceiling: effective memory bandwidth ÷ bytes touched per
  token (weights + one KV entry). GPU bandwidth table for common
  RTX 30/40/50, A100/H100/T4/V100 and Apple-M cards (laptop variants honored;
  unknown cards fall back to a conservative 200 GB/s), 0.7 efficiency factor,
  25 GB/s effective CPU path. Clearly labeled **est** — dense-model ceiling;
  MoE reads only active experts and beats it, partial offload lands between.
- **Capabilities & modalities**: `caps` line (tools · thinking · vision ·
  audio-in · …). Two sources: GGUF headers (chat-template analysis for
  tools/thinking/FIM/json-schema; `clip.*`/`vision`/`audio` metadata keys for
  modalities) and ollama's own `/api/show` capability report. Verified live:
  nanbeige `tools · thinking`, qwen3-vl `tools · vision`.
- **Sub-agents honesty**: rendered as what it actually is — parallel serving
  slots. Instance drawer: `sub-agents 4 slot(s) · ~64k ctx each` (ctx splits
  across `-np` slots); asset drawer: `-np` slots share the native ctx.
- **Model Details drawer gains**: params, caps, est tok/s (from the linked
  asset + current GPU) alongside the measured tok/s.

### UX round 7 — honest load failures

- **Loading onto an occupied port silently died**: with 9931 held by a running
  server and 8080 by another service, the port picker's final fallback returned
  9931 anyway → the spawned llama-server hit "couldn't bind HTTP server
  socket" and exited instantly, while kestrel still flashed "started … warming
  up" (observed live: two 4b attempts against a running 9b = two zombies, zero
  rows, "nothing happens"). The picker now bind-tests candidates and falls
  back to an OS-assigned ephemeral port — it can no longer hand out a busy
  port.
- **Dead spawns are reported honestly**: the load path waits ~1.2 s and checks
  the child; an immediate exit becomes a real error containing the last
  `E srv` line from the captured server log (e.g. the bind failure) instead of
  a fake success. Deaths are logged to the event log too.
- **RAM-pressure note**: loading when other llama.cpp instances are already
  running appends "note: N llama.cpp instance(s) already running — expect RAM
  pressure" to the success message.

### UX round 6 — phantom rows, duplicate assets, always-on logs

- **Phantom `sha256-…` llama.cpp rows eliminated (root cause found)**: ollama's
  runner workers are llama.cpp-derived — they answer `/health` + `/props` on an
  ephemeral port, which the llama.cpp adapter probed blind and claimed.
  Observed live: loading any ollama model produced a fake llama_cpp row named
  after the ollama blob (`sha256-5d89…`) that died with it and could not be
  unloaded directly. Fixed three ways: ports owned by ollama processes are
  skipped (`/proc/<pid>/fd` socket-inode attribution + ppid-chain detection),
  and any `/props` model path whose filename is a content-addressed ollama
  blob (`sha256-` + 64 hex) is refused. Verified live: gemma load → exactly
  one Active row, zero `sha256` strings anywhere.
- **Duplicate Inventory rows merged**: raw_dir and the running llama-server
  both parsed the same GGUF, producing two assets with the same name
  (observed with Ternary-Bonsai on load). `reconcile::merge_assets` now
  merges twins by content-derived canonical id, content hash, or canonicalized
  storage path — richer metadata wins, storage paths + provider refs union,
  `:unknown` ids never merge by id (two distinct unparsed files can collide).
- **Logs tab is real and nothing is hidden anymore**: every load/unload/free
  event is appended to `~/.local/state/kestrel/kestrel.log` (XDG-aware,
  `KESTREL_STATE_DIR` override), spawned llama-servers capture their stderr to
  `~/.local/state/kestrel/llama_cpp-<port>.log` (was `/dev/null`), and the TUI
  Logs tab tails all of them + provider logs with OOM/CUDA/error
  classification. `kestrel logs` includes the same sources; file tailing reads
  only the trailing 64 KiB so a multi-MB server log can't slow the 250 ms TUI
  redraw.
- **Storage & Dupes navigation fixed**: j/k/arrows moved the hidden models
  selection on tab 2 (focus check required `tab == 0`), so the highlighted row
  never moved. Inventory and Storage share the selection — `tab <= 1` now.
- **Empty-state text** for the Active Models pane: "no loaded models · press
  [1], pick a model with j/k and load it with `l`" instead of a bare table.
- **CPU model name** displayed: `HostInfo.cpu_model` (from `/proc/cpuinfo`,
  sysinfo fallback, cached) — the CPU gauge box reads `CPU · 13th Gen
  Intel(R)…` and the GPUs & PIDs tab shows the full name.
- **Asset Details drawer wraps**: long canonical ids / provider refs wrap to
  the next line instead of being clipped at the drawer border.

### UX round 4 — llama.cpp control, VRAM truth, discoverability

- **`u` now works on llama.cpp rows**: unloading SIGTERMs the `llama-server`
  process (llama.cpp keeps weights resident until the process exits — there is
  no keep_alive knob; verified 4.1 GB → 0.0 GB live).
- **`l` works for llama.cpp too**: spawns a detached
  `llama-server -m <path> --port <free-config-port>` (`kestrel load <path>
  --provider llama_cpp` from the CLI; binary located via PATH or
  `~/.local/share/llama-cpp/<build>`), reports the warming pid, and re-uses an
  existing instance instead of double-spawning.
- **`l` remembers the last unload**: after `u`, pressing `l` re-loads exactly
  what was just unloaded (previously the fallback picked inventory row 0 —
  observed loading the wrong model).
- **VRAM truth for llama.cpp**: instances now carry their real PID (from /proc
  discovery) and NVML per-process VRAM (observed 0B → 4.1G) — the
  "Ternary-Bonsai is eating my VRAM" question finally has a visible,
  explainable answer, and the provider strip shows `llama.cpp 4.1G`.
- **Ollama's internal llama-server children no longer double-report** as
  llama.cpp instances (parent-cmdline detection removed the confusing
  `sha256-…` blob-path rows).
- **Discoverability**: footer now shows `m models` and
  `[1]+l/u load·unload`; Active column `SLOTS` → `REQ b/t`; Slots tab gained a
  legend line ("slots = parallel request slots, llama-server -np") and uses
  human model names.
- **Enter/drawer per zone**: with tab [1]/[2] focused, `⏎` opens an
  **Asset Details** drawer (canonical id, format, quant, family, ctx, size,
  dupe savings, provider refs) rendered beside the tab list — the Storage &
  Dupes tab shares the same selection.
- **Removed both unused mmproj/CLIP Q8_0 projectors** (~950 MB) per user — the
  running server has no `--mmproj`, confirmed before deletion.

### UX round 3 — refresh, loading from inventory, gauge boxes, repo cleanup

- **`r` refresh was a no-op**: the refresher only honored notifications when
  they happened to interrupt its cadence sleep. Reworked: a notification now
  forces an immediate **full** (hardware + providers) refresh on the next
  iteration — `r` and post-load/unload updates land within one tick.
- **`l` (load) was unusable for unloaded models**: they never appear in the
  Active list, so there was nothing to select. `l`/`u` now operate on the
  **Inventory selection** (tab 1) too — every ollama model on disk is
  loadable/unloadable from the TUI. Selection is per-zone (`j/k` follows the
  focused list; Inventory rows highlight).
- **`m` shortcut** focuses the Active Models pane directly (Tab still cycles).
- **CPU + MEM gauges**: `HostInfo` gained `cpu_usage_pct` (process-global
  sysinfo delta, all three platform collectors populate it). The header is now
  a **row of three bordered gauge boxes — GPU (bar + temp/power) · CPU
  (bar + %) · MEM (bar + used/total)** — 3 columns ≥72 cols, stacked below
  that; a slim status strip beneath carries per-provider VRAM + throughput
  (left) and flash/warnings (right).
- **Repo organization**: removed 8 empty leftover scaffold directories
  (`src/cli/`, `config/`, `daemon/`, `error/`, `main/`, `model/`, `proxy/`,
  `reconcile/`, `tests/fixtures/mocks/`) that sat next to the real `.rs`
  files — the actual module layout is `hw/`, `ops/`, `parsers/`, `providers/`,
  `ui/` directories plus cohesive single-file modules (`cli.rs`, `config.rs`,
  `daemon.rs`, `error.rs`, `model.rs`, `proxy.rs`, `reconcile.rs`).

### Phase 3 — Opt-In Power Features (complete, behind `--features full`)

- **`daemon start` / `stop` / `status`**: `start` spawns a **detached collector
  child** (`kestrel __run`, hidden subcommand, `process_group(0)` — survives
  the parent CLI exit; pidfile liveness verified against `/proc/<pid>/cmdline`
  to defeat pid-reuse false positives). The collector samples VRAM/RAM/loaded
  count/tok/s every `poll_interval_ms` into a bounded **SQLite ring buffer**
  (14-day retention, WAL), detects load/unload/crash events by roster diffing,
  and evaluates threshold alerts (`alerts.vram_high_pct`,
  `alerts.disk_free_min_gb`) with crossing-deduplication + best-effort
  `notify-send`. `stop` SIGTERMs via pidfile. Verified live: samples accrue,
  load events recorded, clean stop.
- **`proxy start [--port] [--ttl]`**: axum router bound to **127.0.0.1 only**.
  `POST /v1/chat/completions` forwards by model name to whichever provider
  serves it; `POST /v1/messages` routes only to Anthropic-dialect providers
  (honest `NOT_IMPLEMENTED` otherwise); `GET /v1/models` aggregates;
  `GET /stats` exposes per-model request/latency/error telemetry persisted to
  `proxy.sqlite3`. **Auto-wake on demand**: an unrouted ollama model is warmed
  via `/api/generate` before forwarding (verified: request for an unloaded
  model took 2.2 s including wake, second request fast). **Idle TTL eviction**:
  ollama models idle beyond `--ttl` are evicted (`keep_alive: 0`, verified with
  a 20 s TTL) and transparently re-wake on the next request.

### Premium TUI pass (dogfooding round 2 — lag, dead shortcuts, layout)

- **Input latency**: keys were polled once per data tick (up to 1 s delay).
  Now a dedicated input thread forwards keycodes instantly; renders happen per
  keypress, per data update, and on a 250 ms heartbeat. **Key→screen < 50 ms**.
- **Render blocking**: the render path awaited a full provider scan every
  tick. Scans now run in a background refresher task and publish snapshots
  over a channel — the UI paints the last known state immediately.
- **Idle CPU: 5–8% → 1%** (SPEC target): NVML handle cached process-wide
  (init was ~20 ms/tick), hardware on the fast tick, provider API probes on a
  3× slower cadence (SPEC §6.B polling discipline), merged into one snapshot.
- **All SPEC footer shortcuts now work**: `j/k/↑/↓/g/G` selection with
  auto-scroll, `s` sort cycle (name/vram/tok/s), `⏎` detail drawer
  (right-hand panel: model, provider, state, vram, ctx, kv, slots, ttl, pid,
  endpoint, integrity + `l/u/c` hints), `l` load / `u` unload / `E` free via
  background tasks with colored flash feedback, `p` ping summary,
  `c` copy (OSC 52 clipboard, zero deps), `r` refresh, `1-5` tabs, `Tab`
  focus, `/` live filter with cursor.
- **Visual polish**: selection rows highlighted, bold column headers, sort
  indicator in the table title, filter cursor (`/nan▏`), drawer with per-field
  layout, flash messages in header + footer, honest "nothing selected" state.
- **Phantom llama-servers killed**: any loopback service answering `/health`
  200 was reported as a model server — now `/props` must expose model
  identity, and the provider breakdown resolves port-suffixed ids
  (`llama_cpp:8098` → `llama.cpp`) and shows human names (`Ternary-Bonsai-2-4B`,
  not `path:/usr/share/...`).

### Dogfooding round (installed-binary walkthrough — 9 bugs found & fixed)

1. **`--jsonl` printed pretty JSON** → now one compact record per line
   (snapshot for `status`; per-model / per-provider streams for `ls` /
   `providers`).
2. **`--csv` was silently ignored** → real CSV everywhere: `status` emits
   `(section, key, value)` rows; `ls` uses the CSV model table;
   `providers --csv` is a full provider matrix.
3. **`ls` filters were parsed but ignored** → wired: `--provider`, `--state`
   (loaded/disk/orphan/corrupt/duplicate), `--format`, `--quant`, `--modality`,
   `--capability`, `--min-size`, `--max-vram`, `--unused-days`, `--group-by
   provider|family|quant` with size rollups, `--unique`/`--all-refs`.
4. **`pull qwen2.5:0.5b` misparsed as provider `qwen2.5`** (first-colon split)
   → only `ollama:` / `hf:` prefixes are routes; bare tags go to ollama.
5. **`free` claimed reclaimed VRAM but evicted 0 models** — the eviction loop
   depended on `LoadedInstance.endpoint_url`, which Ollama instances don't
   carry. Now drives off `GET /api/ps` directly; `free --keep` spares correctly
   (verified: kept model stays Ready).
6. **`Free` dispatch ignored `free_reclaim(keep)`** — called `unload_all()`
   without the spare list. Wired through.
7. **`daemon` was an empty stub** (blank db path, fake "started") → now real:
   `start` creates the SQLite ring buffer (`samples` + `events` schema) and
   writes an initial hardware sample; `status` reports path/sample
   count/retention; 14-day trim on insert.
8. **Ollama assets had `quant: -` and anonymous canonical ids** →
   `details.quantization_level` + `details.family` from `/api/tags` now fill
   quantization, family, and a complete canonical id (`gguf:qwen2:Q4_K_M:…`).
9. **llama.cpp disk assets had no provider refs** → tagged
   `llama_cpp:<port>` so `--group-by provider` attributes them.

### Phase 1 — Read-Only Truth (complete)

- **Canonical schemas** (`model.rs`): `Provider` / `ModelAsset` / `LoadedInstance` /
  `Snapshot` with `schema_version: "1.0"` JSON envelopes, capability bitflags,
  reconciliation-ready ids.
- **Zero-load parsers** (`parsers/`): GGUF binary header parser (magic/version/KV
  metadata, bounded arrays — 100k+ tokenizer vocabs no longer stall reads),
  safetensors JSON header + `config.json` quantization detection (AWQ/GPTQ/FP8/EXL2),
  companion linking (mmproj / LoRA / tokenizer / shards).
- **Provider adapters** (`providers/`): Ollama (`/api/tags`, `/api/ps`, offline
  manifest scan, digest→hash reconciliation), LM Studio (v1→v0 fallback, disk
  layout), llama.cpp (`/health` 503→loading, `/props`, `/slots`, `/proc` cmdline
  + listening-port discovery, config-ports-first probing), vLLM + SGLang
  (Prometheus metrics, auth states), HF Hub cache (env-precedence resolver,
  symlink/Xet handling, unique-byte attribution), LocalAI, Jan, GPT4All, raw
  dirs, custom TOML/exec adapters.
- **Reconciliation engine**: 5-tier ranked matching (digest → path → provider
  ref → alias → unmapped-external), no ghost duplicates.
- **Hardware** (`hw/`): NVML (runtime-loaded, driverless-safe), per-PID VRAM/RSS
  attribution, unattributed-VRAM accounting, mount free-space; lean fast path
  for status/TUI ticks; compile-safe macOS/Windows stubs.
- **Fit calculator** (`hw/fit.rs`): KV-cache math (f16/q8_0/q4_0), layer
  estimation, partial-offload `-ngl` recommendation, OOM verdicts, max safe ctx.
- **CLI surface**: full SPEC §8 command tree, `--table/--json/--jsonl/--csv/
  --compact`, deterministic exit codes 0–5, dynamic shell completions,
  SIGPIPE-safe piping.
- **TUI** (`ui/`): 3-zone adaptive layout (80×24 floor), segmented VRAM bars,
  braille sparklines, status pills, NO_COLOR/256-color fallbacks, panic-safe
  terminal restore.
- **Ops**: 2-stage BLAKE3 dedupe (sampled → confirm), disk breakdown, staleness,
  doctor audit (0.0.0.0 exposure, env conflicts, stale PIDs, broken symlinks),
  bench (TTFT/tok/s percentiles), snippets (env/curl/python), log classification.

### Phase 2 — Control, Hygiene & Benchmarks (complete)

- **Lib target** (`src/lib.rs`): binary is a thin dispatch layer; everything
  usable from `use kestrel::…` (also kills the binary-only dead-code warnings
  and replaces the tests' `#[path]` preambles with normal imports).
- **Lifecycle** (`load`/`unload`/`free`): Ollama `/api/generate` keep_alive
  control, TTL parsing (`15m`/`2h`/`1d`), `options.num_ctx`, load-OOM mapped to
  exit **5** from the server error body, `free` with `--keep` + VRAM/elapsed
  reclaim line, `UnsupportedByProvider` for non-ollama routes (SPEC §5).
- **`pull ollama:<tag>`**: streaming NDJSON progress with percentage; no
  whole-request timeout (multi-GB pulls legitimately run for minutes).
- **Storage hygiene**: `disk` breakdown, `dedupe` 2-stage BLAKE3 with
  `--link --yes` hardlink apply (cross-device skip, managed-blob-store refusal:
  Ollama blobs/manifests + HF cache), `rm` with real reclaimed bytes
  (shared-blob aware) and provider-level `DELETE /api/delete`. Preview is the
  default; `--yes` is the confirmation.
- **`ping`**: positional provider filter, per-instance state matrix
  (ready/loading/auth), exit 0/3/4 per SPEC.
- **`bench` + `compare`**: 3-pass streaming TTFT/tok/s suite against any live
  OpenAI-dialect endpoint, JSON baselines under `~/.config/kestrel/bench/`,
  `compare` matrix resolving metadata from file paths OR provider disk truth.
- **`logs`**: real journald capture (`journalctl -u ollama`), file fallbacks,
  OOM/CUDA/NaN/error classification, `-f` follow for the ollama unit.
- **`env` / `snippet`**: model resolution across live instances (Ollama tag
  extraction from instance ids), curl/Python/env snippets, key material never
  printed.
- **`profile apply/list`** and **`import`** validation wired; **`daemon` /
  `proxy`** subcommands print real status behind `--features full`.

### Phase 2/3 — Control plane & opt-in features (superseded by the section above)

### Performance (measured, this machine)

- `status --compact` warm: **36–66 ms** (SPEC target `< 50 ms`; dominated by
  NVML init variance and slow upstream LocalAI responses).
- `inspect` on a big-vocab GGUF: **10 ms** (was 55 ms before bounded-array fix).
- Release binary: 6.8 MB, no OpenSSL linkage.
- Concurrent provider scans via `JoinSet`; `KESTREL_TIMING=1` phase profiling.

### Verification

- **307 tests, 0 failures** (171 unit + 46 CLI integration + 90 provider mock
  contract tests incl. dependency-free mock HTTP servers).
