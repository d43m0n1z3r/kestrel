# The TUI — `kestrel top`

`kestrel top [--interval 1s]` is the interactive command center (`src/ui/`). Requires
a TTY on stdout — non-interactive invocation is an error, not a blank screen. All
long-running actions (load/unload/delete/pull/service) run in blocking background
tasks; the render path never waits on them, and a `flash` message on the status strip
reports the result (ok for 4 s, error for 6 s).

## Layout

Three zones plus optional extras:

1. **Banner** — ASCII kestrel + tagline, only when the terminal is ≥ 30 rows × 72 cols
   (6–7 rows tall). Purely visual.
2. **Gauge row** — four segmented-bar gauges: `GPU · <card>` (used/total VRAM +
   temperature + watts), `CPU · <model>` (system-wide %), `MEM` (RAM), `DISK · /`
   (root filesystem). Terminal narrower than 72 cols: the gauges stack vertically.
3. **Status strip** — per-provider loaded VRAM (`ollama 12.1 GB · llama.cpp 4.0 GB`),
   aggregate tok/s when generating, and flash messages or warnings on the right.
4. **Content** — the active-models table on top, tabs below. Terminal ≥ 100 cols adds
   a **details pane** (48 cols, right): full asset card (format, quant, family, params,
   ctx max, capability summary incl. mmproj-derived vision, est tok/s, sub-agent slot
   math, size + dedupe savings, provider refs) or the selected instance's details.
5. **Hint bar** — one line of contextual keys for the current focus/tab (replaced by
   the flash message while one is active). Hidden below 24 rows.

Modals (centered, rounded borders): **confirm** (`y`/Enter confirm, `n`/Esc cancel;
danger-styled for deletes) and **sudo password** (masked `●` buffer, Enter submit,
Esc cancel — the buffer is never logged or echoed).

## Tabs

`1`–`6` (or clicking a tab title):

| Key | Tab | Content |
|---|---|---|
| `[1]` | **Inventory** | Every model on disk: name, provider refs, format, quant, size, integrity. Substring filter via `/`; `l`/`u`/`D`/`P` operate on the selection |
| `[2]` | **Storage & Dupes** | Storage breakdown + duplicate groups; same load/unload/delete/pull keys; the details pane shows per-row storage detail |
| `[3]` | **Slots** | Parallel request slots per loaded instance |
| `[4]` | **GPUs & PIDs** | Detected runtimes/servers with status, ports, versions, per-PID VRAM/RSS attribution. `S`/`x`/`R` = systemctl start/stop/restart (sudo modal when needed); `x` on llama.cpp SIGTERMs the servers |
| `[5]` | **Logs** | Unified event + server + provider log tail with OOM/CUDA/error highlighting |
| `[6]` | **Hub** | Model catalogs + suggestions (see below). First entry auto-fetches tag variants |

Opening tab 6 (key or click) triggers a hub search automatically when no results are
cached yet.

## Full keymap

**Global**

| Key | Action |
|---|---|
| `q` / Esc / Ctrl+C | quit (Ctrl+C also handled via the signal handler) |
| Tab | cycle focus: header → models list → tabs zone |
| `m` | focus the models list from anywhere |
| `/` | filter (models list + inventory/storage tabs; other tabs flash a hint — the hub uses `\`) |
| `r` | force refresh (hub tab: refetch the catalog) |
| `j`/`k`, arrows | move selection (list-aware: inventory rows, servers, hub list/tags/suggest) |
| `g`/Home, `G`/End | jump to first/last row |
| `s` | cycle sort: name → vram → tok/s (models list; resets selection to top) |
| `H` | cycle hardware refresh cadence: 250 → 500 → 1000 → 2000 ms (wraps); saved to `tui.toml` |
| `c` | copy the selected model's ollama tag to the clipboard (OSC 52) |
| `p` | ping: flash a one-line provider health summary |
| `E` | confirm-evict ALL loaded models (`free`) |

**Models list + inventory/storage tabs**

| Key | Action |
|---|---|
| `l` | confirm-load the selection (ollama tag or llama.cpp path; falls back to the last unloaded item) |
| `u` | confirm-unload ("Stop server + unload" for path-based instances) |
| `D` | confirm-delete from disk (inventory tabs; refuses while the model is loaded) |
| `P` | confirm-pull (ollama-tagged assets only) |

**Tab [4] — servers** (when focused)

| Key | Action |
|---|---|
| `S` / `x` / `R` | start / stop / restart the selected provider's service (confirm modal; sudo password modal on failure) |

**Tab [6] — Hub**

| Key | Action |
|---|---|
| `\` | open the hub search box (Enter applies, Esc cancels) |
| `o` / `h` | switch source to ollama / Hugging Face and search |
| `b` | back to Browse mode (from For-You) |
| `f` | For-You mode: scored suggestions for this machine (fetches once, caches) |
| `e` | re-evaluate suggestions |
| Enter | fetch tag/file variants for the selected model |
| `→` / `←` | move focus between the model list and the tag pane (`→` flashes a hint if tags aren't fetched yet) |
| `[` / `]` | previous / next tag |
| `P` | confirm-pull the selected model (or selected tag in Browse mode; in For-You it pulls the suggested model) |
| `j`/`k`, scroll | move; scrolling the hub list auto-fetches tag variants as the selection lands on new models |

Moving the hub selection also triggers a background tag fetch when the highlighted
model has none cached — the right pane fills in without blocking input.

## Mouse support

Mouse capture is enabled on start and disabled on exit (panic-safe restore):

- **Tab titles** — click to switch tabs (opening Hub triggers the auto-search).
- **Rows** — click selects: models list, inventory, storage, servers, hub list, hub
  tags (clicking a tag also focuses the tag pane).
- **Scroll wheel** — scrolls the pane under the cursor (models, inventory, storage,
  servers, hub list/suggest).
- **Hub title shortcuts** — clickable header chips that dispatch the corresponding hub
  key.
- Clicking anywhere while a text input is open (filter / hub search) closes it.

## Input quirks the code handles

- **Backspace**: terminals emit `0x7f` (crossterm `Backspace`) or `0x08`
  (`Ctrl+H`). The key handler maps `Ctrl+H` → `Backspace` so editing works in both,
  and `Delete` also pops the buffer (CSI `3~` arrives as `Delete`).
- **Ctrl+C** quits even inside modals and text inputs (checked before every other
  handler).
- **Modifier-swallowed keys**: keys with Ctrl/Alt/Super modifiers other than the two
  cases above are ignored, so tmux prefixes and accidental chorded presses don't
  trigger actions.
- **Key-repeat spam**: only `KeyEventKind::Press` events are handled (Windows sends
  release events too).
- **`KESTREL_KEY_DEBUG=1 kestrel top`** appends every key event
  (`kind/code/modifiers`) to `~/.local/state/kestrel/kestrel.log` (tag `[key]`) for
  debugging terminal quirks.

## Polling discipline

The refresher task decouples hardware telemetry from provider scans:

- **Hardware tick** — every `hw_ms` (from `tui.toml`, default 1000, cycle with `H`):
  lean hardware collect only (NVML memory + RAM, no disk sweep, no RSS walk) and an
  immediate re-render.
- **Provider cadence** — every `max(3 × --interval, 1.5 s)`: full provider scans
  (all adapters, reconciled into models + loaded instances).
- **`r`** forces both immediately (`refresh.notified()`); the loop's sleep is
  `clamp(interval, ≥100 ms, ≤ hw_ms)`.
- Root-disk stats are additionally cached 10 s inside the hardware layer (FUSE/NTFS
  sweeps are the dominant latency and must never ride the fast tick).

## Colors & fallbacks

- `NO_COLOR` env (or `--no-color` for other commands) selects the plain theme.
- The theme detects 256-color support and falls back to the basic 16-color palette;
  provider accent colors (gauges, status strip) degrade accordingly.

## TUI preferences: `~/.config/kestrel/tui.toml`

Persisted TUI prefs live in their own file — **saving a preference never rewrites the
user's hand-authored `config.toml`**:

```toml
# kestrel TUI preferences (managed: `H` in the TUI cycles hw_interval_ms)
[tui]
hw_interval_ms = 1000
```

- Valid values snap to the nearest of `250 | 500 | 1000 | 2000` ms on load.
- `H` cycles forward (wrapping to 250 after 2000), applies immediately
  (`HW_MS` atomic read by the refresher each loop), and saves — a failed save still
  applies in-session but flashes the error.
