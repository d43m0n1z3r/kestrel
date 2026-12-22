# Hardware telemetry & the fit calculator

How kestrel reads your machine (`src/hw/`) and how it predicts whether a model fits
before you load it (`src/hw/fit.rs`).

## Hardware collectors

`hw::collector()` returns a per-platform `HardwareCollector`:

| Platform | Module | Status |
|---|---|---|
| Linux | `hw/linux.rs` | **Primary.** NVML + `/proc` + sysinfo |
| macOS | `hw/macos.rs` | RAM/CPU/disk/per-PID RSS via sysinfo. `gpus: []` — no Metal/IOKit GPU memory yet (Apple unified memory shows up under RAM) |
| Windows | `hw/windows.rs` | NVML + sysinfo (RAM, RSS, disks). Not yet exercised in CI beyond compilation |
| Other | `NullCollector` | Returns a default (empty) snapshot |

Everything degrades gracefully: a machine with no NVIDIA driver yields a valid snapshot
with `gpus: []` — NVML init failure is cached process-wide (`Mutex<Option<Nvml>>`) and
never crashes startup. The NVML handle is cached because init costs ~20 ms per call,
which at a 1 s TUI tick would be 2% CPU by itself.

### What a full `collect()` gathers

`kestrel hw` and the TUI header use two paths:

- **Full** (`collect()`): everything below, including the `/proc` RSS walk and the
  mount statvfs sweep.
- **Lean** (`collect_lean()`): NVML (name + memory only, no temperature/power
  round-trips) + RAM + cached root disk. Used by `status`, `ls`, `providers`, and TUI
  hardware ticks — the mount sweep is the dominant latency on FUSE/NTFS mounts and is
  skipped entirely.

| Datum | Linux source |
|---|---|
| GPU name / VRAM used+total | NVML (`nvml_wrapper`) |
| GPU temperature / power | NVML (full path only; `None` in lean) |
| Per-PID, per-GPU VRAM | NVML `running_compute_processes` (`UsedGpuMemory::Used`; `Unavailable` entries skipped) |
| Per-PID RSS | `/proc/<pid>/statm` field 2 × 4096 (max 2048 processes per snapshot; ~0-page kernel threads recorded as-is) |
| RAM used/total, CPU usage | sysinfo (CPU usage needs two refreshes over time — a process-global `System` accumulates the delta, so the first reading is 0 and later ticks converge) |
| CPU model | `/proc/cpuinfo` `model name` (sysinfo fallback elsewhere); cached forever |
| OS / hostname / kernel | sysinfo, cached |
| Root disk used/total | sysinfo, cached 10 s (must not ride the 1 s tick) |
| Per-mount free space | sysinfo `Disks` filtered by a `/proc/self/mounts` allow-list: pseudo-filesystems skipped (proc, sysfs, tmpfs, squashfs, overlay, …), devices deduped (bind mounts drop out), octal escapes decoded (`\040` → space) |

macOS/Windows use sysinfo for RSS and disk free (macOS has a `vm_stat` line parser for
future wire-memory reporting; Windows normalizes mount keys like `C:\` → `C:`).

## Per-PID attribution and unattributed VRAM

`HardwareSnapshot.pid_memory` holds:

- `rss: BTreeMap<pid, bytes>` — every process.
- `vram: BTreeMap<pid, BTreeMap<gpu_index, bytes>>` — only NVIDIA compute processes.

`unattributed_vram_bytes` = per GPU, `vram_used − Σ(attributed)`, saturating (a stale
NVML sample can report more attributed than used; that clamps to 0, never underflows).
This is the memory held by processes kestrel cannot map to any `LoadedInstance` —
zombie workers, browsers with CUDA contexts, crashed inference servers. The TUI
surface it as its own line; it's the "where did my VRAM go" answer.

Known limitation (documented in `hw/linux.rs` TODO): AMD ROCm
(`/sys/class/drm/card*/device/mem_info_*`) and Intel DRM `fdinfo` per-PID attribution
are not implemented yet. RSS on non-4K-page kernels (64K-page aarch64) would overcount
16× — accepted as a documented limitation rather than pulling libc.

---

## The fit calculator (`src/hw/fit.rs`)

`kestrel fit` answers "can I load this?" before touching anything:

```
total ≈ weights + KV(ctx, layers, n_kv, d_head, kv_dtype) × parallel + compute + projector
```

- **weights** = the file's on-disk size (`apparent_bytes`). Quantized bytes on disk ≈
  weights in VRAM; accepted approximation.
- **compute buffer** = 512 MiB per parallel slot (CUDA graphs, activations, workspace;
  real values range 200 MiB–2 GiB, this is a sane middle).
- **projector** = sum of `mmproj` companion files (vision projectors load alongside the
  weights; tokenizer companions do not count).
- All arithmetic saturates; f64→u64 casts are NaN/∞-safe.

### KV-cache math

KV bytes per context token (all parallel slots included):

```
kv/token = 2 (K+V) × n_kv_heads × d_head × layers × bytes_per_elem × parallel
```

| Term | Value | Rationale |
|---|---|---|
| `layers` | `round(sqrt(param_b) × 8)`, floor 4 (fallback 24 when param count unknown) | Tracks the real depth curve tolerably: 0.5B→6, 1B→8, 3B→14, 7B→21, 13B→29, 70B→67 (real llama-family: 6/16/26/32/40/80) |
| `d_head` | 128 | Dominant head width across modern families |
| `n_kv_heads` | 8 | GQA is the modern default; non-GQA models are *underestimated* by this — accepted and documented |
| `bytes_per_elem` | f16 = 2.0 · q8_0 = 1.0 · q4_0 = 0.5625 | q4_0 stores 32 elements in 18 bytes (32×4-bit + 2-byte fp16 scale) = 0.5625 B/elem. `--kv-quant` accepts exactly `f16|q8_0|q4_0`; anything else (`q5_k`, …) is an arg error |

**Fallback when the param count is unknown** (e.g. a bare file with no GGUF metadata):
KV ≈ `apparent_bytes × 0.12 × (ctx / 8192)` — a mid-size transformer holds roughly 12%
of its weight bytes in KV per 8K context.

`ModelAsset` does not expose GGUF tensor metadata, so these are heuristic geometry
approximations by design; they are order-of-magnitude honest, not exact.

### Verdicts

Given `free_vram` / `free_ram` (in the CLI path these are passed as effectively
unbounded, so the verdict is driven by the total; the TUI passes real numbers — see
below):

1. `FullGpu` — `total ≤ free_vram`.
2. `PartialOffload { recommended_ngl }` — VRAM can't hold everything, but
   `total ≤ free_vram + free_ram` and `ngl > 0`. `ngl = trunc(layers ×
   free_vram/total)`: llama.cpp offloads layers roughly proportionally, so the VRAM
   fraction of the total footprint drives the `-ngl` recommendation (truncation keeps
   `ngl < layers` whenever fraction < 1).
3. `CpuOnly` — `total ≤ free_ram` but no VRAM help.
4. `OomRisk` — doesn't fit anywhere. **Exit code 5.**

`max_safe_ctx` (also reported): the largest context where fixed costs (weights +
compute + projector) plus KV fit entirely in free VRAM — closed form
`(free_vram − fixed) / kv_per_token`, capped at the model's native context window,
`None` when fixed costs alone exceed VRAM.

Human output: `fit: PartialOffload { recommended_ngl: 18 } | est 12.40 GB | kv 2.10 GB`;
`--json` emits the full `FitReport` (verdict, total_estimate_bytes, kv_cache_bytes,
free_vram/free_ram, max_safe_ctx).

### Decode-speed estimate ("est tok/s")

`estimate_speed()` gives the memory-bound ceiling for **dense** models:

```
tok/s ≈ effective bandwidth ÷ (weight bytes + one f16 KV entry per token)
```

- GPU bandwidth from a small per-card table (4090 1008 GB/s … 4050 192 GB/s, H100 3350,
  A100 1555, Apple M-series 68–120 GB/s; laptop 4060/4070 use the 256-bit-bus numbers).
  Unknown cards fall back to a conservative 200 GB/s. llama.cpp decode reaches ~60–80%
  of theoretical bandwidth on measured GPUs → efficiency factor 0.7.
- CPU path: 25 GB/s effective (dual-channel DDR4/DDR5 laptop incl. kernel overheads —
  deliberately not the theoretical bus speed).

MoE models read only their active experts and beat this estimate; partial offload lands
between the GPU and CPU numbers. UIs label it `est` for a reason.

### Honest caveats

- **Remote models are scored from catalog sizes.** When `fit <model>` resolves through
  the Hub catalogs (ollama library page / HF tree), the synthetic asset gets
  `param_count_b = size_bytes / 6.0e8` — i.e. a ~Q4 **bytes-per-param estimate of
  ~0.6 B/param** — and no true tensor geometry. Every downstream number (layers, KV,
  tok/s) inherits that approximation. Locally parsed GGUF files carry real metadata and
  are correspondingly more accurate.
- The 512 MiB compute buffer, layer-depth curve, and `n_kv_head = 8` are heuristics;
  the doc comments in `fit.rs` state each one's measured bias.
- Ollama's own allocator may refuse a load the calculator passed (fragmentation,
  vision towers); `load` maps an ollama OOM body to exit 5 regardless of what `fit`
  said.

### Where fit is used

- `kestrel fit` (CLI, exit 5 on OomRisk).
- The TUI details pane: "est tok/s" line, sub-agent slot math (`ctx/4` per `-np` slot).
- `kestrel suggest` / Hub "For You": per-candidate GPU/CPU tok/s estimates and fit
  classification (`GPU` / `MIXED` / `CPU` / `NO`) — see `docs/operations.md` for the
  scoring.
