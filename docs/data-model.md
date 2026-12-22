# Data Model

Everything kestrel reports is expressed in the canonical schemas of
`src/model.rs` and reconciled by `src/reconcile.rs`. This document describes
both **as implemented** — field names here are the exact `--json` keys.

## The Snapshot envelope

Every snapshot-producing command (`status`, and by extension `ls`,
`providers`) emits a versioned envelope:

```rust
pub struct Snapshot {
    pub schema_version: String,   // "1.0" (SCHEMA_VERSION)
    pub generated_at:   DateTime<Utc>,
    pub host:           HostInfo,
    pub providers:      Vec<Provider>,
    pub models:         Vec<ModelAsset>,
    pub loaded:         Vec<LoadedInstance>,
    pub warnings:       Vec<String>,
}
```

`warnings` is the degradation channel: an unreachable provider or a failed
hardware collect lands here (with a default/empty value in its place) instead
of failing the snapshot. CLI exit code reflects this: `0` clean, `3` degraded.

A real (abridged) `kestrel status --json` envelope:

```json
{
  "schema_version": "1.0",
  "generated_at": "2026-12-22T12:30:41.602391Z",
  "host": {
    "os": "Fedora Linux 43 (Kernel 6.12)",
    "gpus": [
      {
        "index": 0,
        "name": "NVIDIA GeForce RTX 4050",
        "vram_used_bytes": 2390753280,
        "vram_total_bytes": 6442450944,
        "temperature_c": 44,
        "power_watts": 17
      }
    ],
    "ram_used_bytes": 9126805504,
    "ram_total_bytes": 16642998272,
    "cpu_usage_pct": 12.4,
    "cpu_model": "Intel i7-13620H",
    "os_name": "Fedora Linux 43",
    "hostname": "laptop",
    "kernel": "6.12.8",
    "disk_used_bytes": 412316860416,
    "disk_total_bytes": 1024188434432
  },
  "providers": [
    {
      "id": "ollama",
      "kind": "ollama",
      "status": "running",
      "version": "0.12.6",
      "pid": null,
      "bind_addr": "127.0.0.1",
      "port": 11434,
      "base_urls": ["http://127.0.0.1:11434"],
      "api_dialects": ["ollama", "openai"],
      "auth_enabled": null,
      "capabilities": 319
    }
  ],
  "models": [
    {
      "canonical_id": "gguf:qwen3:Q4_K_M:deadbeef",
      "display_name": "qwen3:14b-q4_K_M",
      "provider_refs": [
        {
          "provider_id": "ollama",
          "kind": "ollama",
          "local_ref": "qwen3:14b-q4_K_M",
          "quantization": "Q4_K_M"
        }
      ],
      "storage_paths": [
        "/usr/share/ollama/.ollama/models/manifests/registry.ollama.ai/library/qwen3/14b-q4_K_M",
        "/usr/share/ollama/.ollama/models/blobs/sha256-deadbeef..."
      ],
      "family": "qwen3",
      "architecture": "qwen3",
      "param_count_b": 14.8,
      "format": "gguf",
      "quantization": "Q4_K_M",
      "apparent_bytes": 8500000000,
      "unique_bytes": 8500000000,
      "content_hash": "deadbeef...",
      "dedupe_group_id": null,
      "context_max": 40960,
      "modalities": ["text"],
      "capabilities": ["tools", "thinking"],
      "companion_files": [],
      "license": null,
      "integrity_status": "ok",
      "last_modified": "2026-11-02T09:14:00Z",
      "last_used_at": null
    }
  ],
  "loaded": [
    {
      "instance_id": "ollama:qwen3:14b-q4_K_M#deadbeef...",
      "provider_id": "ollama",
      "model_asset_id": "gguf:qwen3:Q4_K_M:deadbeef",
      "pid": null,
      "state": "ready",
      "vram_bytes": 6100000000,
      "ram_bytes": 8500000000,
      "gpu_split_pct": null,
      "gpu_indices": [],
      "ctx_configured": 32768,
      "kv_cache_bytes": null,
      "slots_total": null,
      "slots_busy": null,
      "keep_alive_expires_at": "2026-12-22T13:30:00Z",
      "prompt_tps": null,
      "gen_tps": 61.2,
      "ttft_ms": null,
      "queue_depth": null,
      "uptime_sec": null,
      "endpoint_url": null
    }
  ],
  "warnings": []
}
```

Note: `capabilities` is a `u32` bitfield serialized transparently (see
[Capability bitflags](#capability-bitflags)), so it appears as an integer in
JSON, not a list.

## Core structs

### `Provider` — live discovery result

| Field | Type | Meaning |
|-------|------|---------|
| `id` | `String` | Stable instance id: `ollama`, `llama_cpp:9931`, `hf_cache`, a custom adapter id, … |
| `kind` | `ProviderKind` | Which backend family. |
| `status` | `ProviderStatus` | `running`, `stopped`, `degraded`, `auth_required`, `unreachable`. |
| `version` | `Option<String>` | Reported version (ollama `/api/version`), if any. |
| `pid` | `Option<u32>` | Only when discoverable from `/proc`. |
| `bind_addr` | `Option<String>` | Actual bind IP — `doctor` flags `0.0.0.0` binds as a security warning. |
| `port` | `Option<u16>` | — |
| `base_urls` | `Vec<String>` | Usable HTTP roots. |
| `api_dialects` | `Vec<ApiDialect>` | `openai`, `anthropic`, `ollama`, `native`. |
| `auth_enabled` | `Option<bool>` | Whether an API key is required (presence only — never the key). |
| `capabilities` | `Capability` | Bitflags for what kestrel can do through this provider. |

### `ModelAsset` — disk truth

One logical model as it exists on disk (parsed header-only, weights never
read):

| Field | Type | Meaning |
|-------|------|---------|
| `canonical_id` | `String` | `<format>:<family>:<quant>:<hash8>` — see [Canonical identity](#canonical-identity). |
| `display_name` | `String` | Human label (ollama tag, repo id, filename). |
| `provider_refs` | `Vec<ProviderRef>` | Every provider that knows this asset — the multi-provider link set. |
| `storage_paths` | `Vec<PathBuf>` | Manifest + blob/shard paths. |
| `family` / `architecture` | `Option<String>` | From GGUF metadata or provider API. |
| `param_count_b` | `Option<f64>` | Parameters in billions. |
| `format` | `ModelFormat` | `gguf`, `safetensors`, `mlx`, `onnx`, `pth`, `ckpt`, `bin`. |
| `quantization` | `Option<String>` | e.g. `Q4_K_M`, extracted from tags/headers. |
| `apparent_bytes` | `u64` | Logical size. |
| `unique_bytes` | `u64` | True disk footprint after hardlinks/shared blobs. |
| `content_hash` | `Option<String>` | Sampled BLAKE3 (3 chunks) or provider SHA-256 digest. |
| `dedupe_group_id` | `Option<String>` | Shared id for byte-identical files. |
| `context_max` | `Option<u64>` | Native context window (omitted for non-LLM modalities). |
| `modalities` | `Vec<Modality>` | `text`, `vision`, `embed`, `rerank`, `audio_stt`, `audio_tts`, `image`. |
| `capabilities` | `Vec<ModelCapability>` | `tools`, `thinking`, `fim`, `json_schema`. |
| `companion_files` | `Vec<Companion>` | mmproj projectors, LoRA adapters, tokenizer/config files, shards (kind + path + bytes). |
| `license` | `Option<String>` | When discoverable. |
| `integrity_status` | `IntegrityStatus` | `ok`, `incomplete`, `corrupt`, `missing_shard`, `broken_symlink`. |
| `last_modified` / `last_used_at` | `Option<DateTime<Utc>>` | Filesystem mtime; usage when the provider reports it. |

### `LoadedInstance` — runtime truth

| Field | Type | Meaning |
|-------|------|---------|
| `instance_id` | `String` | Unique runtime handle. Conventions (see reconciliation): `ollama:<tag>#<digest>`, `path:<model path>` for llama.cpp, `<provider>:<id>` for OpenAI-dialect probes. |
| `provider_id` | `String` | Owning `Provider.id`. |
| `model_asset_id` | `Option<String>` | Linked `ModelAsset.canonical_id`. **`None` = external/unmapped — by design, never a ghost duplicate.** |
| `pid` | `Option<u32>` | From `/proc` discovery where possible (llama.cpp; ollama reports no per-model pid). |
| `state` | `InstanceState` | `loading`, `ready`, `busy`, `idle`, `evicting`, `error`. |
| `vram_bytes` / `ram_bytes` | `u64` | Measured (NVML per-PID) or provider-attributed memory. |
| `gpu_split_pct` | `Option<f32>` | 0..=100 residency in VRAM. |
| `gpu_indices` | `Vec<u32>` | Which GPUs hold it. |
| `ctx_configured` | `Option<u64>` | Context window the server was started with. |
| `kv_cache_bytes` | `Option<u64>` | When measurable. |
| `slots_total` / `slots_busy` | `Option<u32>` | llama.cpp `/slots`. |
| `keep_alive_expires_at` | `Option<DateTime<Utc>>` | ollama `expires_at` — powers unload-time estimates. |
| `prompt_tps` / `gen_tps` / `ttft_ms` | `Option<f64>` | Throughput metrics when the provider exposes them. |
| `queue_depth` / `uptime_sec` | `Option<u32>` / `Option<u64>` | — |
| `endpoint_url` | `Option<String>` | Instance endpoint for bench/snippet. |

### `ProviderRef`

The link between an asset and a provider store:

| Field | Meaning |
|-------|---------|
| `provider_id` | e.g. `ollama`, `llama_cpp:9931`. |
| `kind` | `ProviderKind` for badge rendering. |
| `local_ref` | Provider-local handle: ollama tag (`qwen3:14b-q4_K_M`), LM Studio `publisher/model`, HF repo id, a raw path. |
| `quantization` | Quant as reported by *this* provider — may differ per ref for the same weights. |

## Enums

All enums serialize `snake_case`.

| Enum | Variants | Notes |
|------|----------|-------|
| `ProviderKind` | `ollama`, `lmstudio`, `llama_cpp`, `vllm`, `sglang`, `localai`, `jan`, `gpt4all`, `hf_cache`, `raw_dir`, `custom` | `label()` gives the short badge (`llama.cpp`, `hf`, `raw`). |
| `ProviderStatus` | `running`, `stopped`, `degraded`, `auth_required`, `unreachable` | 401/403 probes map to `auth_required`, never crash the scan. |
| `ApiDialect` | `openai`, `anthropic`, `ollama`, `native` | Drives the proxy router and `kestrel snippet`. |
| `ModelFormat` | `gguf`, `safetensors`, `mlx`, `onnx`, `pth`, `ckpt`, `bin` | Parsers dispatch on magic bytes; extensions map via `format_from_extension`. |
| `Modality` | `text`, `vision`, `embed`, `rerank`, `audio_stt`, `audio_tts`, `image` | e.g. ollama `clip` family → `vision`. |
| `ModelCapability` | `tools`, `thinking`, `fim`, `json_schema` | From provider APIs (ollama `/api/show` capabilities). |
| `IntegrityStatus` | `ok`, `incomplete`, `corrupt`, `missing_shard`, `broken_symlink` | Unparseable files become `corrupt` assets with forensics — they are reported, not hidden. |
| `InstanceState` | `loading`, `ready`, `busy`, `idle`, `evicting`, `error` | `glyph()` → TUI pill: `◐ ● ▲ ○ ◌ ✕`. |
| `CompanionKind` | `mmproj`, `lora`, `tokenizer`, `config`, `shard` | Sidecar files tracked alongside weights. |

### Capability bitflags

`Provider.capabilities` is a `u32` bitfield (`#[serde(transparent)]`, so JSON
stays compact):

| Bit | Flag | Meaning |
|-----|------|---------|
| 0 | `LIST_DISK` | Can enumerate on-disk models |
| 1 | `LIST_LIVE` | Can enumerate loaded models |
| 2 | `LOAD` | Can load a model |
| 3 | `UNLOAD` | Can unload a model |
| 4 | `PULL` | Can download |
| 5 | `DELETE` | Can delete from the store |
| 6 | `METRICS` | Exposes metrics (e.g. Prometheus) |
| 7 | `SLOTS` | Exposes slot info (llama.cpp) |
| 8 | `LOGS` | Has discoverable logs |

⚠️ Capability bits are what a provider *claims*; the actual load/unload
routing currently supports ollama and llama.cpp only (see
[architecture.md](architecture.md#the-provideradapter-contract)).

## Canonical identity

```rust
pub fn canonical_id(format, family, quantization, content_hash) -> String
// "<format>:<family>:<quant>:<hash8>"
// e.g. "gguf:qwen3:Q4_K_M:deadbeef"
```

`hash8` is the first 8 hex chars of the sampled BLAKE3 content hash (or the
provider's SHA-256 digest). Anything missing becomes the literal string
`unknown`.

**The `:unknown` rule.** An id containing `:unknown` is *not content-derived*
(parse failed / no hash available), and two distinct files can carry the same
one. Therefore:

- `:unknown` assets are **never deduped by id** (in `merge_assets` and in the
  `ls --unique` view).
- They can still merge via stronger keys — content hash or canonicalized
  storage path.
- Their *loaded instances* still link by path/ref matching as usual.

This rule exists because it was observed live: two distinct Ternary-Bonsai
Q2_0 GGUFs collapsed to one row when deduped by their shared
`gguf:...:unknown` id.

## Reconciliation engine (`src/reconcile.rs`)

Reconciliation merges disk truth + runtime truth with **no ghost duplicates**.
It runs in two steps.

### Step 1 — `merge_assets`

Multiple adapters see the same file (raw_dir scans `~/models`; the running
llama-server re-reports its `-m` path), so duplicate assets are merged before
matching. Matching keys, strongest first:

1. **Canonical id** — unless it contains `:unknown` (see above).
2. **Content hash** — exact match on `content_hash`.
3. **Canonicalized storage path** — `path.canonicalize()` resolves symlinks
   (critical for the HF cache, where snapshots are symlinks into blobs).

Merge semantics (`merge_into`): fill any field that's `None` from the other
side (a content-hashed parse beats a corrupt synthetic twin;
`integrity_status` upgrades to `Ok` when the other side parsed cleanly),
take `max` of sizes, keep the longer `display_name`, and **union** storage
paths and provider refs. Distinct models are never merged — matching requires
an exact shared key.

### Step 2 — ranked instance↔asset matching

Every `LoadedInstance` is linked to its `ModelAsset` through tiers, first
match wins:

| Tier | Key | How it works |
|------|-----|--------------|
| 0 | Pre-set link | If the instance already carries `model_asset_id` (e.g. set by an earlier phase), validate it against the merged list. |
| 1 | Content digest | The instance id's `#<hash>` suffix (`ollama:tag#deadbeef…`) is matched against `content_hash` — exact, then prefix. |
| 2 | Resolved path | `instance_id = "path:<model path>"` (llama.cpp); the path is canonicalized to resolve symlinks and matched against `storage_paths`. |
| 3 | Provider ref | `instance_id` matched against `<provider_id>:<local_ref>` keys; an ollama-style `#suffix` is stripped first. |
| 4 | Alias | Declared in the module header as part of the ranked strategy, **not yet implemented** — no alias matching exists in code today. |
| 5 | Unmapped fallback | No match → `model_asset_id = None`, instance kept and listed in `ReconcileReport.unmapped`. |

Tier 5 is the design point: an unmatched instance is **kept and labeled
unmapped, never dropped and never duplicated as a ghost row**. This is
directly tested (`unmatched_instance_stays_unmapped_not_duplicated`).
Display-name containment was deliberately rejected as a matching key — too
loose.

### Why it matters

- `kestrel ls` shows one row per real model, regardless of how many providers
  (or a live server) also see it.
- The Active Models table links live VRAM/throughput to a real disk asset —
  or honestly shows an unmapped external instance instead of inventing an
  asset.
- `rm` can compute *real* reclaimable bytes by subtracting content shared
  with surviving assets, because identities are content-derived.
- Provider-store GC stays safe: deleting one ollama tag that shares a weights
  blob with another removes the ref, not the shared file.
