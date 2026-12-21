# Test Fixtures — Conventions

**No committed binary fixtures.** Every model-format fixture used by the test
suite is generated *in-test* (see `tests/common/mod.rs`: `synthetic_gguf`,
`synthetic_safetensors`, `temp_model_file`). This directory stays empty of
payloads by design.

## Why generated fixtures

- **Repo size** — real model files are gigabytes; even "tiny" committed binaries
  rot and bloat clones. A few dozen bytes built at test time cost nothing.
- **Format drift** — the builders hand-encode the *spec* layout, so if a parser
  starts requiring something the format doesn't (or stops accepting something it
  must), the test fails and points at the drift, not at a stale fixture.
- **No licensing/provenance questions** — nothing here is derived from a real
  checkpoint.

## Builder conventions

### GGUF — `common::synthetic_gguf(&[(&str, GgufValue)])`

Byte layout (little-endian throughout), per the [GGUF spec](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md):

```text
"GGUF"          4 bytes  magic
u32             version (we emit 3; the parser rejects < 2)
u64             tensor_count (0 — header-only files)
u64             kv_count
per KV pair:
  u64 len + bytes   key (UTF-8)
  u32               value type (8 = string, 10 = uint64)
  value             u64 len + bytes for strings, 8-byte LE for u64
```

No tensor data follows the header — the zero-load parser must never try to read
weights. Useful keys for driving `ModelAsset` extraction:
`general.architecture` (family), `*.context_length` (context_max),
`general.parameter_count` (param_count_b). Quantization comes from the
*filename* (`model-Q4_K_M.gguf`), so name fixtures accordingly.

### Safetensors — `common::synthetic_safetensors(&[(&str, &str, &[u64])])`

Byte layout per the [safetensors spec](https://huggingface.co/docs/safetensors/index):

```text
u64 (LE)        header length N
N bytes         JSON header: { "<tensor>": {"dtype","shape","data_offsets":[start,end]} }
rest            payload, zeros are fine (offsets must stay in bounds)
```

Offsets are assigned sequentially with a 4-byte-per-element assumption, so use
4-byte dtypes (`F32`, `F16`, `BF16`) in test tensors. Safetensors has no magic
bytes — detection is the plausible-header-length heuristic plus valid JSON, so
malformed-header tests write junk that fails that heuristic (see
`parse_any_rejects_garbage_gguf_and_empty_files`).

### Files on disk — `common::temp_model_file(name, contents)`

Returns `(TempDir, PathBuf)`; **keep the `TempDir` binding alive** for as long
as you use the path — dropping it deletes the fixture. Each test creates its own
temp dir; tests never share fixture paths or mutate global state.

## Mock HTTP responses

Provider endpoints are mocked by `common::MockServer` (routes = method, path,
status, body; unknown paths → 404). Response bodies are inline JSON strings in
each test — they *are* the fixture. See `tests/mock_providers.rs` for the
per-provider contract payloads (Ollama `/api/version|tags|ps`, llama.cpp
`/health|props|v1/models|slots`, vLLM `/v1/models|/metrics`, SGLang
`/health|get_model_info|v1/models`).

## Source-module preamble (binary-only crate note)

The crate currently has no `lib` target, so the integration test crates include
the real source modules directly:

```rust
#[path = "../src/error.rs"] mod error;   // relative to tests/, not the crate root
#[path = "../src/model.rs"] mod model;
// …
```

This makes the tests compile against today's tree without touching
`Cargo.toml`/`src/`. If a `lib.rs` is introduced, delete the preamble in each
test file and replace it with `use kestrel::{…};` — nothing else changes.

Two resolution rules worth remembering if you extend the preamble (both
validated with `rustc`):

- A `#[path]` at the test-crate root (the test file itself) is relative to
  `tests/`, hence `../src/…`.
- A `#[path]` *inside an inline module* gains the inline module name as a
  directory, which is why `integration_cli.rs`'s `pub mod hw { #[path =
  "../../src/hw/fit.rs"] … }` needs the extra `../`.

`tests/integration_cli.rs` additionally carries a small `pub mod ops` shim
exposing only the contract-frozen `extract_quantization` (which
`src/parsers/gguf.rs` calls via `crate::ops`), so the tests don't couple to the
phase-2 `src/ops` modules being developed in parallel; `mock_providers.rs`
carries the same shim plus `parsers`/`reconcile` because provider adapters are
allowed to use them.
