# Kestrel - Test Infrastructure

## Overview

This repository contains test infrastructure for **kestrel**, including:
- Integration tests for CLI commands
- Mock servers for provider testing
- Unit tests for core components
- Synthetic fixtures for model format testing

## Testing Commands

```bash
# Run all tests
cargo test

# Run with coverage
cargo test -- --nocapture --timeout 300

# Run specific test
cargo test --test "ProviderAdapter_test"
```

## Test Data

### Model Formats

#### GGUF
```
models/
├── llama-7b.gguf        # Quantized Llama 7B model
├── llama-7b.q4k.gguf     # Q4K quantization
```

#### Safetensors
```
models/
├── model.safetensors     # Weight files
├── config.json           # Model configuration
└── metadata.json         # Model metadata
```

### Mock Servers

#### Ollama
- `mock_ollama.rs` - Simulates Ollama API responses

#### llama.cpp
- `mock_llama.cpp.rs` - Mocks llama.cpp model loading

#### vLLM
- `mock_vllm.rs` - Simulates vLLM API endpoints

## Test Fixtures

```bash
tests/fixtures/
├── models/
│   ├── llama-7b.gguf
│   ├── llama-7b.safetensors
│   └── config.json
├── mock_ollama.rs
├── mock_llama.cpp.rs
├── mock_vllm.rs
└── integration_tests.rs
```

## CI/CD

```yaml
# .github/workflows/ci.yml
name: Test
on:
  push:
    branches: [main, master]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-dotenv@v4
      - run: cargo test --release --no-deps --timeout 300
```

## License

MIT
