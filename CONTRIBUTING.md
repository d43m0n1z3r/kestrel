# Contributing to Kestrel

## Code of Conduct

We welcome contributions from all developers and users who want to contribute to Kestrel. We value diverse backgrounds and perspectives.

## Getting Started

### Prerequisites

- [Rust](https://www.rust-lang.org/) 1.88+ (MSRV 1.88+)
- Cargo (included with Rust)
- Git

### Development Environment

```bash
# Clone repository
git clone https://github.com/daemonizer/kestrel.git
cd kestrel

# Install dependencies
cargo build --release
```

### Testing

```bash
# Run all tests
cargo test

# Run with coverage
cargo test -- --coverage

# Run specific test
cargo test --test "ModelAdapter_test"
```

## Contributing Guidelines

### Code Style

- Follow the Rust Code Style Guide
- Use consistent naming conventions
- Maintain consistent formatting (clippy)

### Pull Requests

1. Create a feature branch: `git checkout -b feature/amazing-feature`
2. Commit your changes: `git commit -m 'Add amazing feature'`
3. Push to the branch: `git push origin feature/amazing-feature`
4. Open a pull request

### Tests

All new features must include tests:
- Unit tests for components
- Integration tests for workflows
- Mock server tests for providers

## License

This project is licensed under the MIT License - see the LICENSE file.

## Support

For issues and questions, please:
1. Check the existing issues first
2. Open a new issue with clear description
3. Reference relevant documentation

## Changelog

All changes will be recorded in [CHANGELOG.md](CHANGELOG.md) with semantic versioning.
