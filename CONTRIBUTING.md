# Contributing

Thanks for helping. Bug reports, fixes, new models and new backends are
all welcome.

## Questions and bugs

- **Bugs:** open an issue with the bug report template.
- **Feature requests:** open an issue with the feature request template.
- **Security vulnerabilities:** do not open a public issue. Follow
  [SECURITY.md](SECURITY.md).

Search the existing issues first: someone may have reported it already.

## Development setup

You need:

- Rust 1.86 or later. The minimum version is checked in CI.
- macOS on Apple Silicon to build and test the Metal backend. The portable
  crates (`inkwell-core`, `inkwell-gguf`, `inkwell-bytes`,
  `inkwell-telemetry`) build on any platform.

Build and test:

```sh
cargo build --workspace
cargo test --workspace
```

### Tests that need model files

Some tests need a real model and a GPU. They are marked `#[ignore]` and do
not run by default or in CI. To run them, download a model first:

```sh
scripts/download-model.sh north-mini
scripts/bench-guard.sh scripts/metal-suite.sh
```

`metal-suite.sh` runs the GPU tests one at a time. Running GPU tests in
parallel can reset the GPU. `bench-guard.sh` refuses to start when the
machine is short of memory.

Run these tests if you change `inkwell-core`, `inkwell-gguf`, a backend or
a model crate, and say in the pull request that you did.

## Making a change

For a small fix, open a pull request directly. For a larger change, such as
a new model, a new backend or a change to a public trait, open an issue
first so we can agree on the approach before you write code.

1. Fork the repository and create a branch from `main`.
2. Make your change and add tests for it.
3. Run the same checks as CI:

   ```sh
   cargo fmt --all --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
   ```

4. Open a pull request against `main`.

Guides for the larger changes:

- [Architecture](docs/architecture.md)
- [Adding a model](docs/adding-a-model.md)
- [Adding a backend](docs/adding-a-backend.md)

## Commit messages

- One logical change per commit.
- Subject line: at most 72 characters, capital first letter, no trailing
  period. Write what the change does: `Add IQ3_S dequantization`, not
  `Fixed stuff`.
- Add a body, separated by a blank line, only when the reason for the
  change is not obvious from the subject and the diff.

## Pull requests

- Keep each pull request to one topic. Split unrelated changes.
- In the description, say what changed and why, and point the reviewer to
  the part that needs the closest look.
- If your change affects speed or memory, include the numbers before and
  after, and the machine you measured on.
- CI must pass before review.
- A maintainer reviews every pull request. Answer review comments with new
  commits on the same branch. Do not force-push during review unless asked.

## License

By contributing, you agree that your contributions are licensed under the
Apache License 2.0 (see [LICENSE](LICENSE)). If you include code from
another project, its license must be compatible with Apache 2.0, and the
attribution goes in the source file next to that code.
