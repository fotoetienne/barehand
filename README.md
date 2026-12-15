# barehand

`barehand` is a minimal, Rust-based coding agent harness inspired by [microsoft/FreeHand](https://github.com/microsoft/FreeHand).

`barehand` gives a frontier model a short runtime description, a single `bash` tool, direct read-write access to its own conversation transcript, and a per-turn telemetry meter, leaving task strategy and context management to the model.

## Status

As of 2026-12-09, `barehand` is in early development and does not yet ship a runnable agent CLI (`src/main.rs` prints the package version only). Phases 0 and 1 are implemented on `main`:

- `crates/barehand-core`: zero-dependency pure types, cost accounting, and UTF-8 middle truncation with Kani proofs.
- `src/`: session persistence and file locking, configuration loading, `0600` API-key storage, `bash` execution, timed hooks, and shell environment filtering.
- `verification/tla/`: TLA+ models for transcript lifecycle and recovery cascade invariants.

Model providers, the transcript store, the ReAct agent loop, and the CLI are tracked in [docs/implementation-plan.md](docs/implementation-plan.md).

## Development

Building and testing require Rust 1.89 or newer. Run the workspace checks with:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked
```

If you have `just`, `cargo-nextest`, `cargo-deny`, `kani`, and `cargo-mutants` installed, run `just check` for the fast loop or `just verify` for the full verification suite.

## Documentation

- [docs/design-spec.md](docs/design-spec.md): Architecture, wire contracts, caching invariants, and offline verification matrix.
- [docs/implementation-plan.md](docs/implementation-plan.md): Rust crate blueprint, core types, SSE state machines, phased milestones, and audit traceability checklist.
- [docs/verification-plan.md](docs/verification-plan.md): Formal verification plan covering TLA+ models (via `/statechart`), Kani bounded proofs, proptest suites, generated verify skills, and per-phase gates.
- [docs/benchmark-plan.md](docs/benchmark-plan.md): Three-tier empirical evaluation plan comparing `barehand` against FreeHand, Pi, and Claude Code on overhead, Harbor task suites, and interactive caching.

## License

Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party license notices.
