# barehand

A minimal, Rust-based coding agent harness inspired by [microsoft/FreeHand](https://github.com/microsoft/FreeHand).

`barehand` gives a frontier model a short runtime description, a single `bash` tool, direct read-write access to its own conversation transcript, and a per-turn telemetry meter, leaving task strategy and context management to the model.

## Documentation

- [docs/design-spec.md](docs/design-spec.md): Architecture, wire contracts, caching invariants, and offline verification matrix.
- [docs/implementation-plan.md](docs/implementation-plan.md): Rust crate blueprint, core types, SSE state machines, phased milestones, and audit traceability checklist.
- [docs/verification-plan.md](docs/verification-plan.md): Formal verification plan covering TLA+ models (via `/statechart`), Kani bounded proofs, proptest suites, generated verify skills, and per-phase gates.
- [docs/benchmark-plan.md](docs/benchmark-plan.md): Three-tier empirical evaluation plan comparing `barehand` against FreeHand, Pi, and Claude Code on overhead, Harbor task suites, and interactive caching.
