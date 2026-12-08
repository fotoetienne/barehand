# barehand

A minimal, Rust-based coding agent harness inspired by [microsoft/FreeHand](https://github.com/microsoft/FreeHand).

`barehand` gives a frontier model a short runtime description, a single `bash` tool, direct read-write access to its own conversation transcript, and a per-turn telemetry meter, leaving task strategy and context management to the model.

## Design specification

Read the full architecture, caching analysis, Rust crate blueprint, and offline test matrix in [docs/design-spec.md](docs/design-spec.md).
