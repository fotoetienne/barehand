# barehand Project Justfile
# Common development, linting, testing, and formal verification workflows

# Default recipe - runs when you type 'just' with no arguments
default:
    @just --list

# One-time repo setup (git hooks)
setup:
    git config core.hooksPath .githooks

# Build all workspace crates
build:
    cargo build --workspace

# Build with release optimizations
build-release:
    cargo build --workspace --release

# Pull latest from git (fast-forward only) and rebuild in release mode
update:
    git pull --ff-only
    cargo build --workspace --release

# Tests that repeat a scenario for every write that can fail. They are the slowest ones by far on
# macOS, where file operations can be slow.
crash_tests := 'test(/^agent::tests::(a_crash_at_any_write_|after_a_failed_save_|a_failed_api_switch_keeps_|a_failed_write_never_leaves_|a_fork_during_|a_fork_while_a_failed_api_switch_|an_agent_works_on_after_a_failed_api_switch)/)'

# Run all tests but the slowest crash tests (requires cargo-nextest: cargo install cargo-nextest)
test:
    cargo nextest run --workspace -E "not {{crash_tests}}"

# Run only the crash tests that `just test` leaves out
test-crash:
    cargo nextest run --workspace -E "{{crash_tests}}"

# Run all tests, as CI does
test-all:
    cargo nextest run --workspace

# Run tests with output
test-verbose:
    cargo nextest run --workspace --no-capture

# Run fast pure-core tests only
test-core:
    cargo nextest run -p barehand-core

# Run clippy linter with warnings as errors
lint:
    cargo clippy --workspace --all-targets -- -D warnings

# Automatically fix clippy lints where possible
fix-clippy:
    cargo clippy --workspace --all-targets --fix --allow-dirty --allow-staged

# Format code
fmt:
    cargo fmt --all

# Check formatting without modifying files
fmt-check:
    cargo fmt --all -- --check

# Audit dependencies for known vulnerabilities (requires cargo-audit)
audit:
    cargo audit

# Check dependency licenses, advisories, and bans (requires cargo-deny)
deny:
    cargo deny check

# Fast inner-loop checks: format, lint, test, and build
check: fmt-check lint test build
    @echo "All checks passed!"

# Run Kani bounded proofs on barehand-core (requires kani-verifier)
kani:
    cargo kani -p barehand-core

# Run mutation testing on barehand-core (requires cargo-mutants; exclusions are in .cargo/mutants.toml)
mutants:
    cargo mutants -p barehand-core

# Run TLA+ state-machine checks via /statechart into scratch directories
tla:
    #!/usr/bin/env bash
    set -euo pipefail
    OUT_BASE="$(mktemp -d "${TMPDIR:-/tmp}/barehand-tla.XXXXXX")"
    trap 'rm -rf "$OUT_BASE"' EXIT
    .agents/skills/statechart/scripts/statechart verification/tla/TranscriptLifecycle.tla \
        --config verification/tla/TranscriptLifecycle.cfg \
        --view verification/tla/TranscriptLifecycle.view.mjs \
        --out "$OUT_BASE/lifecycle"
    .agents/skills/statechart/scripts/statechart verification/tla/RecoveryCascade.tla \
        --config verification/tla/RecoveryCascade.cfg \
        --view verification/tla/RecoveryCascade.view.mjs \
        --out "$OUT_BASE/recovery"

# Full verification gate: check + deny + Kani + TLA+ + mutants
verify: check test-crash deny kani tla mutants
    @echo "All verification gates passed!"

# Clean build artifacts
clean:
    cargo clean

# Show project information
info:
    @echo "barehand - Minimal Rust coding agent harness"
    @echo "Rust version: $(rustc --version)"
    @echo "Cargo version: $(cargo --version)"
