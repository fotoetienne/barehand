//! Optional features outside the core loop. All are off by default, except the snapshots for `/undo`,
//! which only interactive mode takes.

pub mod compaction;
#[cfg(feature = "cli")]
pub mod mcp;
pub mod progress;
pub mod snapshots;
