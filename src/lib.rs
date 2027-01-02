//! Core runtime library for `barehand`.

#[cfg(feature = "cli")]
mod activity;
pub mod agent;
#[cfg(feature = "cli")]
mod attach;
pub mod auth;
pub mod bash;
pub mod cache_entries;
pub mod calltrace;
#[cfg(feature = "cli")]
pub mod cli;
#[cfg(feature = "cli")]
mod complete;
pub mod config;
pub mod digest;
pub mod events;
pub mod extensions;
mod google_auth;
pub mod headers;
pub mod hooks;
pub mod images;
#[cfg(feature = "cli")]
mod input;
pub mod journal;
mod login_shell;
#[cfg(feature = "cli")]
mod lookup;
#[cfg(feature = "cli")]
mod markdown;
pub mod message;
pub mod meter;
#[cfg(feature = "cli")]
mod output;
#[cfg(feature = "cli")]
mod picker;
pub mod providers;
pub mod resume;
#[cfg(feature = "cli")]
pub mod rpc;
pub mod savepoint;
pub mod session;
#[cfg(feature = "cli")]
mod shell;
pub mod shellenv;
mod shrink;
mod switch_undo;
#[cfg(feature = "cli")]
mod title;
pub mod transcript;

pub use agent::{Agent, AgentBuilder, ModelSwitch};
pub use barehand_core as core;
pub use config::{Config, PromptOverride, SessionStatus};
pub use events::AgentEvent;
pub use message::{ImageAttachment, ImageError, ImageReader, UserMessage};
pub use providers::{AnyProvider, ModelError, StreamEvent};
pub use session::{Session, SessionLock};
