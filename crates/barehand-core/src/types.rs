//! Pure core domain types designed to make illegal states unrepresentable.

/// Index into the on-disk transcript `items` array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TranscriptIdx(pub usize);

/// Index into post-sanitization wire `messages` or `input`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WireIdx(pub usize);

/// Directory slug identifying one session (`YYYYMMDD-HHMMSS-<6hex>`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SessionId(pub String);

impl SessionId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// 32-hex UUID used for provider prompt-cache routing (inherited on `/fork`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheKey(pub String);

impl CacheKey {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Anthropic ephemeral prompt-cache TTL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CacheTtl {
    FiveMin,
    OneHour,
}

/// Coupled rollback state for pending transcript edits.
///
/// Encoding pending metadata as an enum prevents impossible states such as
/// `rollback_tried_with_tail == true` or non-empty `prev_cache_anchors` while
/// no transcript edit is pending.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum EditState {
    #[default]
    Clean,
    Pending {
        grew_context: bool,
        tried_with_tail: bool,
        prev_cache_anchors: Vec<usize>,
    },
}

impl EditState {
    pub fn is_pending(&self) -> bool {
        matches!(self, Self::Pending { .. })
    }
}
