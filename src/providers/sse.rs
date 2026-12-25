//! Byte-line SSE framer over an arbitrary stream of byte chunks.
//!
//! Lines are split on raw `b'\n'` (a trailing `b'\r'` is stripped) *before*
//! UTF-8 decoding, so multi-byte sequences split across chunks never corrupt
//! framing. Bare `CR` line endings are not supported.

use std::time::Duration;

use futures_util::{Stream, StreamExt};
use tokio_util::sync::CancellationToken;

/// One dispatched SSE event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SseFrame {
    pub event: Option<String>,
    pub data: String,
}

/// Why reading a frame failed.
#[derive(Debug, thiserror::Error)]
pub enum SseError<E: std::error::Error + 'static> {
    #[error("no data received for {0:?}")]
    IdleTimeout(Duration),
    #[error("cancelled")]
    Cancelled,
    #[error("SSE line or event exceeded {0} bytes")]
    LineTooLong(usize),
    #[error("stream error: {0}")]
    Stream(#[source] E),
}

const BOM: &[u8] = b"\xEF\xBB\xBF";
/// Compact the buffer only once this many consumed bytes pile up.
const COMPACT_THRESHOLD: usize = 8 * 1024;
/// Longest accepted line (without its newline), and most data in one event, unless the reader is told
/// otherwise.
pub const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

pub struct SseReader<S> {
    stream: S,
    idle_timeout: Duration,
    cancel: CancellationToken,
    buf: Vec<u8>,
    cursor: usize,
    /// Bytes after `cursor` already scanned for `\n`.
    scanned: usize,
    bom_checked: bool,
    eof: bool,
    current_event: Option<String>,
    /// The data lines of the event so far, with a newline between them.
    data: Option<String>,
    /// From the `id` field of the event so far.
    id: Option<String>,
    last_id: Option<String>,
    retry: Option<Duration>,
    max_line: usize,
}

impl<S, B, E> SseReader<S>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::error::Error + 'static,
{
    pub fn new(stream: S, idle_timeout: Duration, cancel: CancellationToken) -> Self {
        Self {
            stream,
            idle_timeout,
            cancel,
            buf: Vec::new(),
            cursor: 0,
            scanned: 0,
            bom_checked: false,
            eof: false,
            current_event: None,
            data: None,
            id: None,
            last_id: None,
            retry: None,
            max_line: MAX_LINE_BYTES,
        }
    }

    /// Accepts lines and events of up to `bytes` instead of [`MAX_LINE_BYTES`].
    #[cfg(feature = "cli")]
    pub(crate) fn max_line(mut self, bytes: usize) -> Self {
        self.max_line = bytes;
        self
    }

    /// The id of the last event that has arrived whole, with which its stream can be resumed.
    pub fn last_event_id(&self) -> Option<&str> {
        self.last_id.as_deref().filter(|id| !id.is_empty())
    }

    /// How long the server wants the client to wait before it resumes the stream.
    pub fn retry(&self) -> Option<Duration> {
        self.retry
    }

    /// Next frame, or `Ok(None)` once the stream has ended and been flushed.
    pub async fn next_frame(&mut self) -> Result<Option<SseFrame>, SseError<E>> {
        loop {
            if let Some(frame) = self.drain_lines()? {
                return Ok(Some(frame));
            }
            if self.eof {
                return self.flush_eof();
            }
            self.read_chunk().await?;
        }
    }

    async fn read_chunk(&mut self) -> Result<(), SseError<E>> {
        let next = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Err(SseError::Cancelled),
            r = tokio::time::timeout(self.idle_timeout, self.stream.next()) => r,
        };
        match next {
            Err(_) => Err(SseError::IdleTimeout(self.idle_timeout)),
            Ok(None) => {
                self.eof = true;
                Ok(())
            }
            Ok(Some(Err(e))) => Err(SseError::Stream(e)),
            Ok(Some(Ok(chunk))) => {
                if self.cursor >= COMPACT_THRESHOLD {
                    self.buf.drain(..self.cursor);
                    self.cursor = 0;
                }
                self.buf.extend_from_slice(chunk.as_ref());
                Ok(())
            }
        }
    }

    /// Consume complete buffered lines until a frame is dispatched.
    fn drain_lines(&mut self) -> Result<Option<SseFrame>, SseError<E>> {
        if !self.bom_checked {
            let pending = &self.buf[self.cursor..];
            if pending.len() < BOM.len() && !self.eof && BOM.starts_with(pending) {
                return Ok(None); // might still be a split BOM
            }
            if pending.starts_with(BOM) {
                self.cursor += BOM.len();
            }
            self.bom_checked = true;
        }
        loop {
            let pending = &self.buf[self.cursor..];
            let Some(rel) = pending[self.scanned..].iter().position(|&b| b == b'\n') else {
                if pending.len() > self.max_line {
                    return Err(SseError::LineTooLong(self.max_line));
                }
                self.scanned = pending.len();
                return Ok(None);
            };
            let len = self.scanned + rel;
            if len > self.max_line {
                return Err(SseError::LineTooLong(self.max_line));
            }
            let line = pending[..len].to_vec();
            self.cursor += len + 1;
            self.scanned = 0;
            if let Some(frame) = self.process_line(&line) {
                return Ok(Some(frame));
            }
            self.check_event()?;
        }
    }

    /// `Err` if the event so far is too long.
    fn check_event(&self) -> Result<(), SseError<E>> {
        match &self.data {
            Some(data) if data.len() > self.max_line => Err(SseError::LineTooLong(self.max_line)),
            _ => Ok(()),
        }
    }

    /// At EOF: treat an unterminated last line as a line, then flush data.
    fn flush_eof(&mut self) -> Result<Option<SseFrame>, SseError<E>> {
        if self.cursor < self.buf.len() {
            let line = self.buf[self.cursor..].to_vec();
            self.cursor = self.buf.len();
            self.scanned = 0;
            if let Some(frame) = self.process_line(&line) {
                return Ok(Some(frame));
            }
            self.check_event()?;
        }
        let event = self.current_event.take();
        Ok(self.take_frame(event))
    }

    fn take_frame(&mut self, event: Option<String>) -> Option<SseFrame> {
        let data = self.data.take()?;
        Some(SseFrame { event, data })
    }

    fn process_line(&mut self, raw: &[u8]) -> Option<SseFrame> {
        let raw = raw.strip_suffix(b"\r").unwrap_or(raw);
        if raw.is_empty() {
            self.last_id.clone_from(&self.id);
            let event = self.current_event.take();
            return self.take_frame(event);
        }
        if raw[0] == b':' {
            return None;
        }
        let line = String::from_utf8_lossy(raw);
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (&*line, ""),
        };
        match field {
            // An empty event name means the default event, same as none.
            "event" => self.current_event = (!value.is_empty()).then(|| value.to_string()),
            "data" => match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(value);
                }
                None => self.data = Some(value.to_string()),
            },
            "id" if !value.contains('\0') => self.id = Some(value.to_string()),
            "retry" if value.bytes().all(|b| b.is_ascii_digit()) => {
                self.retry = value.parse().ok().map(Duration::from_millis);
            }
            _ => {}
        }
        None
    }
}

/// Collect every frame until EOF (convenience for tests and small replies).
pub async fn collect_frames<S, B, E>(
    stream: S,
    idle_timeout: Duration,
    cancel: CancellationToken,
) -> Result<Vec<SseFrame>, SseError<E>>
where
    S: Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::error::Error + 'static,
{
    let mut reader = SseReader::new(stream, idle_timeout, cancel);
    let mut out = Vec::new();
    while let Some(f) = reader.next_frame().await? {
        out.push(f);
    }
    Ok(out)
}
