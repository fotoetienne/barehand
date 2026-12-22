//! User messages with attached images.
//!
//! An image is read and checked when it is attached, and the message holds its bytes: what
//! happens to the file later, also while the message waits in a queue, does not matter.

use std::path::PathBuf;
use std::sync::Arc;

use barehand_core::images::{ImageMime, parse_image_dimensions};
use thiserror::Error;

use crate::images::read_validated;

/// Why an image cannot be attached.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct ImageError(String);

/// An image read by an [`ImageReader`].
#[derive(Clone, PartialEq, Eq)]
pub struct ImageAttachment {
    path: String,
    bytes: Arc<[u8]>,
    mime: ImageMime,
}

impl ImageAttachment {
    /// As it was given to [`ImageReader::read`].
    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn mime(&self) -> ImageMime {
        self.mime
    }
}

impl std::fmt::Debug for ImageAttachment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageAttachment")
            .field("path", &self.path)
            .field("bytes", &self.bytes.len())
            .field("mime", &self.mime)
            .finish()
    }
}

/// What the user says: text, images, or both. Text alone converts into it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UserMessage {
    pub text: String,
    pub images: Vec<ImageAttachment>,
}

impl UserMessage {
    /// Whether there is nothing to send.
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.text.trim().is_empty()
    }
}

impl From<String> for UserMessage {
    fn from(text: String) -> Self {
        Self {
            text,
            images: Vec::new(),
        }
    }
}

impl From<&String> for UserMessage {
    fn from(text: &String) -> Self {
        text.clone().into()
    }
}

impl From<&str> for UserMessage {
    fn from(text: &str) -> Self {
        text.to_string().into()
    }
}

/// Reads images for messages to one session, also while a turn runs. From
/// [`Agent::image_reader`](crate::Agent::image_reader). It has the limits of the provider at that
/// time.
#[derive(Debug, Clone)]
pub struct ImageReader {
    pub(crate) workdir: PathBuf,
    pub(crate) max_bytes: usize,
    /// The longest side the provider takes, in pixels.
    pub(crate) max_side: Option<u32>,
}

impl ImageReader {
    /// Reads the PNG, JPEG, GIF, or WEBP image at `path`. A relative path starts at the working
    /// directory of the session.
    ///
    /// The header has to be readable: a provider that rejects one image costs the session all of
    /// them. Damage behind the header is not noticed.
    pub fn read(&self, path: &str) -> Result<ImageAttachment, ImageError> {
        let (bytes, mime) =
            read_validated(path, &self.workdir, self.max_bytes).map_err(ImageError)?;
        let (width, height) = parse_image_dimensions(&bytes)
            .ok_or_else(|| ImageError(format!("{path} is damaged: its size cannot be read")))?;
        if let Some(max) = self.max_side
            && width.max(height) > max
        {
            return Err(ImageError(format!(
                "{path} has {width}x{height} pixels, over the limit of {max}x{max}"
            )));
        }
        Ok(ImageAttachment {
            path: path.to_string(),
            bytes: bytes.into(),
            mime,
        })
    }

    /// A message with the images at `paths`. Fails if one of them cannot be read.
    pub fn message(
        &self,
        text: impl Into<String>,
        paths: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<UserMessage, ImageError> {
        Ok(UserMessage {
            text: text.into(),
            images: paths
                .into_iter()
                .map(|p| self.read(p.as_ref()))
                .collect::<Result<_, _>>()?,
        })
    }
}
