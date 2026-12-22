//! User messages with attached images.
//!
//! An image is read and checked when it is attached, and the message holds its bytes: what
//! happens to the file later, also while the message waits in a queue, does not matter.

use std::path::PathBuf;
use std::sync::Arc;

use barehand_core::images::{ImageMime, parse_image_dimensions};
use thiserror::Error;

use crate::images::{Snapshot, check_size, read_validated, store_snapshot};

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

/// Everything that converts into a `String`, such as `&str` and `Cow<str>`.
impl<T: Into<String>> From<T> for UserMessage {
    fn from(text: T) -> Self {
        Self {
            text: text.into(),
            images: Vec::new(),
        }
    }
}

/// Reads images for messages to one session, also while a turn runs. From
/// [`Agent::image_reader`](crate::Agent::image_reader). It has the limits of the provider at that
/// time.
#[derive(Debug, Clone)]
pub struct ImageReader {
    pub(crate) workdir: PathBuf,
    pub(crate) images_dir: PathBuf,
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
        self.check(&bytes)
            .map_err(|e| ImageError(format!("{path}: {e}")))?;
        Ok(ImageAttachment {
            path: path.to_string(),
            bytes: bytes.into(),
            mime,
        })
    }

    fn check(&self, bytes: &[u8]) -> Result<(), String> {
        check_size(bytes.len(), self.max_bytes)?;
        let (width, height) = parse_image_dimensions(bytes)
            .ok_or("the image is damaged: its dimensions cannot be read")?;
        match self.max_side {
            Some(max) if width.max(height) > max => Err(format!(
                "the image has {width}x{height} pixels, over the limit of {max}x{max}"
            )),
            _ => Ok(()),
        }
    }

    /// Checks `image` again, which may have been read for another provider, and stores its copy.
    pub(crate) fn store_image(&self, image: &ImageAttachment) -> Result<Snapshot, String> {
        self.check(&image.bytes)?;
        store_snapshot(&image.bytes, image.mime, &self.images_dir)
    }

    /// Checks the images of `message` and stores the session's copies of them. Call it before
    /// [`MessageQueue::push`](crate::agent::MessageQueue::push), which cannot report a failure: the
    /// message would go out without the image. [`Agent::submit_message`](crate::Agent::submit_message)
    /// does it itself.
    pub fn store(&self, message: &UserMessage) -> Result<(), ImageError> {
        for image in &message.images {
            self.store_image(image)
                .map_err(|e| ImageError(format!("cannot attach {}: {e}", image.path)))?;
        }
        Ok(())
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
