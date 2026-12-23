//! Smaller copies of images for Anthropic, which refuses an image with a side over
//! [`MAX_SENT_SIDE`] when a request has more than 20 of them.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use barehand_core::images::{ImageMime, parse_image_dimensions};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType as PngFilter, PngEncoder};
use image::imageops::FilterType;
use image::{DynamicImage, ImageFormat, ImageReader, Limits};

use crate::config::ProviderKind;
use crate::images::{max_side, read_independent_file};
use crate::session::{sha256_hex, write_bytes_atomic};

/// The longest side of an image that is sent to Anthropic as it is, and of a smaller copy.
pub(crate) const MAX_SENT_SIDE: u32 = 3000;

/// The largest decoded image. One with 8000x8000 pixels and 8 bits per channel needs half of it.
/// Decoders and the resizing need memory of their own, which only the number of pixels limits:
/// together it can be a bit over 1 GB.
const MAX_DECODER_BYTES: u64 = 512 * 1024 * 1024;

/// A PNG up to this size is kept even if it is larger than the original.
const SMALL_PNG_BYTES: usize = 1024 * 1024;

/// Tried in this order until the file is small enough.
const JPEG_QUALITIES: [u8; 3] = [90, 75, 50];

/// The digests of images without a usable copy, each with the size limit, so that they are not
/// tried again for every request. Locked while an image is shrunk, so that the memory for it is
/// needed only once.
static FAILED: Mutex<BTreeSet<(String, usize)>> = Mutex::new(BTreeSet::new());

/// The copy of `bytes` to send instead, which has at most `max_bytes`. It is made once and kept
/// in `images_dir`. `None` if the image is to be sent as it is: it is small enough, is larger
/// than the API ever takes, cannot be decoded, or no copy fits. Also if `cancelled` says that the
/// result is not needed any more when the copy would have to be made.
pub(crate) fn smaller_copy(
    bytes: &[u8],
    mime: ImageMime,
    images_dir: &Path,
    max_bytes: usize,
    cancelled: &dyn Fn() -> bool,
) -> Option<(Vec<u8>, ImageMime)> {
    let size = parse_image_dimensions(bytes)?;
    let side = size.0.max(size.1);
    if side <= MAX_SENT_SIDE || max_side(ProviderKind::Anthropic).is_some_and(|max| side > max) {
        return None;
    }
    let sha256 = sha256_hex(bytes);
    // Without the lock, so that it does not wait while another image is shrunk.
    if let Some(copy) = stored_copy(images_dir, &sha256, max_bytes) {
        return Some(copy);
    }
    let mut failed = FAILED.lock().unwrap_or_else(PoisonError::into_inner);
    // Waiting for the lock can have taken long.
    if cancelled() {
        return None;
    }
    if let Some(copy) = stored_copy(images_dir, &sha256, max_bytes) {
        return Some(copy);
    }
    let attempt = (sha256.clone(), max_bytes);
    if failed.contains(&attempt) {
        return None;
    }
    // The file is not trusted: a bug in a decoder must not end the request.
    let made = std::panic::catch_unwind(|| shrink(bytes, mime, size, max_bytes));
    let Some((copy, mime)) = made.ok().flatten() else {
        failed.insert(attempt);
        return None;
    };
    // If it cannot be stored, the next request makes the same copy again.
    let file = copy_file(images_dir, &sha256, mime);
    let _ = write_bytes_atomic(&file, &copy)
        .and_then(|()| write_bytes_atomic(&digest_file(&file), sha256_hex(&copy).as_bytes()));
    Some((copy, mime))
}

/// Where the copy of the image with the digest `sha256` is stored.
fn copy_file(images_dir: &Path, sha256: &str, mime: ImageMime) -> PathBuf {
    images_dir.join(format!("{sha256}.{MAX_SENT_SIDE}px.{}", mime.ext()))
}

/// Holds the digest of `copy` itself, which shows whether it is damaged.
fn digest_file(copy: &Path) -> PathBuf {
    let mut name = copy.as_os_str().to_owned();
    name.push(".sha256");
    name.into()
}

fn stored_copy(images_dir: &Path, sha256: &str, max_bytes: usize) -> Option<(Vec<u8>, ImageMime)> {
    [ImageMime::Png, ImageMime::Jpeg]
        .into_iter()
        .find_map(|mime| {
            let file = copy_file(images_dir, sha256, mime);
            let digest = read_independent_file(&digest_file(&file), sha256.len())?;
            let copy = read_independent_file(&file, max_bytes)?;
            (sha256_hex(&copy).as_bytes() == digest).then_some((copy, mime))
        })
}

/// Ignores the EXIF orientation, as Anthropic does. Of an animation, only the first frame is used.
fn shrink(
    bytes: &[u8],
    mime: ImageMime,
    size: (u32, u32),
    max_bytes: usize,
) -> Option<(Vec<u8>, ImageMime)> {
    let format = match mime {
        ImageMime::Png => ImageFormat::Png,
        ImageMime::Jpeg => ImageFormat::Jpeg,
        ImageMime::Gif => ImageFormat::Gif,
        ImageMime::Webp => ImageFormat::WebP,
    };
    let mut reader = ImageReader::with_format(std::io::Cursor::new(bytes), format);
    let mut limits = Limits::default();
    limits.max_image_width = Some(size.0);
    limits.max_image_height = Some(size.1);
    limits.max_alloc = Some(MAX_DECODER_BYTES);
    reader.limits(limits);
    let original = reader.decode().ok()?;
    if (original.width(), original.height()) != size {
        return None;
    }
    let small = resized(with_8_bits(original));

    let is_photo = match mime {
        ImageMime::Jpeg => true,
        // Losslessly it could get much larger than it was.
        ImageMime::Webp => !small.color().has_alpha() && !is_lossless_webp(bytes),
        ImageMime::Png | ImageMime::Gif => false,
    };
    if !is_photo {
        let mut png = Vec::new();
        let encoder =
            PngEncoder::new_with_quality(&mut png, CompressionType::Default, PngFilter::Adaptive);
        small.write_with_encoder(encoder).ok()?;
        if png.len() <= max_bytes {
            // Resizing adds colors, so an image that had few of them can grow a lot, and it is
            // sent with every request.
            let grew = png.len() > bytes.len() && png.len() > SMALL_PNG_BYTES;
            if grew
                && !small.color().has_alpha()
                && let Some(jpeg) = encode_jpeg(&small, JPEG_QUALITIES[0])
                && jpeg.len() < png.len()
            {
                return Some((jpeg, ImageMime::Jpeg));
            }
            return Some((png, ImageMime::Png));
        }
    }
    let small = on_white(small);
    JPEG_QUALITIES.into_iter().find_map(|quality| {
        let jpeg = encode_jpeg(&small, quality)?;
        (jpeg.len() <= max_bytes).then_some((jpeg, ImageMime::Jpeg))
    })
}

/// Whether the first frame of a WEBP is stored losslessly.
fn is_lossless_webp(bytes: &[u8]) -> bool {
    // Behind "RIFF", the size of the file, and "WEBP".
    let mut chunks = bytes.get(12..).unwrap_or_default();
    while let Some((header, rest)) = chunks.split_first_chunk::<8>() {
        let [id @ .., a, b, c, d] = header;
        chunks = match id {
            b"VP8L" => return true,
            b"VP8 " => return false,
            // A frame of an animation: its position, size and duration, and then its chunks.
            b"ANMF" => rest.get(16..).unwrap_or_default(),
            _ => {
                let size = u32::from_le_bytes([*a, *b, *c, *d]) as usize;
                // Padded to an even size.
                rest.get(size.saturating_add(size % 2)..)
                    .unwrap_or_default()
            }
        };
    }
    false
}

fn encode_jpeg(image: &DynamicImage, quality: u8) -> Option<Vec<u8>> {
    let mut jpeg = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut jpeg, quality);
    image.write_with_encoder(encoder).ok()?;
    Some(jpeg)
}

/// Gray, RGB, or, if a pixel is transparent, RGBA, with 8 bits per channel.
fn with_8_bits(image: DynamicImage) -> DynamicImage {
    if !image.color().has_alpha() {
        return if image.color().has_color() {
            image.into_rgb8().into()
        } else {
            image.into_luma8().into()
        };
    }
    let image = image.into_rgba8();
    if image.pixels().all(|p| p.0[3] == u8::MAX) {
        DynamicImage::from(image).into_rgb8().into()
    } else {
        image.into()
    }
}

fn resized(image: DynamicImage) -> DynamicImage {
    let resize =
        |image: DynamicImage| image.resize(MAX_SENT_SIDE, MAX_SENT_SIDE, FilterType::Lanczos3);
    let DynamicImage::ImageRgba8(mut image) = image else {
        return resize(image);
    };
    // Weighted by the opacity, so that the invisible color of transparent pixels, often black,
    // does not get into the edges next to them.
    for pixel in image.pixels_mut() {
        let [r, g, b, a] = pixel.0.map(u32::from);
        let weigh = |c: u32| ((c * a + 127) / 255) as u8;
        pixel.0 = [weigh(r), weigh(g), weigh(b), pixel.0[3]];
    }
    let mut image = resize(image.into()).into_rgba8();
    for pixel in image.pixels_mut() {
        let [r, g, b, a] = pixel.0.map(u32::from);
        let restore = |c: u32| ((c * 255 + a / 2).checked_div(a).unwrap_or(0)).min(255) as u8;
        pixel.0 = [restore(r), restore(g), restore(b), pixel.0[3]];
    }
    image.into()
}

/// JPEG has no transparency.
fn on_white(image: DynamicImage) -> DynamicImage {
    let DynamicImage::ImageRgba8(mut image) = image else {
        return image;
    };
    for pixel in image.pixels_mut() {
        let [r, g, b, a] = pixel.0.map(u32::from);
        let blend = |c: u32| ((c * a + 255 * (255 - a)) / 255) as u8;
        pixel.0 = [blend(r), blend(g), blend(b), u8::MAX];
    }
    DynamicImage::from(image).into_rgb8().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(width: u32) -> Vec<u8> {
        let mut out = std::io::Cursor::new(Vec::new());
        DynamicImage::new_rgb8(width, 3)
            .write_to(&mut out, ImageFormat::Png)
            .unwrap();
        out.into_inner()
    }

    #[test]
    fn cancelling_while_waiting_for_the_lock_makes_no_copy() {
        let dir = tempfile::TempDir::new().unwrap();
        let bytes = png(3100);
        let copy = |cancelled: &dyn Fn() -> bool| {
            smaller_copy(&bytes, ImageMime::Png, dir.path(), 1 << 20, cancelled)
        };
        let asked = std::cell::Cell::new(false);
        let cancelled = || {
            assert!(FAILED.try_lock().is_err(), "asked before it has the lock");
            asked.set(true);
            true
        };
        assert_eq!(copy(&cancelled), None);
        assert!(asked.get());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
        // It does not count as an image that cannot be shrunk.
        assert!(copy(&|| false).is_some());
    }

    #[test]
    fn a_stored_copy_is_used_while_another_image_is_shrunk() {
        let dir = tempfile::TempDir::new().unwrap();
        let bytes = png(3200);
        let make =
            |bytes: &[u8], dir: &Path| smaller_copy(bytes, ImageMime::Png, dir, 1 << 20, &|| false);
        let first = make(&bytes, dir.path());
        assert!(first.is_some());

        let shrinking = FAILED.lock().unwrap_or_else(PoisonError::into_inner);
        let (send, receive) = std::sync::mpsc::channel();
        let path = dir.path().to_path_buf();
        let reader = std::thread::spawn(move || send.send(make(&bytes, &path)));
        let again = receive.recv_timeout(std::time::Duration::from_secs(60));
        drop(shrinking);
        reader.join().unwrap().unwrap();
        assert_eq!(again.expect("it does not wait for the lock"), first);
    }

    #[test]
    fn the_webp_codec_is_that_of_the_first_frame() {
        let chunk = |id: &[u8], data: &[u8]| {
            let mut out = id.to_vec();
            out.extend((data.len() as u32).to_le_bytes());
            out.extend(data);
            out.resize(out.len().next_multiple_of(2), 0);
            out
        };
        let file = |chunks: &[Vec<u8>]| [b"RIFF\0\0\0\0WEBP".to_vec(), chunks.concat()].concat();
        let lossy = chunk(b"VP8 ", b"VP8L");
        let lossless = chunk(b"VP8L", b"VP8 ");
        // Of an odd size, so it is padded.
        let exif = chunk(b"EXIF", b"VP8L1");
        let frame = |image: &Vec<u8>| chunk(b"ANMF", &[vec![0; 16], image.clone()].concat());
        for (chunks, want) in [
            (vec![lossy.clone()], false),
            (vec![lossless.clone()], true),
            (vec![exif.clone(), lossy.clone()], false),
            (vec![exif.clone(), lossless.clone()], true),
            (vec![frame(&lossy), frame(&lossless)], false),
            (vec![frame(&lossless), frame(&lossy)], true),
            (vec![exif], false),
            (vec![b"EXIF\xff\xff\xff\xffVP8L".to_vec()], false),
        ] {
            assert_eq!(is_lossless_webp(&file(&chunks)), want, "{chunks:?}");
        }
        assert!(!is_lossless_webp(b"RIFF"));
    }
}
