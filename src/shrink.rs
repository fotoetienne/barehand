//! Smaller copies of images for Anthropic, which refuses an image with a side over
//! [`MAX_SENT_SIDE`] when a request has more than 20 of them.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use barehand_core::images::{ImageMime, parse_image_dimensions, sniff_image_mime};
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
/// than the API ever takes, cannot be decoded, or no copy fits.
pub(crate) fn smaller_copy(
    bytes: &[u8],
    mime: ImageMime,
    images_dir: &Path,
    max_bytes: usize,
) -> Option<(Vec<u8>, ImageMime)> {
    let size = parse_image_dimensions(bytes)?;
    let side = size.0.max(size.1);
    if side <= MAX_SENT_SIDE || max_side(ProviderKind::Anthropic).is_some_and(|max| side > max) {
        return None;
    }
    let mut failed = FAILED.lock().unwrap_or_else(PoisonError::into_inner);
    let sha256 = sha256_hex(bytes);
    let file =
        |mime: ImageMime| images_dir.join(format!("{sha256}.{MAX_SENT_SIDE}px.{}", mime.ext()));
    for mime in [ImageMime::Png, ImageMime::Jpeg] {
        if let Some(copy) = read_independent_file(&file(mime), max_bytes)
            && sniff_image_mime(&copy) == Some(mime)
            && parse_image_dimensions(&copy).is_some_and(|(w, h)| w.max(h) == MAX_SENT_SIDE)
        {
            return Some((copy, mime));
        }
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
    let _ = write_bytes_atomic(&file(mime), &copy);
    Some((copy, mime))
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
        ImageMime::Webp => !small.color().has_alpha() && !bytes.windows(4).any(|w| w == b"VP8L"),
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
