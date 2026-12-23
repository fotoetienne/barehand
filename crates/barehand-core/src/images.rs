//! Pure image header sniffing and dimension parsing.
//!
//! Every read goes through `get()` and checked arithmetic so arbitrary (corrupt or
//! crafted) bytes can never panic, index out of bounds, overflow, or loop forever.

/// Image formats the harness accepts on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageMime {
    Png,
    Jpeg,
    Gif,
    Webp,
}

impl ImageMime {
    /// IANA media type.
    pub fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Webp => "image/webp",
        }
    }

    /// File extension used for `.state/images/<sha256>.<ext>`.
    pub fn ext(self) -> &'static str {
        match self {
            Self::Png => "png",
            Self::Jpeg => "jpg",
            Self::Gif => "gif",
            Self::Webp => "webp",
        }
    }

    /// Inverse of [`ImageMime::ext`].
    pub fn from_ext(ext: &str) -> Option<Self> {
        match ext {
            "png" => Some(Self::Png),
            "jpg" => Some(Self::Jpeg),
            "gif" => Some(Self::Gif),
            "webp" => Some(Self::Webp),
            _ => None,
        }
    }
}

const PNG_SIG: &[u8] = &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Returns true when `bytes[off..off + pat.len()] == pat`.
fn matches_at(bytes: &[u8], off: usize, pat: &[u8]) -> bool {
    // Byte-wise loop (bounded by `pat.len()`) rather than slice equality, which lowers to
    // an unbounded `memcmp` that Kani cannot unroll cheaply.
    for (i, want) in pat.iter().enumerate() {
        let Some(at) = off.checked_add(i) else {
            return false;
        };
        if bytes.get(at) != Some(want) {
            return false;
        }
    }
    true
}

fn u8_at(bytes: &[u8], off: usize) -> Option<u8> {
    bytes.get(off).copied()
}

fn be16(bytes: &[u8], off: usize) -> Option<u32> {
    let hi = u32::from(u8_at(bytes, off)?);
    let lo = u32::from(u8_at(bytes, off.checked_add(1)?)?);
    Some((hi << 8) | lo)
}

fn le16(bytes: &[u8], off: usize) -> Option<u32> {
    let lo = u32::from(u8_at(bytes, off)?);
    let hi = u32::from(u8_at(bytes, off.checked_add(1)?)?);
    Some((hi << 8) | lo)
}

fn be32(bytes: &[u8], off: usize) -> Option<u32> {
    let hi = be16(bytes, off)?;
    let lo = be16(bytes, off.checked_add(2)?)?;
    Some((hi << 16) | lo)
}

fn le24(bytes: &[u8], off: usize) -> Option<u32> {
    let b0 = u32::from(u8_at(bytes, off)?);
    let b1 = u32::from(u8_at(bytes, off.checked_add(1)?)?);
    let b2 = u32::from(u8_at(bytes, off.checked_add(2)?)?);
    Some(b0 | (b1 << 8) | (b2 << 16))
}

/// Identifies PNG, JPEG, GIF, or WEBP by exact magic bytes within the first 12 bytes.
pub fn sniff_image_mime(bytes: &[u8]) -> Option<ImageMime> {
    if matches_at(bytes, 0, PNG_SIG) {
        Some(ImageMime::Png)
    } else if matches_at(bytes, 0, &[0xFF, 0xD8, 0xFF]) {
        Some(ImageMime::Jpeg)
    } else if matches_at(bytes, 0, b"GIF87a") || matches_at(bytes, 0, b"GIF89a") {
        Some(ImageMime::Gif)
    } else if matches_at(bytes, 0, b"RIFF") && matches_at(bytes, 8, b"WEBP") {
        Some(ImageMime::Webp)
    } else {
        None
    }
}

/// Parses `(width, height)` in pixels from the image header. Returns `None` for
/// unsupported, truncated, or zero-sized images.
pub fn parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let (w, h) = match sniff_image_mime(bytes)? {
        ImageMime::Png => parse_png(bytes)?,
        ImageMime::Gif => parse_gif(bytes)?,
        ImageMime::Webp => parse_webp(bytes)?,
        ImageMime::Jpeg => parse_jpeg(bytes)?,
    };
    if w == 0 || h == 0 { None } else { Some((w, h)) }
}

fn parse_png(bytes: &[u8]) -> Option<(u32, u32)> {
    // 8-byte signature, then the IHDR chunk: length(4) "IHDR"(4) width(4) height(4).
    if !matches_at(bytes, 12, b"IHDR") {
        return None;
    }
    Some((be32(bytes, 16)?, be32(bytes, 20)?))
}

fn parse_gif(bytes: &[u8]) -> Option<(u32, u32)> {
    // Logical screen descriptor follows the 6-byte header: width(2 LE) height(2 LE).
    Some((le16(bytes, 6)?, le16(bytes, 8)?))
}

fn parse_webp(bytes: &[u8]) -> Option<(u32, u32)> {
    // RIFF(4) size(4) WEBP(4), then the first chunk: fourcc(4) size(4) payload.
    if matches_at(bytes, 12, b"VP8 ") {
        // Lossy: 3-byte frame tag, start code 9D 01 2A, then 14-bit width/height (LE).
        if !matches_at(bytes, 23, &[0x9D, 0x01, 0x2A]) {
            return None;
        }
        Some((le16(bytes, 26)? & 0x3FFF, le16(bytes, 28)? & 0x3FFF))
    } else if matches_at(bytes, 12, b"VP8L") {
        // Lossless: signature 0x2F, then 14-bit (width-1) and 14-bit (height-1).
        if u8_at(bytes, 20)? != 0x2F {
            return None;
        }
        let b0 = u32::from(u8_at(bytes, 21)?);
        let b1 = u32::from(u8_at(bytes, 22)?);
        let b2 = u32::from(u8_at(bytes, 23)?);
        let b3 = u32::from(u8_at(bytes, 24)?);
        let w = 1 + (b0 | ((b1 & 0x3F) << 8));
        let h = 1 + ((b1 >> 6) | (b2 << 2) | ((b3 & 0x0F) << 10));
        Some((w, h))
    } else if matches_at(bytes, 12, b"VP8X") {
        // Extended: flags(4), then 24-bit LE (canvas width-1) and (canvas height-1).
        let w = le24(bytes, 24)?.checked_add(1)?;
        let h = le24(bytes, 27)?.checked_add(1)?;
        Some((w, h))
    } else {
        None
    }
}

/// SOF0..=SOF15 minus DHT (`C4`), JPG (`C8`), and DAC (`CC`).
fn is_sof_marker(marker: u8) -> bool {
    matches!(marker, 0xC0..=0xCF) && !matches!(marker, 0xC4 | 0xC8 | 0xCC)
}

/// Given `pos` pointing at a segment's 2-byte length field, returns the offset just past
/// the segment. Rejects lengths below 2 (the length field counts itself), so the result
/// always lies past the length field (`>= pos + 2`) and never beyond `bytes.len()`.
pub(crate) fn jpeg_segment_end(bytes: &[u8], pos: usize) -> Option<usize> {
    let seg_len = usize::try_from(be16(bytes, pos)?).ok()?;
    if seg_len < 2 {
        return None;
    }
    let end = pos.checked_add(seg_len)?;
    if end > bytes.len() {
        return None;
    }
    Some(end)
}

/// Outcome of one JPEG header-walk step.
enum JpegStep {
    /// Keep walking from this strictly larger, in-bounds offset.
    Continue(usize),
    /// The walk is over: dimensions found, or `None` for no SOF / malformed input.
    Done(Option<(u32, u32)>),
}

/// One iteration of the JPEG header walk, starting at `pos` (the next unread byte).
/// `Continue(next)` always satisfies `pos < next <= bytes.len()`.
fn jpeg_step(bytes: &[u8], pos: usize) -> JpegStep {
    jpeg_step_inner(bytes, pos).unwrap_or(JpegStep::Done(None))
}

fn jpeg_step_inner(bytes: &[u8], pos: usize) -> Option<JpegStep> {
    if u8_at(bytes, pos)? != 0xFF {
        return Some(JpegStep::Done(None));
    }
    let marker_pos = pos.checked_add(1)?;
    let marker = u8_at(bytes, marker_pos)?;
    match marker {
        // Fill byte before a marker: consume one 0xFF and retry.
        0xFF => Some(JpegStep::Continue(marker_pos)),
        // Standalone markers (TEM, RSTn, SOI) carry no length.
        0x01 | 0xD0..=0xD8 => Some(JpegStep::Continue(pos.checked_add(2)?)),
        // Stuffed zero, EOI, or SOS (entropy data follows): no SOF found.
        0x00 | 0xD9 | 0xDA => Some(JpegStep::Done(None)),
        _ => {
            let len_pos = pos.checked_add(2)?;
            let end = jpeg_segment_end(bytes, len_pos)?;
            if is_sof_marker(marker) {
                // length(2) precision(1) height(2) width(2) ...
                if end < len_pos.checked_add(7)? {
                    return Some(JpegStep::Done(None));
                }
                let h = be16(bytes, len_pos.checked_add(3)?)?;
                let w = be16(bytes, len_pos.checked_add(5)?)?;
                return Some(JpegStep::Done(Some((w, h))));
            }
            Some(JpegStep::Continue(end))
        }
    }
}

fn parse_jpeg(bytes: &[u8]) -> Option<(u32, u32)> {
    // Skip SOI (FF D8). `jpeg_step` only continues strictly forward within `bytes`, so
    // this terminates for input of any length.
    let mut pos = 2usize;
    loop {
        match jpeg_step(bytes, pos) {
            JpegStep::Continue(next) => pos = next,
            JpegStep::Done(result) => return result,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn png(w: u32, h: u32) -> Vec<u8> {
        let mut v = PNG_SIG.to_vec();
        v.extend_from_slice(&13u32.to_be_bytes());
        v.extend_from_slice(b"IHDR");
        v.extend_from_slice(&w.to_be_bytes());
        v.extend_from_slice(&h.to_be_bytes());
        v.extend_from_slice(&[8, 6, 0, 0, 0]);
        v
    }

    fn gif(w: u16, h: u16) -> Vec<u8> {
        let mut v = b"GIF89a".to_vec();
        v.extend_from_slice(&w.to_le_bytes());
        v.extend_from_slice(&h.to_le_bytes());
        v.extend_from_slice(&[0, 0, 0]);
        v
    }

    fn riff(chunk: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut v = b"RIFF".to_vec();
        v.extend_from_slice(&(4 + 8 + payload.len() as u32).to_le_bytes());
        v.extend_from_slice(b"WEBP");
        v.extend_from_slice(chunk);
        v.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn webp_lossy(w: u16, h: u16) -> Vec<u8> {
        let mut p = vec![0x30, 0x01, 0x00, 0x9D, 0x01, 0x2A];
        // Top two bits of each field are scaling, which must be masked off.
        p.extend_from_slice(&(w | 0x4000).to_le_bytes());
        p.extend_from_slice(&(h | 0x8000).to_le_bytes());
        riff(b"VP8 ", &p)
    }

    fn webp_lossless(w: u32, h: u32) -> Vec<u8> {
        let bits = (w - 1) | ((h - 1) << 14);
        let mut p = vec![0x2F];
        p.extend_from_slice(&bits.to_le_bytes());
        riff(b"VP8L", &p)
    }

    fn webp_extended(w: u32, h: u32) -> Vec<u8> {
        let mut p = vec![0, 0, 0, 0];
        p.extend_from_slice(&(w - 1).to_le_bytes()[..3]);
        p.extend_from_slice(&(h - 1).to_le_bytes()[..3]);
        riff(b"VP8X", &p)
    }

    fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
        let mut v = vec![0xFF, marker];
        v.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    fn sof(marker: u8, w: u16, h: u16) -> Vec<u8> {
        let mut p = vec![8];
        p.extend_from_slice(&h.to_be_bytes());
        p.extend_from_slice(&w.to_be_bytes());
        p.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        segment(marker, &p)
    }

    #[test]
    fn sniff_exact_magic() {
        assert_eq!(sniff_image_mime(&png(1, 1)), Some(ImageMime::Png));
        assert_eq!(sniff_image_mime(&gif(1, 1)), Some(ImageMime::Gif));
        assert_eq!(sniff_image_mime(b"GIF87a"), Some(ImageMime::Gif));
        assert_eq!(sniff_image_mime(&webp_lossy(1, 1)), Some(ImageMime::Webp));
        assert_eq!(
            sniff_image_mime(&[0xFF, 0xD8, 0xFF, 0xE0]),
            Some(ImageMime::Jpeg)
        );
        assert_eq!(sniff_image_mime(&[0xFF, 0xD8, 0x00]), None);
        assert_eq!(sniff_image_mime(b"GIF90a"), None);
        assert_eq!(sniff_image_mime(b"RIFF\0\0\0\0WAVE"), None);
        assert_eq!(sniff_image_mime(b"RIFF\0\0\0\0WEB"), None);
        assert_eq!(sniff_image_mime(&PNG_SIG[..7]), None);
        assert_eq!(sniff_image_mime(b""), None);
    }

    #[test]
    fn png_gif_dimensions() {
        assert_eq!(parse_image_dimensions(&png(640, 480)), Some((640, 480)));
        assert_eq!(
            parse_image_dimensions(&png(u32::MAX, 1)),
            Some((u32::MAX, 1))
        );
        assert_eq!(parse_image_dimensions(&png(0, 5)), None);
        assert_eq!(parse_image_dimensions(&gif(320, 200)), Some((320, 200)));
        assert_eq!(parse_image_dimensions(&png(7, 7)[..23]), None);
        let mut bad = png(7, 7);
        bad[12] = b'X';
        assert_eq!(parse_image_dimensions(&bad), None);
    }

    #[test]
    fn webp_dimensions() {
        assert_eq!(
            parse_image_dimensions(&webp_lossy(100, 50)),
            Some((100, 50))
        );
        assert_eq!(
            parse_image_dimensions(&webp_lossless(16384, 1)),
            Some((16384, 1))
        );
        assert_eq!(
            parse_image_dimensions(&webp_lossless(321, 123)),
            Some((321, 123))
        );
        // Heights above 1024 use the top four bits, which sit in the last header byte.
        assert_eq!(
            parse_image_dimensions(&webp_lossless(5, 11_000)),
            Some((5, 11_000))
        );
        assert_eq!(
            parse_image_dimensions(&webp_extended(4000, 3000)),
            Some((4000, 3000))
        );
        assert_eq!(
            parse_image_dimensions(&webp_extended(1 << 24, 1)),
            Some((1 << 24, 1))
        );
        let mut bad = webp_lossy(10, 10);
        bad[23] = 0;
        assert_eq!(parse_image_dimensions(&bad), None);
        assert_eq!(parse_image_dimensions(&webp_lossy(10, 10)[..28]), None);
    }

    #[test]
    fn jpeg_skips_non_sof_markers() {
        for marker in [
            0xC0u8, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        ] {
            let mut v = vec![0xFF, 0xD8];
            v.extend(segment(0xE0, b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0"));
            v.extend(sof(marker, 800, 600));
            assert_eq!(parse_image_dimensions(&v), Some((800, 600)), "{marker:#x}");
        }
        // DHT, JPG, and DAC look like SOF markers but carry no dimensions.
        let mut v = vec![0xFF, 0xD8];
        v.extend(segment(0xC4, &[0u8; 20]));
        v.extend(segment(0xC8, &[0u8; 9]));
        v.extend(segment(0xCC, &[0u8; 4]));
        v.extend(sof(0xC0, 1234, 567));
        assert_eq!(parse_image_dimensions(&v), Some((1234, 567)));
        // Without a trailing SOF those segments yield nothing.
        let mut v = vec![0xFF, 0xD8];
        v.extend(segment(0xC4, &[0u8; 20]));
        v.extend(segment(0xC8, &[0u8; 9]));
        v.extend(segment(0xCC, &[0u8; 4]));
        assert_eq!(parse_image_dimensions(&v), None);
    }

    #[test]
    fn jpeg_fill_and_standalone_markers() {
        let mut v = vec![0xFF, 0xD8, 0xFF, 0xFF, 0xFF, 0xD0, 0xFF, 0x01];
        v.extend(sof(0xC2, 9, 8));
        assert_eq!(parse_image_dimensions(&v), Some((9, 8)));
    }

    #[test]
    fn jpeg_rejects_malformed() {
        let head = vec![0xFF, 0xD8];
        for len in [0u16, 1] {
            let mut v = head.clone();
            v.extend([0xFF, 0xE0]);
            v.extend(len.to_be_bytes());
            v.extend(sof(0xC0, 5, 5));
            assert_eq!(parse_image_dimensions(&v), None, "len {len}");
        }
        // Segment running past the end of the buffer.
        let mut v = head.clone();
        v.extend([0xFF, 0xE0, 0xFF, 0xFF, 0, 0]);
        assert_eq!(parse_image_dimensions(&v), None);
        // SOS and EOI end the header walk.
        let mut v = head.clone();
        v.extend(segment(0xDA, &[0u8; 6]));
        v.extend(sof(0xC0, 5, 5));
        assert_eq!(parse_image_dimensions(&v), None);
        assert_eq!(parse_image_dimensions(&[0xFF, 0xD8, 0xFF, 0xD9]), None);
        // Non-marker garbage and truncation.
        assert_eq!(
            parse_image_dimensions(&[0xFF, 0xD8, 0xFF, 0x12, 0x00]),
            None
        );
        assert_eq!(parse_image_dimensions(&[0xFF, 0xD8, 0xFF]), None);
        // SOF too short to hold dimensions. Following bytes exist, so only the segment
        // length (not end-of-buffer) can reject it.
        let mut v = head;
        v.extend(segment(0xC0, &[8, 0, 1]));
        v.extend(sof(0xC0, 7, 7));
        assert_eq!(parse_image_dimensions(&v), None);
    }

    #[test]
    fn jpeg_shortest_sof_with_dimensions() {
        // Length 7: the length field, precision, height, and width, with no components.
        let mut v = vec![0xFF, 0xD8];
        v.extend(segment(0xC0, &[8, 0x02, 0x58, 0x03, 0x20]));
        assert_eq!(parse_image_dimensions(&v), Some((800, 600)));
    }

    #[test]
    fn jpeg_segment_end_boundaries() {
        // Lengths below 2 are rejected; 2 is a valid empty payload.
        assert_eq!(jpeg_segment_end(&[0, 0, 9, 9], 0), None);
        assert_eq!(jpeg_segment_end(&[0, 1, 9, 9], 0), None);
        assert_eq!(jpeg_segment_end(&[0, 2, 9, 9], 0), Some(2));
        assert_eq!(jpeg_segment_end(&[0, 4, 9, 9], 0), Some(4));
        // Past the end of the buffer.
        assert_eq!(jpeg_segment_end(&[0, 5, 9, 9], 0), None);
        assert_eq!(jpeg_segment_end(&[0], 0), None);
        assert_eq!(jpeg_segment_end(&[0, 2], usize::MAX), None);
    }

    #[test]
    fn jpeg_empty_payload_segment_reaches_sof() {
        let mut v = vec![0xFF, 0xD8];
        v.extend(segment(0xE1, &[]));
        v.extend(sof(0xC0, 33, 22));
        assert_eq!(parse_image_dimensions(&v), Some((33, 22)));
    }

    #[test]
    fn jpeg_step_always_moves_forward() {
        let data = [
            0xFF, 0xD8, 0xFF, 0xFF, 0xFF, 0xD0, 0xFF, 0xE0, 0, 2, 0xFF, 0xC0,
        ];
        for pos in 0..data.len() + 2 {
            if let JpegStep::Continue(next) = jpeg_step(&data, pos) {
                assert!(next > pos && next <= data.len());
            }
        }
    }

    #[test]
    fn mime_ext_round_trip() {
        for m in [
            ImageMime::Png,
            ImageMime::Jpeg,
            ImageMime::Gif,
            ImageMime::Webp,
        ] {
            assert_eq!(ImageMime::from_ext(m.ext()), Some(m));
            assert!(m.mime().starts_with("image/"));
        }
        assert_eq!(ImageMime::from_ext("../x"), None);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Byte-wise prefix check for assertions (avoids `memcmp` unwinding).
    fn has_prefix(bytes: &[u8], pat: &[u8]) -> bool {
        if bytes.len() < pat.len() {
            return false;
        }
        for (i, want) in pat.iter().enumerate() {
            if bytes[i] != *want {
                return false;
            }
        }
        true
    }

    /// Fault class caught: a magic-byte check that matches a prefix, indexes past a short
    /// slice, or accepts a near-miss signature.
    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_image_sniff_mime_total() {
        let buf: [u8; 16] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 16);
        let bytes = &buf[..len];
        match sniff_image_mime(bytes) {
            Some(ImageMime::Png) => assert!(has_prefix(bytes, PNG_SIG)),
            Some(ImageMime::Jpeg) => assert!(has_prefix(bytes, &[0xFF, 0xD8, 0xFF])),
            Some(ImageMime::Gif) => {
                assert!(has_prefix(bytes, b"GIF87a") || has_prefix(bytes, b"GIF89a"))
            }
            Some(ImageMime::Webp) => {
                assert!(len >= 12 && has_prefix(bytes, b"RIFF") && has_prefix(&bytes[8..], b"WEBP"))
            }
            None => {}
        }
    }

    /// Fault class caught: header offsets read past a truncated slice, or `+ 1` / shifts
    /// that overflow on extreme dimensions.
    #[kani::proof]
    #[kani::unwind(10)]
    fn verify_image_parse_png_gif_webp_total() {
        let mut buf: [u8; 48] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 48);
        // Steer the symbolic header onto each parser, not just the sniffer's reject path.
        let kind: u8 = kani::any();
        kani::assume(kind < 5);
        match kind {
            0 => buf[..8].copy_from_slice(PNG_SIG),
            1 => buf[..6].copy_from_slice(b"GIF89a"),
            _ => {
                buf[..4].copy_from_slice(b"RIFF");
                buf[8..12].copy_from_slice(b"WEBP");
                let fourcc: &[u8; 4] = match kind {
                    2 => b"VP8 ",
                    3 => b"VP8L",
                    _ => b"VP8X",
                };
                buf[12..16].copy_from_slice(fourcc);
            }
        }
        if let Some((w, h)) = parse_image_dimensions(&buf[..len]) {
            assert!(w > 0 && h > 0);
        }
    }

    /// Fault class caught: a segment length below 2 that lets a segment end land inside or
    /// before its own length field, or an end offset past the buffer; and any walk step that
    /// does not move strictly forward within bounds. Because every step advances and is
    /// bounded by `len`, the walk terminates for input of any length.
    #[kani::proof]
    fn verify_image_parse_jpeg_sof_terminates() {
        let buf: [u8; 64] = kani::any();
        let len: usize = kani::any();
        kani::assume(len <= 64);
        let bytes = &buf[..len];
        let pos: usize = kani::any();

        if let JpegStep::Continue(next) = jpeg_step(bytes, pos) {
            assert!(next > pos);
            assert!(next <= len);
        }
        if let Some(end) = jpeg_segment_end(bytes, pos) {
            assert!(end >= pos + 2);
            assert!(end <= len);
        }
        // DHT, JPG, and DAC are never treated as dimension carriers.
        let marker: u8 = kani::any();
        if matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            assert!(!is_sof_marker(marker));
        }
    }

    /// Fault class caught: the loop around `jpeg_step` panicking or failing to terminate on
    /// a small JPEG-prefixed buffer.
    #[kani::proof]
    #[kani::unwind(26)]
    fn verify_image_parse_jpeg_walk_small() {
        let mut buf: [u8; 24] = kani::any();
        buf[..3].copy_from_slice(&[0xFF, 0xD8, 0xFF]);
        let len: usize = kani::any();
        kani::assume((3..=24).contains(&len));
        if let Some((w, h)) = parse_jpeg(&buf[..len]) {
            assert!(w <= 0xFFFF && h <= 0xFFFF);
        }
    }
}
