//! Pure UTF-8 char-safe middle truncation for tool outputs.

fn count_utf8_chars_bytes(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    for &b in bytes {
        if (b & 0xC0) != 0x80 {
            count += 1;
        }
    }
    count
}

fn byte_index_of_char(bytes: &[u8], target_char: usize) -> Option<usize> {
    let mut seen = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        if (b & 0xC0) != 0x80 {
            if seen == target_char {
                return Some(idx);
            }
            seen += 1;
        }
    }
    None
}

/// Computes `(head_end_byte, tail_start_byte, removed_chars)` for UTF-8 bytes.
///
/// When `total_chars <= max_chars`, returns `(bytes.len(), bytes.len(), 0)`.
/// Otherwise returns byte offsets on UTF-8 char boundaries such that
/// `bytes[..head_end]` holds `max_chars / 2` chars and `bytes[tail_start..]`
/// holds `max_chars - (max_chars / 2)` chars.
pub fn split_middle_utf8_bounds(bytes: &[u8], max_chars: usize) -> (usize, usize, usize) {
    let total_chars = count_utf8_chars_bytes(bytes);
    if total_chars <= max_chars {
        return (bytes.len(), bytes.len(), 0);
    }

    let head_chars = max_chars / 2;
    let tail_chars = max_chars.saturating_sub(head_chars);
    let removed = total_chars.saturating_sub(max_chars);

    let head_end = if head_chars == 0 {
        0
    } else {
        byte_index_of_char(bytes, head_chars).unwrap_or(bytes.len())
    };

    let tail_start = if tail_chars == 0 {
        bytes.len()
    } else {
        let tail_start_char = total_chars.saturating_sub(tail_chars);
        byte_index_of_char(bytes, tail_start_char).unwrap_or(bytes.len())
    };

    (head_end, tail_start, removed)
}

/// Splits `text` into `(head, tail, removed_chars)` respecting UTF-8 char boundaries.
///
/// When `text.chars().count() <= max_chars`, returns `(text, "", 0)`.
/// Otherwise keeps `head_chars = max_chars / 2` leading characters and
/// `tail_chars = max_chars - head_chars` trailing characters, returning the count
/// of omitted characters in the middle.
pub fn split_middle_utf8(text: &str, max_chars: usize) -> (&str, &str, usize) {
    let (head_end, tail_start, removed) = split_middle_utf8_bounds(text.as_bytes(), max_chars);
    let head = text.get(..head_end).unwrap_or("");
    let tail = text.get(tail_start..).unwrap_or("");
    (head, tail, removed)
}

/// Trims pre-split `(head_text, tail_text)` to at most `max_chars` total characters
/// without crossing the seam between `head_text` and `tail_text`.
///
/// When `head_chars + tail_chars <= max_chars`, both slices are returned verbatim
/// (`removed_chars == 0`) so callers can insert a byte-omission marker at the original
/// split boundary rather than at EOF.
pub fn split_halves_utf8<'a>(
    head_text: &'a str,
    tail_text: &'a str,
    max_chars: usize,
) -> (&'a str, &'a str, usize) {
    let head_total = count_utf8_chars_bytes(head_text.as_bytes());
    let tail_total = count_utf8_chars_bytes(tail_text.as_bytes());
    let total = head_total.saturating_add(tail_total);
    if total <= max_chars {
        return (head_text, tail_text, 0);
    }

    let target_head = max_chars / 2;
    let target_tail = max_chars.saturating_sub(target_head);
    let head_surplus = target_head.saturating_sub(head_total);
    let tail_surplus = target_tail.saturating_sub(tail_total);
    let kept_head = head_total.min(target_head.saturating_add(tail_surplus));
    let kept_tail = tail_total.min(target_tail.saturating_add(head_surplus));

    let head = if kept_head == 0 {
        ""
    } else {
        let end_byte =
            byte_index_of_char(head_text.as_bytes(), kept_head).unwrap_or(head_text.len());
        head_text.get(..end_byte).unwrap_or("")
    };

    let tail = if kept_tail == 0 {
        ""
    } else {
        let start_char = tail_total.saturating_sub(kept_tail);
        let start_byte =
            byte_index_of_char(tail_text.as_bytes(), start_char).unwrap_or(tail_text.len());
        tail_text.get(start_byte..).unwrap_or("")
    };

    let removed = total.saturating_sub(max_chars);
    (head, tail, removed)
}

/// Middle-truncates `text` to at most `max_chars` kept characters, inserting `marker`
/// between the head and tail when truncation occurs.
pub fn middle_truncate_utf8(text: &str, max_chars: usize, marker: &str) -> String {
    let (head, tail, removed) = split_middle_utf8(text, max_chars);
    if removed == 0 {
        return text.to_string();
    }
    let mut out = String::with_capacity(head.len() + marker.len() + tail.len());
    out.push_str(head);
    out.push_str(marker);
    out.push_str(tail);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_short_strings_verbatim() {
        let s = "hello 🌍 世界";
        assert_eq!(split_middle_utf8(s, 100), (s, "", 0));
        assert_eq!(middle_truncate_utf8(s, 100, "..."), s);
    }

    #[test]
    fn truncates_multibyte_utf8_cleanly() {
        let s = "αβγδεζηθικλμ";
        let (h, t, removed) = split_middle_utf8(s, 5);
        assert_eq!(h, "αβ");
        assert_eq!(t, "κλμ");
        assert_eq!(removed, 7);
        assert_eq!(middle_truncate_utf8(s, 5, "|"), "αβ|κλμ");
    }

    #[test]
    fn handles_zero_and_one_max_chars() {
        let s = "🚀🦀✨";
        assert_eq!(split_middle_utf8(s, 0), ("", "", 3));
        assert_eq!(split_middle_utf8(s, 1), ("", "✨", 2));
        assert_eq!(split_middle_utf8("", 0), ("", "", 0));
    }

    #[test]
    fn split_halves_preserves_seam_and_balances_surplus() {
        // Fits within max_chars: both halves returned separately so marker stays at seam
        assert_eq!(split_halves_utf8("HEAD", "TAIL", 10), ("HEAD", "TAIL", 0));
        assert_eq!(split_halves_utf8("HEAD", "TAIL", 8), ("HEAD", "TAIL", 0));

        // Balanced truncation on multibyte halves
        assert_eq!(split_halves_utf8("αβγδε", "ζηθικ", 5), ("αβ", "θικ", 5));

        // Short head transfers remaining budget to tail
        assert_eq!(split_halves_utf8("🦀", "abcdefg", 5), ("🦀", "defg", 3));

        // Short tail transfers remaining budget to head
        assert_eq!(split_halves_utf8("abcdefg", "🦀", 5), ("abcd", "🦀", 3));

        // Zero and one max_chars
        assert_eq!(split_halves_utf8("ab", "cd", 0), ("", "", 4));
        assert_eq!(split_halves_utf8("ab", "cd", 1), ("", "d", 3));
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    /// Fault class caught: computing head/tail offsets in bytes instead of UTF-8
    /// codepoints lands mid-character, or off-by-one fails `head + tail == max_chars`.
    #[kani::proof]
    #[kani::unwind(26)]
    fn verify_bash_middle_truncate_utf8_bounds() {
        const CHARS: [&[u8]; 4] = [
            "a".as_bytes(),
            "é".as_bytes(),
            "世".as_bytes(),
            "🦀".as_bytes(),
        ];
        let count: usize = kani::any();
        kani::assume(count <= 6);
        let mut buf = [0u8; 24];
        let mut len = 0usize;
        for i in 0..6 {
            if i < count {
                let idx: usize = kani::any();
                kani::assume(idx < CHARS.len());
                let bytes = CHARS[idx];
                let mut j = 0usize;
                while j < bytes.len() {
                    buf[len] = bytes[j];
                    len += 1;
                    j += 1;
                }
            }
        }
        let slice = &buf[..len];
        let max_chars: usize = kani::any();
        kani::assume(max_chars <= 8);

        let total = count_utf8_chars_bytes(slice);
        assert_eq!(total, count);
        let (head_end, tail_start, removed) = split_middle_utf8_bounds(slice, max_chars);
        assert!(head_end <= len);
        assert!(tail_start <= len);
        assert!(head_end <= tail_start);
        assert!(head_end == len || (slice[head_end] & 0xC0) != 0x80);
        assert!(tail_start == len || (slice[tail_start] & 0xC0) != 0x80);

        if total <= max_chars {
            assert_eq!(removed, 0);
            assert_eq!(head_end, len);
            assert_eq!(tail_start, len);
        } else {
            assert_eq!(removed, total - max_chars);
            assert_eq!(
                count_utf8_chars_bytes(&slice[..head_end])
                    + count_utf8_chars_bytes(&slice[tail_start..]),
                max_chars
            );
        }
    }

    /// Fault class caught: slicing `&str` via `split_middle_utf8` fails on boundary
    /// conditions (`""`, single multi-byte chars, mixed 1/2/3/4-byte sequences, `max_chars == 0`).
    #[kani::proof]
    #[kani::unwind(30)]
    fn verify_bash_middle_truncate_utf8() {
        const SAMPLES: [&str; 8] = ["", "a", "🦀", "aé", "🦀a", "aé世🦀", "🦀世éa", "a🦀b世céd"];
        let sample_idx: usize = kani::any();
        kani::assume(sample_idx < SAMPLES.len());
        let text = SAMPLES[sample_idx];
        let max_chars: usize = kani::any();
        kani::assume(max_chars <= 10);

        let total = count_utf8_chars_bytes(text.as_bytes());
        let (head, tail, removed) = split_middle_utf8(text, max_chars);
        assert!(text.starts_with(head));
        assert!(text.ends_with(tail));
        if total <= max_chars {
            assert_eq!(removed, 0);
            assert_eq!(head, text);
            assert_eq!(tail, "");
        } else {
            assert_eq!(removed, total - max_chars);
            assert_eq!(
                count_utf8_chars_bytes(head.as_bytes()) + count_utf8_chars_bytes(tail.as_bytes()),
                max_chars
            );
            assert!(head.len() + tail.len() <= text.len());
        }
    }

    /// Fault class caught: byte-capped output losing its head/tail split point when
    /// `head_chars + tail_chars <= max_chars`, or crossing the seam when one half is shorter.
    #[kani::proof]
    #[kani::unwind(20)]
    fn verify_split_halves_utf8() {
        const HALVES: [&str; 5] = ["", "a", "🦀", "aé世", "αβγδε"];
        let h_idx: usize = kani::any();
        let t_idx: usize = kani::any();
        kani::assume(h_idx < HALVES.len());
        kani::assume(t_idx < HALVES.len());
        let head_in = HALVES[h_idx];
        let tail_in = HALVES[t_idx];
        let max_chars: usize = kani::any();
        kani::assume(max_chars <= 12);

        let total =
            count_utf8_chars_bytes(head_in.as_bytes()) + count_utf8_chars_bytes(tail_in.as_bytes());
        let (head, tail, removed) = split_halves_utf8(head_in, tail_in, max_chars);
        assert!(head_in.starts_with(head));
        assert!(tail_in.ends_with(tail));
        if total <= max_chars {
            assert_eq!(head, head_in);
            assert_eq!(tail, tail_in);
            assert_eq!(removed, 0);
        } else {
            assert_eq!(removed, total - max_chars);
            assert_eq!(
                count_utf8_chars_bytes(head.as_bytes()) + count_utf8_chars_bytes(tail.as_bytes()),
                max_chars
            );
        }
    }
}
