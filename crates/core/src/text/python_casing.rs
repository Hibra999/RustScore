//! CPython 3.13 lowercase with stable Unicode 15.1 semantics across Rust toolchains.

#[path = "python_casing_data.rs"]
mod data;

fn includes(ranges: &[(u32, u32)], code: u32) -> bool {
    let index = ranges.partition_point(|&(first, _)| first <= code);
    index > 0 && code <= ranges[index - 1].1
}

fn append_mapping(result: &mut String, ch: char) {
    let code = ch as u32;
    let index = data::MAPPING.partition_point(|&(first, _, _, _)| first <= code);
    if index > 0 {
        let (first, last, step, delta) = data::MAPPING[index - 1];
        if code <= last && (code - first).is_multiple_of(step) {
            let mapped =
                char::from_u32(code.wrapping_add_signed(delta)).expect("valid generated character");
            result.push(mapped);
            return;
        }
    }
    if let Some((_, expansion)) = data::EXPANSIONS.iter().find(|&&(value, _)| code == value) {
        result.push_str(expansion);
    } else {
        result.push(ch);
    }
}

pub(super) fn lowercase(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut result = String::with_capacity(text.len());
    if !text.contains('Σ') {
        for ch in text.chars() {
            append_mapping(&mut result, ch);
        }
        return result;
    }

    // A capital sigma is final when preceded by a cased character and not
    // followed by one, skipping case-ignorable characters on both sides.
    let mut preceding_cased = false;
    for (byte_index, ch) in text.char_indices() {
        if ch == 'Σ' && preceding_cased {
            let following = text[byte_index + ch.len_utf8()..]
                .chars()
                .find(|&next| !includes(data::IGNORED, next as u32));
            let following_cased = following.is_some_and(|next| includes(data::CASED, next as u32));
            result.push(if following_cased { 'σ' } else { 'ς' });
        } else {
            append_mapping(&mut result, ch);
        }
        if !includes(data::IGNORED, ch as u32) {
            preceding_cased = includes(data::CASED, ch as u32);
        }
    }
    result
}
