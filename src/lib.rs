pub mod ctc_net;
pub mod glyph_math;
pub mod image_io;
pub mod model;
pub mod res_ctc_net;
pub mod tensor;
pub mod trn_ctc_net;
pub mod weightspace;

/// Number of printable ASCII classes: 0x20 (' ') through 0x7E ('~').
pub const NUM_CLASSES: usize = 95;
pub const ASCII_START: u8 = 32;
pub const IMG_SIZE: usize = 32;

#[inline]
pub fn class_to_char(idx: usize) -> char {
    ((ASCII_START as usize + idx) as u8) as char
}

#[inline]
pub fn char_to_class(ch: char) -> Option<usize> {
    let b = ch as u32;
    if (32..=126).contains(&b) {
        Some((b - 32) as usize)
    } else {
        None
    }
}
