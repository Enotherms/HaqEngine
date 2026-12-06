//! The status panel drawn on presented frames: a small built-in 5x7 pixel font rendered on the CPU
//! into packed pixels that are copied onto each image.

/// Glyph width and height in font pixels.
pub const GLYPH_W: u32 = 5;
pub const GLYPH_H: u32 = 7;
/// Font pixels between glyphs and around the text.
pub const GAP: u32 = 1;
pub const PAD: u32 = 2;
/// Most characters a panel holds; longer text is cut.
pub const MAX_CHARS: usize = 32;
/// Panel colours as 0xAARRGGBB.
pub const BACKGROUND: u32 = 0xFF10_1010;
pub const FOREGROUND: u32 = 0xFFE8_E8E8;

/// Rows top to bottom, five bits each, the leftmost pixel in bit 4.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'B' => [0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E],
        'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
        'D' => [0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C],
        'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
        'F' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10],
        'G' => [0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F],
        'H' => [0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
        'I' => [0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E],
        'J' => [0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C],
        'K' => [0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11],
        'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
        'M' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'N' => [0x11, 0x11, 0x19, 0x15, 0x13, 0x11, 0x11],
        'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'P' => [0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10],
        'Q' => [0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D],
        'R' => [0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11],
        'S' => [0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E],
        'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'U' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
        'W' => [0x11, 0x11, 0x11, 0x15, 0x15, 0x15, 0x0A],
        'X' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'Y' => [0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04],
        'Z' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        ':' => [0x00, 0x0C, 0x0C, 0x00, 0x0C, 0x0C, 0x00],
        '/' => [0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10],
        '%' => [0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        _ => [0; 7],
    }
}

/// Rendered panel pixels, row by row, as 0xAARRGGBB.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Panel {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
}

/// The panel size for `chars` characters at `scale`.
pub fn panel_size(chars: usize, scale: u32) -> (u32, u32) {
    let chars = chars.clamp(1, MAX_CHARS) as u32;
    ((chars * (GLYPH_W + GAP) - GAP + 2 * PAD) * scale, (GLYPH_H + 2 * PAD) * scale)
}

/// Renders `text` (upper-cased, cut to [`MAX_CHARS`]) at `scale` pixels per font pixel.
pub fn render_panel(text: &str, scale: u32) -> Panel {
    let scale = scale.max(1);
    let chars: Vec<char> = text.chars().flat_map(char::to_uppercase).take(MAX_CHARS).collect();
    let (width, height) = panel_size(chars.len(), scale);
    let mut pixels = vec![BACKGROUND; (width * height) as usize];
    for (i, &c) in chars.iter().enumerate() {
        let rows = glyph(c);
        let x0 = PAD + i as u32 * (GLYPH_W + GAP);
        for (gy, bits) in rows.iter().enumerate() {
            for gx in 0..GLYPH_W {
                if bits & (0x10 >> gx) == 0 {
                    continue;
                }
                for sy in 0..scale {
                    let y = (PAD + gy as u32) * scale + sy;
                    let row = (y * width) as usize;
                    for sx in 0..scale {
                        let x = (x0 + gx) * scale + sx;
                        pixels[row + x as usize] = FOREGROUND;
                    }
                }
            }
        }
    }
    Panel { width, height, pixels }
}

/// A 0xAARRGGBB pixel as the four bytes a BGRA8 (`bgra` true) or RGBA8 image stores.
pub fn pixel_bytes(argb: u32, bgra: bool) -> [u8; 4] {
    let [b, g, r, a] = argb.to_le_bytes();
    if bgra {
        [b, g, r, a]
    } else {
        [r, g, b, a]
    }
}

/// The panel's status line.
pub fn overlay_text(real_fps: f32, multiplier: u32, gpu_ms: Option<f32>) -> String {
    let out = real_fps * multiplier as f32;
    let gpu = gpu_ms.map(|g| format!(" GPU {g:.1}MS")).unwrap_or_default();
    format!("HQ {multiplier}X {real_fps:.0}/{out:.0} FPS{gpu}")
}

/// The panel scale for an image `height` pixels tall: 2 up to 1080 lines, then 3.
pub fn overlay_scale(height: u32) -> u32 {
    if height > 1080 {
        3
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyphs_cover_the_text_set() {
        for c in "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ.:/%-".chars() {
            assert_ne!(glyph(c), [0; 7], "{c}");
            assert!(glyph(c).iter().all(|r| *r < 0x20), "{c} fits 5 bits");
        }
        assert_eq!(glyph(' '), [0; 7]);
    }

    #[test]
    fn panel_size_matches_text() {
        let p = render_panel("HQ 2X", 2);
        assert_eq!((p.width, p.height), ((5 * 6 - 1 + 4) * 2, (7 + 4) * 2));
        assert_eq!(p.pixels.len(), (p.width * p.height) as usize);
        assert_eq!(panel_size(100, 1), panel_size(MAX_CHARS, 1));
    }

    #[test]
    fn unknown_chars_render_blank() {
        let p = render_panel("~", 1);
        assert!(p.pixels.iter().all(|&px| px == BACKGROUND));
    }

    #[test]
    fn glyph_pixels_land_where_the_bitmap_says() {
        let p = render_panel("1", 1);
        let at = |x: u32, y: u32| p.pixels[(y * p.width + x) as usize];
        assert_eq!(at(PAD + 2, PAD), FOREGROUND, "top of the 1");
        assert_eq!(at(PAD, PAD), BACKGROUND);
        assert_eq!(at(PAD + 1, PAD + 6), FOREGROUND, "base of the 1");
        assert_eq!(at(0, 0), BACKGROUND);
    }

    #[test]
    fn lower_case_is_drawn_upper() {
        assert_eq!(render_panel("fps", 1), render_panel("FPS", 1));
    }

    #[test]
    fn pixel_bytes_follow_the_format() {
        assert_eq!(pixel_bytes(0xFF11_2233, true), [0x33, 0x22, 0x11, 0xFF]);
        assert_eq!(pixel_bytes(0xFF11_2233, false), [0x11, 0x22, 0x33, 0xFF]);
    }

    #[test]
    fn text_format() {
        assert_eq!(overlay_text(29.8, 2, Some(1.84)), "HQ 2X 30/60 FPS GPU 1.8MS");
        assert_eq!(overlay_text(20.0, 3, None), "HQ 3X 20/60 FPS");
        assert!(overlay_text(240.0, 4, Some(12.3)).len() <= MAX_CHARS);
    }

    #[test]
    fn scale_grows_on_tall_images() {
        assert_eq!(overlay_scale(800), 2);
        assert_eq!(overlay_scale(1440), 3);
    }
}
