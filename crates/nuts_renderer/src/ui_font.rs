//! Built-in procedural 8x12 ASCII bitmap font for the GPU UI pass.
//!
//! The atlas is generated at renderer startup. It covers every printable
//! ASCII character (`32..=126`) and is intentionally dependency-free: no font
//! files are loaded from disk.

/// Width of one glyph cell in the atlas.
pub const CELL_WIDTH: u32 = 8;
/// Height of one glyph cell in the atlas.
pub const CELL_HEIGHT: u32 = 12;
const COLUMNS: u32 = 16;
const ROWS: u32 = 6;
const WIDTH: u32 = COLUMNS * CELL_WIDTH;
const HEIGHT: u32 = ROWS * CELL_HEIGHT;
const GLYPH_WIDTH: usize = 5;
const GLYPH_HEIGHT: usize = 7;

pub struct UiFontAtlas {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl UiFontAtlas {
    pub fn generate() -> Self {
        let mut pixels = vec![0u8; (WIDTH * HEIGHT * 4) as usize];
        for code in 32u32..=126 {
            let character = char::from_u32(code).unwrap_or('?');
            let bitmap = glyph_bitmap(character);
            let slot = code - 32;
            let cell_x = (slot % COLUMNS) * CELL_WIDTH;
            let cell_y = (slot / COLUMNS) * CELL_HEIGHT;
            for y in 0..GLYPH_HEIGHT {
                for x in 0..GLYPH_WIDTH {
                    if !bitmap[y][x] {
                        continue;
                    }
                    let px = cell_x + 1 + x as u32;
                    let py = cell_y + 2 + y as u32;
                    let index = ((py * WIDTH + px) * 4) as usize;
                    pixels[index] = 255;
                    pixels[index + 1] = 255;
                    pixels[index + 2] = 255;
                    pixels[index + 3] = 255;
                }
            }
        }
        Self {
            width: WIDTH,
            height: HEIGHT,
            pixels,
        }
    }

    pub fn glyph_uv(character: char) -> [f32; 4] {
        let code = character as u32;
        let code = if (32..=126).contains(&code) { code } else { 63 };
        let slot = code - 32;
        let column = slot % COLUMNS;
        let row = slot / COLUMNS;
        [
            column as f32 * CELL_WIDTH as f32 / WIDTH as f32,
            row as f32 * CELL_HEIGHT as f32 / HEIGHT as f32,
            (column + 1) as f32 * CELL_WIDTH as f32 / WIDTH as f32,
            (row + 1) as f32 * CELL_HEIGHT as f32 / HEIGHT as f32,
        ]
    }

    pub fn cell_size() -> (f32, f32) {
        (CELL_WIDTH as f32, CELL_HEIGHT as f32)
    }
}

fn glyph_bitmap(character: char) -> [[bool; GLYPH_WIDTH]; GLYPH_HEIGHT] {
    let mut bitmap = [[false; GLYPH_WIDTH]; GLYPH_HEIGHT];
    let normalized = character.to_ascii_uppercase();
    let mut line = |x0: i32, y0: i32, x1: i32, y1: i32| {
        draw_line(&mut bitmap, x0, y0, x1, y1);
    };
    match normalized {
        'A' => {
            line(0, 6, 0, 1);
            line(0, 1, 2, 0);
            line(2, 0, 4, 1);
            line(4, 1, 4, 6);
            line(0, 4, 4, 4);
        }
        'B' => {
            line(0, 0, 0, 6);
            line(0, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 3, 3);
            line(3, 3, 0, 3);
            line(3, 3, 4, 4);
            line(4, 4, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 0, 6);
        }
        'C' => {
            line(4, 1, 3, 0);
            line(3, 0, 1, 0);
            line(1, 0, 0, 1);
            line(0, 1, 0, 5);
            line(0, 5, 1, 6);
            line(1, 6, 3, 6);
            line(3, 6, 4, 5);
        }
        'D' => {
            line(0, 0, 0, 6);
            line(0, 0, 3, 0);
            line(3, 0, 4, 2);
            line(4, 2, 4, 4);
            line(4, 4, 3, 6);
            line(3, 6, 0, 6);
        }
        'E' => {
            line(4, 0, 0, 0);
            line(0, 0, 0, 6);
            line(0, 6, 4, 6);
            line(0, 3, 3, 3);
        }
        'F' => {
            line(4, 0, 0, 0);
            line(0, 0, 0, 6);
            line(0, 3, 3, 3);
        }
        'G' => {
            line(4, 1, 3, 0);
            line(3, 0, 1, 0);
            line(1, 0, 0, 1);
            line(0, 1, 0, 5);
            line(0, 5, 1, 6);
            line(1, 6, 3, 6);
            line(3, 6, 4, 5);
            line(4, 5, 4, 3);
            line(4, 3, 2, 3);
        }
        'H' => {
            line(0, 0, 0, 6);
            line(4, 0, 4, 6);
            line(0, 3, 4, 3);
        }
        'I' => {
            line(1, 0, 3, 0);
            line(2, 0, 2, 6);
            line(1, 6, 3, 6);
        }
        'J' => {
            line(3, 0, 3, 5);
            line(3, 5, 2, 6);
            line(2, 6, 1, 6);
            line(1, 6, 0, 5);
        }
        'K' => {
            line(0, 0, 0, 6);
            line(4, 0, 0, 3);
            line(0, 3, 4, 6);
        }
        'L' => {
            line(0, 0, 0, 6);
            line(0, 6, 4, 6);
        }
        'M' => {
            line(0, 6, 0, 0);
            line(0, 0, 2, 2);
            line(2, 2, 4, 0);
            line(4, 0, 4, 6);
        }
        'N' => {
            line(0, 6, 0, 0);
            line(0, 0, 4, 6);
            line(4, 6, 4, 0);
        }
        'O' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
            line(0, 5, 0, 1);
            line(0, 1, 1, 0);
        }
        'P' => {
            line(0, 6, 0, 0);
            line(0, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 3, 3);
            line(3, 3, 0, 3);
        }
        'Q' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
            line(0, 5, 0, 1);
            line(0, 1, 1, 0);
            line(2, 4, 4, 6);
        }
        'R' => {
            line(0, 6, 0, 0);
            line(0, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 3, 3);
            line(3, 3, 0, 3);
            line(2, 3, 4, 6);
        }
        'S' => {
            line(4, 1, 3, 0);
            line(3, 0, 1, 0);
            line(1, 0, 0, 1);
            line(0, 1, 0, 2);
            line(0, 2, 1, 3);
            line(1, 3, 3, 3);
            line(3, 3, 4, 4);
            line(4, 4, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
        }
        'T' => {
            line(0, 0, 4, 0);
            line(2, 0, 2, 6);
        }
        'U' => {
            line(0, 0, 0, 5);
            line(0, 5, 1, 6);
            line(1, 6, 3, 6);
            line(3, 6, 4, 5);
            line(4, 5, 4, 0);
        }
        'V' => {
            line(0, 0, 2, 6);
            line(2, 6, 4, 0);
        }
        'W' => {
            line(0, 0, 1, 6);
            line(1, 6, 2, 3);
            line(2, 3, 3, 6);
            line(3, 6, 4, 0);
        }
        'X' => {
            line(0, 0, 4, 6);
            line(4, 0, 0, 6);
        }
        'Y' => {
            line(0, 0, 2, 3);
            line(4, 0, 2, 3);
            line(2, 3, 2, 6);
        }
        'Z' => {
            line(0, 0, 4, 0);
            line(4, 0, 0, 6);
            line(0, 6, 4, 6);
        }
        '0' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
            line(0, 5, 0, 1);
            line(0, 1, 1, 0);
            line(0, 5, 4, 1);
        }
        '1' => {
            line(1, 1, 2, 0);
            line(2, 0, 2, 6);
            line(1, 6, 3, 6);
        }
        '2' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 0, 6);
            line(0, 6, 4, 6);
        }
        '3' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 3, 3);
            line(3, 3, 2, 3);
            line(3, 3, 4, 4);
            line(4, 4, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
        }
        '4' => {
            line(3, 6, 3, 0);
            line(3, 0, 0, 4);
            line(0, 4, 4, 4);
        }
        '5' => {
            line(4, 0, 1, 0);
            line(1, 0, 0, 3);
            line(0, 3, 3, 3);
            line(3, 3, 4, 4);
            line(4, 4, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
        }
        '6' => {
            line(3, 0, 1, 0);
            line(1, 0, 0, 2);
            line(0, 2, 0, 5);
            line(0, 5, 1, 6);
            line(1, 6, 3, 6);
            line(3, 6, 4, 5);
            line(4, 5, 4, 4);
            line(4, 4, 3, 3);
            line(3, 3, 1, 3);
            line(1, 3, 0, 4);
        }
        '7' => {
            line(0, 0, 4, 0);
            line(4, 0, 1, 6);
        }
        '8' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 3, 3);
            line(3, 3, 1, 3);
            line(1, 3, 0, 2);
            line(0, 2, 0, 1);
            line(0, 1, 1, 0);
            line(1, 3, 0, 4);
            line(0, 4, 0, 5);
            line(0, 5, 1, 6);
            line(1, 6, 3, 6);
            line(3, 6, 4, 5);
            line(4, 5, 4, 4);
            line(4, 4, 3, 3);
        }
        '9' => {
            line(4, 1, 3, 0);
            line(3, 0, 1, 0);
            line(1, 0, 0, 1);
            line(0, 1, 0, 2);
            line(0, 2, 1, 3);
            line(1, 3, 3, 3);
            line(3, 3, 4, 4);
            line(4, 4, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
        }
        '!' => {
            line(2, 0, 2, 4);
            line(2, 6, 2, 6);
        }
        '"' => {
            line(1, 0, 1, 2);
            line(3, 0, 3, 2);
        }
        '#' => {
            line(1, 0, 1, 6);
            line(3, 0, 3, 6);
            line(0, 2, 4, 2);
            line(0, 4, 4, 4);
        }
        '$' => {
            line(4, 1, 3, 0);
            line(3, 0, 1, 0);
            line(1, 0, 0, 1);
            line(0, 1, 0, 2);
            line(0, 2, 1, 3);
            line(1, 3, 3, 3);
            line(3, 3, 4, 4);
            line(4, 4, 4, 5);
            line(4, 5, 3, 6);
            line(3, 6, 1, 6);
            line(1, 6, 0, 5);
            line(2, 0, 2, 6);
        }
        '%' => {
            line(0, 5, 4, 1);
            line(0, 1, 1, 2);
            line(3, 5, 4, 6);
        }
        '&' => {
            line(4, 6, 0, 3);
            line(0, 3, 1, 0);
            line(1, 0, 3, 1);
            line(3, 1, 2, 3);
            line(2, 3, 0, 5);
            line(0, 5, 2, 6);
            line(2, 6, 4, 4);
        }
        '\'' => {
            line(2, 0, 2, 2);
        }
        '(' => {
            line(3, 0, 1, 2);
            line(1, 2, 1, 4);
            line(1, 4, 3, 6);
        }
        ')' => {
            line(1, 0, 3, 2);
            line(3, 2, 3, 4);
            line(3, 4, 1, 6);
        }
        '*' => {
            line(2, 0, 2, 4);
            line(0, 1, 4, 3);
            line(4, 1, 0, 3);
        }
        '+' => {
            line(2, 1, 2, 5);
            line(0, 3, 4, 3);
        }
        ',' => {
            line(2, 5, 2, 6);
            line(2, 6, 1, 6);
        }
        '-' => {
            line(0, 3, 4, 3);
        }
        '.' => {
            line(2, 6, 2, 6);
        }
        '/' => {
            line(0, 6, 4, 0);
        }
        ':' => {
            line(2, 2, 2, 2);
            line(2, 5, 2, 5);
        }
        ';' => {
            line(2, 2, 2, 2);
            line(2, 5, 2, 6);
            line(2, 6, 1, 6);
        }
        '<' => {
            line(4, 1, 0, 3);
            line(0, 3, 4, 5);
        }
        '=' => {
            line(0, 2, 4, 2);
            line(0, 4, 4, 4);
        }
        '>' => {
            line(0, 1, 4, 3);
            line(4, 3, 0, 5);
        }
        '?' => {
            line(1, 0, 3, 0);
            line(3, 0, 4, 1);
            line(4, 1, 4, 2);
            line(4, 2, 2, 4);
            line(2, 4, 2, 5);
            line(2, 6, 2, 6);
        }
        '@' => {
            line(4, 2, 3, 1);
            line(3, 1, 1, 1);
            line(1, 1, 0, 2);
            line(0, 2, 0, 5);
            line(0, 5, 2, 6);
            line(2, 6, 4, 5);
            line(1, 3, 1, 5);
            line(1, 5, 3, 5);
            line(3, 3, 3, 5);
        }
        '[' => {
            line(3, 0, 1, 0);
            line(1, 0, 1, 6);
            line(1, 6, 3, 6);
        }
        '\\' => {
            line(0, 0, 4, 6);
        }
        ']' => {
            line(1, 0, 3, 0);
            line(3, 0, 3, 6);
            line(3, 6, 1, 6);
        }
        '^' => {
            line(0, 2, 2, 0);
            line(2, 0, 4, 2);
        }
        '_' => {
            line(0, 6, 4, 6);
        }
        '`' => {
            line(0, 0, 2, 2);
        }
        '{' => {
            line(3, 0, 2, 1);
            line(2, 1, 2, 2);
            line(2, 2, 1, 3);
            line(1, 3, 2, 4);
            line(2, 4, 2, 5);
            line(2, 5, 3, 6);
        }
        '|' => {
            line(2, 0, 2, 6);
        }
        '}' => {
            line(1, 0, 2, 1);
            line(2, 1, 2, 2);
            line(2, 2, 3, 3);
            line(3, 3, 2, 4);
            line(2, 4, 2, 5);
            line(2, 5, 1, 6);
        }
        '~' => {
            line(0, 3, 1, 2);
            line(1, 2, 3, 4);
            line(3, 4, 4, 3);
        }
        ' ' => {}
        _ => {
            line(0, 0, 4, 0);
            line(4, 0, 4, 6);
            line(4, 6, 0, 6);
            line(0, 6, 0, 0);
        }
    }
    bitmap
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atlas_covers_printable_ascii() {
        let atlas = UiFontAtlas::generate();
        assert_eq!(atlas.width, WIDTH);
        assert_eq!(atlas.height, HEIGHT);
        assert_eq!(atlas.pixels.len(), (WIDTH * HEIGHT * 4) as usize);
        for code in 33u32..=126 {
            let uv = UiFontAtlas::glyph_uv(char::from_u32(code).unwrap_or('?'));
            assert!(uv[0] >= 0.0 && uv[2] <= 1.0);
            assert!(uv[1] >= 0.0 && uv[3] <= 1.0);
        }
        assert_eq!(UiFontAtlas::cell_size(), (8.0, 12.0));
    }
}

fn draw_line(bitmap: &mut [[bool; GLYPH_WIDTH]; GLYPH_HEIGHT], x0: i32, y0: i32, x1: i32, y1: i32) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut error = dx + dy;
    let mut x = x0;
    let mut y = y0;
    loop {
        if (0..GLYPH_WIDTH as i32).contains(&x) && (0..GLYPH_HEIGHT as i32).contains(&y) {
            bitmap[y as usize][x as usize] = true;
        }
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * error;
        if e2 >= dy {
            error += dy;
            x += sx;
        }
        if e2 <= dx {
            error += dx;
            y += sy;
        }
    }
}
