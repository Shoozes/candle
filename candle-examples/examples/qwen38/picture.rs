use anyhow::{ensure, Context, Result};
use candle_vlm::image::resize_pillow_bicubic;
use image::{ImageFormat, ImageReader, RgbImage};
use std::io::{Cursor, Read};
use std::path::Path;

// Patch size 16 and spatial merge 2 in the pinned projector/processor.
const MERGED_PATCH: u32 = 32;
const MAX_SOURCE_EDGE: u32 = 4096;
const MAX_FILE_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_IMAGE_ROWS: u32 = 64;

pub fn load(path: &Path) -> Result<RgbImage> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() <= MAX_FILE_BYTES,
        "expected a PNG or JPEG file of at most 16 MiB"
    );
    let mut bytes = Vec::new();
    file.take(MAX_FILE_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_FILE_BYTES, "image exceeds 16 MiB");
    decode(&bytes)
}

fn decode(bytes: &[u8]) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
        "expected a PNG or JPEG image"
    );
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_EDGE);
    limits.max_image_height = Some(MAX_SOURCE_EDGE);
    limits.max_alloc = Some(64 * 1024 * 1024);
    reader.limits(limits);
    let image = reader
        .decode()
        .context("decoding the Qwen image")?
        .into_rgb8();
    let (width, height) = size(image.width(), image.height())?;
    Ok(if image.dimensions() == (width, height) {
        image
    } else {
        resize_pillow_bicubic(&image, width, height)?
    })
}

// llama.cpp b11765 smart resize with a 64-row cap. Align without padding,
// then round down after proportional downscaling if the aligned area is too large.
fn size(width: u32, height: u32) -> Result<(u32, u32)> {
    ensure!(
        width > 0 && height > 0 && width.max(height) <= MAX_SOURCE_EDGE,
        "image dimensions must be in 1..=4096"
    );
    let align = MERGED_PATCH as f32;
    let rounded = |axis: u32| (axis as f32 / align).round_ties_even().max(1.) as u32;
    let mut cols = rounded(width);
    let mut rows = rounded(height);
    if cols * rows > MAX_IMAGE_ROWS {
        let pixel_limit = (MAX_IMAGE_ROWS * MERGED_PATCH * MERGED_PATCH) as f32;
        let scale = ((width * height) as f32 / pixel_limit).sqrt();
        let floor = |axis: u32| (axis as f32 / scale / align).floor().max(1.) as u32;
        cols = floor(width);
        rows = floor(height);
    }
    ensure!(
        cols * rows <= MAX_IMAGE_ROWS,
        "image aspect ratio exceeds the 64-row profile; crop the image"
    );
    Ok((cols * MERGED_PATCH, rows * MERGED_PATCH))
}

pub fn projected_rows(image: &RgbImage) -> usize {
    ((image.width() / MERGED_PATCH) * (image.height() / MERGED_PATCH)) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn reference_geometry_preserves_ratio_and_caps_rows() -> Result<()> {
        assert_eq!(size(256, 256)?, (256, 256));
        assert_eq!(size(240, 240)?, (256, 256));
        assert_eq!(size(400, 240)?, (320, 192));
        assert_eq!(size(80, 112)?, (64, 128));
        assert!(size(4096, 1).is_err());
        assert!(size(0, 1).is_err());
        Ok(())
    }

    #[test]
    fn png_file_resize_matches_pillow_rgb_bytes() -> Result<()> {
        let input = RgbImage::from_fn(240, 240, |x, y| {
            let primary = (u32::from(x >= 120) + 2 * u32::from(y >= 120)) % 3;
            image::Rgb(std::array::from_fn(|channel| {
                let c = channel as u32;
                ((if c == primary { 219 } else { 12 }) + (3 * x + 7 * y + 11 * c) % 23) as u8
            }))
        });
        let mut png = Cursor::new(Vec::new());
        input.write_to(&mut png, ImageFormat::Png)?;
        let resized = decode(png.get_ref())?;
        assert_eq!(resized.dimensions(), (256, 256));
        assert_eq!(projected_rows(&resized), 64);
        assert_eq!(
            format!("{:x}", Sha256::digest(resized.as_raw())),
            "ebcff12bf77a453f99db168c238c92a7a53f82b9e7e67e69f7989db67579d784"
        );
        assert!(decode(b"not an image").is_err());
        Ok(())
    }
}
