use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use image::{Rgb, RgbImage, RgbaImage, imageops};
use std::path::Path;

pub(crate) fn prepare(path: &Path) -> Result<Tensor> {
    let pixels = image::open(path).with_context(|| format!("opening {}", path.display()))?;
    let rgb = composite(&pixels.to_rgba8())?;
    // Resize before shared DINO normalization to retain bilinear filtering.
    let resized = imageops::resize(&rgb, 512, 512, imageops::FilterType::Triangle);
    Ok(mage_inference::input::normalize(&resized, 512)
        .map_err(anyhow::Error::from_boxed)?
        .squeeze(0)?)
}

fn composite(image: &RgbaImage) -> Result<RgbImage> {
    let (w, h) = image.dimensions();
    let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
    let mut masked = false;
    for (x, y, p) in image.enumerate_pixels() {
        masked |= p[3] < 255;
        if p[3] != 0 {
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    ensure!(right > left && bottom > top, "empty foreground");
    // Opaque inputs follow upstream --no-remove-bg: use the full frame.
    let (width, height) = (right - left, bottom - top);
    let side = (width.max(height) as f32 / 0.85) as u32;
    let (out_w, out_h) = if masked { (side, side) } else { (w, h) };
    ensure!(u64::from(out_w) * u64::from(out_h) <= 100_000_000, "image too large");
    let mut output = RgbImage::from_pixel(out_w, out_h, Rgb([127; 3]));
    for y in 0..height {
        for x in 0..width {
            let pixel = image.get_pixel(left + x, top + y);
            let alpha = f32::from(pixel[3]) / 255.;
            let rgb = std::array::from_fn(|i| (f32::from(pixel[i]) * alpha + 127.5 * (1. - alpha)) as u8);
            output.put_pixel(x + (out_w-width)/2, y + (out_h-height)/2, Rgb(rgb));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn centers_alpha_crop_on_gray_and_preserves_opaque_inputs() {
        let mut img = RgbaImage::new(40, 30);
        assert!(composite(&img).is_err());
        for x in 1..18 {
            img.put_pixel(x, 19, Rgba([255, 0, 0, 255]));
        }
        let out = composite(&img).unwrap();
        assert_eq!(out.dimensions(), (20, 20));
        assert_eq!(out[(1, 9)], Rgb([255, 0, 0]));
        assert_eq!(out[(1, 10)], Rgb([127; 3]));
        let opaque = RgbaImage::from_pixel(30, 40, Rgba([2, 4, 6, 255]));
        assert_eq!(composite(&opaque).unwrap().dimensions(), (30, 40));
    }
}
