use anyhow::{Result, ensure};
use candle_core::{Module, Tensor};
use candle_nn::{VarBuilder, ops::silu};
use mage_inference::candle09::{Linear, dense, device};

pub const RADIUS: f32 = 0.87;

/// Decoded scene planes and the trained radiance-field head.
pub struct Scene {
    planes: Vec<f32>,
    layers: Vec<Linear>,
}

/// One activated sample in model coordinates.
pub struct Sample {
    pub density: f32,
    pub color: [f32; 3],
}

impl Scene {
    pub(crate) fn load(vb: VarBuilder, planes: Tensor) -> Result<Self> {
        let mut layers = Vec::new();
        for i in 0..10 {
            let input = if i == 0 { 120 } else { 64 };
            let output = if i == 9 { 4 } else { 64 };
            layers.push(dense(input, output, vb.pp(2 * i))?);
        }
        Ok(Self { layers, planes: planes.flatten_all()?.to_vec1()? })
    }

    /// Bilinear XY/XZ/YZ features followed by the checkpoint's SiLU MLP.
    pub fn query(&self, points: &[[f32; 3]]) -> Result<Vec<Sample>> {
        let mut out = Vec::with_capacity(points.len());
        for batch in points.chunks(32768) {
            let mut features = vec![0.; batch.len() * 120];
            for (&[x, y, z], dest) in batch.iter().zip(features.as_chunks_mut::<120>().0) {
                for (i, [u, v]) in [[x, y], [x, z], [y, z]].into_iter().enumerate() {
                    let start = i * 64 * 64 * 40;
                    sample_plane(&self.planes[start..], u, v, &mut dest[i*40..(i+1)*40]);
                }
            }
            let mut x = Tensor::from_vec(features, (batch.len(), 120), &device()?)?;
            for (i, layer) in self.layers.iter().enumerate() {
                x = layer.forward(&x)?;
                if i + 1 != self.layers.len() {
                    x = silu(&x)?;
                }
            }
            for row in x.flatten_all()?.to_vec1::<f32>()?.as_chunks::<4>().0 {
                let density = (row[0] - 1.).exp();
                ensure!(row.iter().all(|v| v.is_finite()) && density.is_finite(), "non-finite scene sample");
                out.push(Sample {
                    density,
                    color: std::array::from_fn(|i| 1. / (1. + (-row[i+1]).exp())),
                });
            }
        }
        Ok(out)
    }
}

// PyTorch grid_sample: align_corners=false, padding_mode=zeros.
fn sample_plane(plane: &[f32], u: f32, v: f32, out: &mut [f32]) {
    let to_pixel = |x| (x / RADIUS + 1.) * 32. - 0.5;
    let (x, y): (f32, f32) = (to_pixel(u), to_pixel(v));
    if !(-1.0..64.).contains(&x) || !(-1.0..64.).contains(&y) {
        return;
    }
    let (left, top) = (x.floor() as i32, y.floor() as i32);
    let (dx, dy) = (x - left as f32, y - top as f32);
    for (i, wx) in [(left, 1. - dx), (left + 1, dx)] {
        for (j, wy) in [(top, 1. - dy), (top + 1, dy)] {
            if (0..64).contains(&i) && (0..64).contains(&j) {
                let start = (j * 64 + i) as usize * 40;
                for (d, p) in out.iter_mut().zip(&plane[start..start + 40]) {
                    *d += wx * wy * p;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn samples_half_pixels_and_zero_padding() {
        let mut plane = vec![1.; 64*64*40];
        plane[(31*64+31)*40] = 5.;
        for (u, v, value) in [(0., 0., 2.), (-RADIUS, RADIUS, 0.25), (2., 0., 0.)] {
            let mut channels = [0.; 40];
            sample_plane(&plane, u, v, &mut channels);
            assert_eq!(channels[0], value);
        }
    }
}
