use crate::mesh::Mesh;
use anyhow::{Result, ensure};
use glam::{Vec2, Vec3};
use image::{Rgb, RgbImage};
use triposr::Scene;
use uvunwrap::{Density, MeshInput, Options};

pub struct Textured {
    pub mesh: Mesh,
    pub uv: Vec<[f32; 2]>,
    pub image: RgbImage,
}

impl Textured {
    pub fn bake(input: &Mesh, size: u32, scene: &Scene) -> Result<Self> {
        let (mut output, mut texels) = Self::unwrap(input, size)?;
        let mut pixels = Vec::new();
        let mut points = Vec::new();
        let mut covered = vec![false; texels.len()];
        for (index, point) in texels.drain(..).enumerate() {
            if let Some(point) = point {
                pixels.push(index);
                points.push(point);
                covered[index] = true;
            }
            if points.len() == 32768 || index + 1 == covered.len() {
                for (i, sample) in pixels.drain(..).zip(scene.query(&points)?) {
                    output.image[(i as u32 % size, i as u32 / size)] =
                        Rgb(sample.color.map(|v| (v * 255.).round() as u8));
                }
                points.clear();
            }
        }
        ensure!(covered.iter().any(|&x| x), "no covered texels; increase --texture-size");
        output.dilate(covered);
        Ok(output)
    }

    fn unwrap(input: &Mesh, size: u32) -> Result<(Self, Vec<Option<[f32; 3]>>)> {
        let options = Options {
            density: Density::Auto { page_size: size },
            ..Default::default()
        };
        let atlas = uvunwrap::generate(&[MeshInput::new(&input.positions, &input.indices)], &options)?;
        ensure!(atlas.page_count == 1, "UV atlas needs multiple pages; increase --texture-size");
        let out = &atlas.meshes[0];
        let mesh = Mesh {
            positions: out.vertices.iter().map(|v| input.positions[v.xref as usize]).collect(),
            indices: out.indices.clone(),
        };
        let uv: Vec<_> = out.vertices.iter().map(|v| v.uv).collect();
        let mut texels = vec![None; (size * size) as usize];
        for t in mesh.indices.as_chunks::<3>().0 {
            let ids = [t[0] as usize, t[1] as usize, t[2] as usize];
            let [a, b, c] = ids.map(|i| Vec2::from(uv[i]) * size as f32);
            let [p, q, r] = ids.map(|i| Vec3::from(mesh.positions[i]));
            let area = (b - a).perp_dot(c - a);
            if area.abs() < 1e-8 {
                continue;
            }
            let lo = a.min(b).min(c).floor().as_uvec2();
            let hi = a.max(b).max(c).ceil().as_uvec2();
            for y in lo.y..hi.y.min(size) {
                for x in lo.x..hi.x.min(size) {
                    let d = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
                    let u = d.perp_dot(c - a) / area;
                    let v = (b - a).perp_dot(d) / area;
                    if u >= 0. && v >= 0. && u + v <= 1. {
                        let point = p + (q - p) * u + (r - p) * v;
                        texels[(y * size + x) as usize] = Some(point.to_array());
                    }
                }
            }
        }
        Ok((Self { mesh, uv, image: RgbImage::new(size, size) }, texels))
    }

    // Fill chart gutters without treating a legitimately black texel as empty.
    fn dilate(&mut self, mut covered: Vec<bool>) {
        let n = self.image.width() as usize;
        for _ in 0..2 {
            let mut next = covered.clone();
            for i in 0..n*n {
                if covered[i] {
                    continue;
                }
                let (x, y) = (i % n, i / n);
                'neighbors: for v in y.saturating_sub(1)..=(y + 1).min(n - 1) {
                    for u in x.saturating_sub(1)..=(x + 1).min(n - 1) {
                        if covered[v * n + u] {
                            self.image[(x as u32, y as u32)] = self.image[(u as u32, v as u32)];
                            next[i] = true;
                            break 'neighbors;
                        }
                    }
                }
            }
            covered = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rasterized_coordinates_remain_in_triangle() -> Result<()> {
        let input = Mesh {
            positions: vec![[0., 0., 1.], [1., 0., 1.], [0., 1., 1.]],
            indices: vec![0, 1, 2],
        };
        let (_, coords) = Textured::unwrap(&input, 64)?;
        assert!(coords.iter().flatten().count() > 100);
        for [x, y, z] in coords.into_iter().flatten() {
            assert!((z - 1.).abs() < 1e-5 && x >= -1e-5 && y >= -1e-5 && x + y <= 1.00001);
        }
        Ok(())
    }
}
