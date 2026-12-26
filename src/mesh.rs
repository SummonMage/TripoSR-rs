use anyhow::{Context, Result, bail, ensure};
use glam::{Mat4, Vec3};
use mcubes::{MarchingCubes, MeshSide};
use std::{collections::HashMap, path::Path};
use triposr::{RADIUS, Scene};

#[derive(Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

impl Mesh {
    pub fn extract(scene: &Scene, resolution: usize, threshold: f32) -> Result<Self> {
        let mut densities = Vec::with_capacity(resolution.pow(3));
        let step = 2. * RADIUS / (resolution - 1) as f32;
        // mcubes stores x fastest. Sample one slab at a time rather than
        // materializing a full grid of positions or 120-channel features.
        let coordinate = |i: usize| i as f32 * step - RADIUS;
        for z in 0..resolution {
            let points: Vec<_> = (0..resolution * resolution)
                .map(|i| [coordinate(i % resolution), coordinate(i / resolution), coordinate(z)])
                .collect();
            densities.extend(scene.query(&points)?.into_iter().map(|s| s.density));
        }
        Self::surface(resolution, densities, threshold)
    }

    fn surface(n: usize, values: Vec<f32>, iso: f32) -> Result<Self> {
        let side = (n - 1) as f32;
        let r = 2. * RADIUS;
        let grid = MarchingCubes::new(
            (n, n, n), (r, r, r), (side, side, side), Default::default(), values, iso,
        )?;
        // The high-density side is solid (opposite mcubes' default winding).
        let raw = grid.generate(MeshSide::InsideOnly);
        // mcubes emits a triangle soup. Merge shared grid edges to allow UV
        // chart construction. Quantize well below one grid cell.
        let mut mesh = Mesh::default();
        let mut vertices = HashMap::new();
        for tri in raw.indices.as_chunks::<3>().0 {
            let ids = [tri[0], tri[1], tri[2]].map(|i| {
                let p = raw.vertices[i].posit;
                let xyz = [p.x - RADIUS, p.y - RADIUS, p.z - RADIUS];
                *vertices.entry(xyz.map(|v| (v * 1e6).round() as i32)).or_insert_with(|| {
                    mesh.positions.push(xyz);
                    (mesh.positions.len() - 1) as u32
                })
            });
            if ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[0] {
                mesh.indices.extend(ids);
            }
        }
        ensure!(!mesh.indices.is_empty(), "density field has no surface at threshold {iso}");
        Ok(mesh)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let mut mesh = Self::default();
        match extension(path).as_str() {
            "obj" => {
                let opts = tobj::LoadOptions {
                    triangulate: true, ignore_lines: true, ignore_points: true,
                    ..Default::default()
                };
                let mut input = std::io::BufReader::new(std::fs::File::open(path)?);
                // Ignore input materials; geometry is re-charted and re-baked.
                let (models, _) = tobj::load_obj_buf(&mut input, &opts, |_| Ok(Default::default()))?;
                for model in models {
                    let m = model.mesh;
                    let base = mesh.positions.len() as u32;
                    mesh.positions.extend_from_slice(m.positions.as_chunks::<3>().0);
                    mesh.indices.extend(m.indices.into_iter().map(|i| base + i));
                }
            }
            "glb" => {
                let glb = gltf::Gltf::open(path)?;
                let bin = glb.blob.as_deref().context("missing GLB binary buffer")?;
                let scene = glb.default_scene().or_else(|| glb.scenes().next()).context("missing GLB scene")?;
                for node in scene.nodes() {
                    mesh.append_node(node, Mat4::IDENTITY, bin, 0)?;
                }
            }
            _ => bail!("--mesh must be OBJ or uncompressed GLB"),
        }
        ensure!(!mesh.indices.is_empty() && mesh.indices.len().is_multiple_of(3), "mesh has no valid triangles");
        ensure!(mesh.positions.iter().flatten().all(|x| x.is_finite()), "invalid mesh coordinates");
        ensure!(mesh.indices.iter().all(|i| (*i as usize) < mesh.positions.len()), "mesh index out of bounds");
        Ok(mesh)
    }

    fn append_node(&mut self, node: gltf::Node, parent: Mat4, bin: &[u8], depth: usize) -> Result<()> {
        ensure!(depth < 128, "GLB hierarchy too deep");
        let transform = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        if let Some(m) = node.mesh() {
            ensure!(node.skin().is_none(), "only static GLB meshes are supported");
            for p in m.primitives() {
                ensure!(p.mode() == gltf::mesh::Mode::Triangles, "expected GLB triangles");
                let reader = p.reader(|b| match b.source() {
                    gltf::buffer::Source::Bin => Some(bin),
                    _ => None,
                });
                let base = self.positions.len() as u32;
                let vertices = reader.read_positions().context("missing GLB positions")?;
                let count = vertices.len() as u32;
                self.positions.extend(vertices.map(|v| transform.transform_point3(Vec3::from(v)).to_array()));
                let start = self.indices.len();
                if p.indices().is_some() {
                    for i in reader.read_indices().context("invalid GLB indices")?.into_u32() {
                        ensure!(i < count, "invalid GLB vertex index");
                        self.indices.push(base + i);
                    }
                } else {
                    self.indices.extend(base..base + count);
                }
                ensure!((self.indices.len() - start).is_multiple_of(3), "incomplete GLB triangle");
                if transform.determinant() < 0. {
                    for face in self.indices[start..].as_chunks_mut::<3>().0 {
                        face.swap(1, 2);
                    }
                }
            }
        }
        for child in node.children() {
            self.append_node(child, transform, bin, depth + 1)?;
        }
        Ok(())
    }
}

pub fn extension(path: &Path) -> String {
    path.extension().and_then(|s| s.to_str()).unwrap_or_default().to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn surface_is_welded_and_outward_facing() -> Result<()> {
        let mut v = vec![0.; 27];
        v[13] = 2.;
        let mesh = Mesh::surface(3, v, 1.)?;
        assert_eq!(mesh.positions.len(), 6);
        assert_eq!(mesh.indices.len(), 24);
        for t in mesh.indices.as_chunks::<3>().0 {
            let [a, b, c] = [t[0], t[1], t[2]].map(|i| Vec3::from(mesh.positions[i as usize]));
            assert!((a.length() - RADIUS / 2.).abs() < 1e-6);
            assert!((b - a).cross(c - a).dot(a) > 0.);
        }
        Ok(())
    }
}
