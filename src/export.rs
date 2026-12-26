use crate::{bake::Textured, mesh::extension};
use anyhow::{Context, Result, ensure};
use gltf::binary::{Glb, Header};
use image::ImageFormat;
use serde_json::json;
use std::{fs::File, io::{BufWriter, Cursor, Write}, path::Path};

impl Textured {
    pub fn save(&self, path: &Path) -> Result<()> {
        if extension(path) == "glb" {
            self.glb(path)
        } else {
            self.obj(path)
        }
    }

    fn obj(&self, path: &Path) -> Result<()> {
        let stem = path.file_stem().and_then(|n| n.to_str()).context("invalid output filename")?;
        ensure!(!stem.contains(['\r','\n']), "invalid OBJ filename");
        self.image.save(path.with_extension("png"))?;
        std::fs::write(path.with_extension("mtl"), format!("newmtl surface\nKd 1 1 1\nmap_Kd {stem}.png\n"))?;
        let mut file = BufWriter::new(File::create(path)?);
        writeln!(file, "mtllib {stem}.mtl")?;
        for [x, y, z] in &self.mesh.positions {
            writeln!(file, "v {x} {y} {z}")?;
        }
        for [u, v] in &self.uv {
            writeln!(file, "vt {u} {}", 1. - v)?;
        }
        writeln!(file, "usemtl surface")?;
        for face in self.mesh.indices.as_chunks::<3>().0 {
            let (a,b,c) = (face[0]+1,face[1]+1,face[2]+1);
            writeln!(file, "f {a}/{a} {b}/{b} {c}/{c}")?;
        }
        file.flush()?;
        Ok(())
    }

    fn glb(&self, path: &Path) -> Result<()> {
        let mut bin = Vec::new();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for position in &self.mesh.positions {
            for (i, x) in position.iter().enumerate() {
                bin.extend(x.to_le_bytes());
                min[i] = min[i].min(*x);
                max[i] = max[i].max(*x);
            }
        }
        let uv_start = bin.len();
        for v in self.uv.iter().flatten() {
            bin.extend(v.to_le_bytes());
        }
        let index_start = bin.len();
        for i in &self.mesh.indices {
            bin.extend(i.to_le_bytes());
        }
        let png_start = bin.len();
        let mut cursor = Cursor::new(&mut bin);
        cursor.set_position(png_start as u64);
        self.image.write_to(&mut cursor, ImageFormat::Png)?;
        let count = self.mesh.positions.len();
        let doc = json!({
            "asset": {"version":"2.0","generator":"triposr"},
            "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicFactor":0.0,"roughnessFactor":1.0}}],
            "textures":[{"source":0}],
            "images":[{"bufferView":3,"mimeType":"image/png"}],
            "buffers":[{"byteLength":bin.len()}],
            "bufferViews":[
                {"buffer":0,"byteLength":uv_start,"target":34962},
                {"buffer":0,"byteOffset":uv_start,"byteLength":index_start-uv_start,"target":34962},
                {"buffer":0,"byteOffset":index_start,"byteLength":png_start-index_start,"target":34963},
                {"buffer":0,"byteOffset":png_start,"byteLength":bin.len()-png_start}
            ],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":count,"type":"VEC3","min":min,"max":max},
                {"bufferView":1,"componentType":5126,"count":count,"type":"VEC2"},
                {"bufferView":2,"componentType":5125,"count":self.mesh.indices.len(),"type":"SCALAR"}
            ]
        });
        let glb = Glb {
            header: Header { magic: *b"glTF", version: 2, length: 0 },
            json: serde_json::to_vec(&doc)?.into(),
            bin: Some(bin.into()),
        };
        glb.to_writer(File::create(path)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh;
    use image::{Rgb, RgbImage};

    #[test]
    fn textured_formats_round_trip() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let object = Textured {
            mesh: Mesh {
                positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
                indices: vec![0, 1, 2],
            },
            uv: vec![[0., 0.], [1., 0.], [0., 1.]],
            image: RgbImage::from_pixel(4, 4, Rgb([20, 30, 40])),
        };
        for name in ["out.obj", "out.glb"] {
            let path = temp.path().join(name);
            object.save(&path)?;
            let result = Mesh::read(&path)?;
            assert_eq!(result.positions, object.mesh.positions);
            assert_eq!(result.indices, object.mesh.indices);
            if name.ends_with("glb") {
                let glb = gltf::Gltf::open(path)?;
                let view = glb.views().nth(3).unwrap();
                let blob = glb.blob.as_ref().unwrap();
                let decoded = image::load_from_memory(&blob[view.offset()..view.offset()+view.length()])?;
                assert_eq!(decoded.to_rgb8(), object.image);
            } else {
                assert_eq!(image::open(path.with_extension("png"))?.to_rgb8(), object.image);
                assert!(std::fs::read_to_string(path.with_extension("mtl"))?.contains("map_Kd out.png"));
            }
        }
        Ok(())
    }
}
