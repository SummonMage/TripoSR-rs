mod bake;
mod export;
mod mesh;

use anyhow::{Result, ensure};
use bake::Textured;
use clap::Parser;
use mesh::{Mesh, extension};
use std::path::PathBuf;

#[derive(Parser)]
#[command(version, about)]
struct Args {
    /// Directory containing stabilityai/TripoSR model.ckpt or model.safetensors
    #[arg(long)]
    weights: PathBuf,
    /// PNG with foreground alpha, or an already framed RGB PNG/JPEG
    #[arg(long)]
    image: PathBuf,
    /// Textured .obj (plus .mtl/.png) or self-contained .glb
    #[arg(long)]
    output: PathBuf,
    /// Re-bake a static aligned OBJ/GLB in model coordinates instead of extracting geometry
    #[arg(long)]
    mesh: Option<PathBuf>,
    /// Samples per axis for marching cubes
    #[arg(long, default_value_t = 128)]
    resolution: usize,
    /// Isosurface density
    #[arg(long, default_value_t = 25.)]
    threshold: f32,
    /// Width and height of the RGB texture in pixels
    #[arg(long, default_value_t = 1024)]
    texture_size: u32,
    /// Run DINO and triplane projections in Q4_K (also ARCANA_TRIPOSR_Q4=1; default F32)
    #[arg(long)]
    q4: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    ensure!((16..=512).contains(&args.resolution), "--resolution must be 16..512");
    ensure!((64..=4096).contains(&args.texture_size), "--texture-size must be 64..4096");
    ensure!(args.threshold > 0. && args.threshold.is_finite(), "invalid --threshold");
    ensure!(matches!(extension(&args.output).as_str(), "glb" | "obj"), "expected .glb or .obj output");
    if extension(&args.output) == "obj" {
        let png = args.output.with_extension("png");
        ensure!(png.canonicalize().ok().is_none_or(|p| Some(p) != args.image.canonicalize().ok()), "texture would overwrite the input image");
    }
    let input = args.mesh.as_deref().map(Mesh::read).transpose()?;
    eprintln!("Encoding image and predicting triplanes");
    let q4 = args.q4 || std::env::var("ARCANA_TRIPOSR_Q4").as_deref() == Ok("1");
    let scene = triposr::reconstruct_with_q4(&args.weights, &args.image, q4)?;
    let mesh = if let Some(input) = input {
        input
    } else {
        eprintln!("Extracting {}³ density grid", args.resolution);
        Mesh::extract(&scene, args.resolution, args.threshold)?
    };
    eprintln!("Baking {} triangles at {}²", mesh.indices.len()/3, args.texture_size);
    Textured::bake(&mesh, args.texture_size, &scene)?.save(&args.output)?;
    eprintln!("Wrote {}", args.output.display());
    Ok(())
}
