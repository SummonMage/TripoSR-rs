//! Native, single-image inference for the released stabilityai/TripoSR weights.
mod encoder;
mod field;
mod input;

pub use field::{RADIUS, Sample, Scene};

use anyhow::{Context, Result, bail};
use candle_core::DType;
use candle_nn::VarBuilder;
use std::path::Path;

fn load_weights(weights: &Path) -> Result<VarBuilder<'static>> {
    let device = mage_inference::candle09::device()?;
    let ckpt = weights.join("model.ckpt");
    let safe = weights.join("model.safetensors");
    if ckpt.is_file() {
        VarBuilder::from_pth(&ckpt, DType::F32, &device)
            .with_context(|| format!("opening {}", ckpt.display()))
    } else if safe.is_file() {
        VarBuilder::from_buffered_safetensors(std::fs::read(&safe)?, DType::F32, &device)
            .with_context(|| format!("opening {}", safe.display()))
    } else {
        bail!(
            "expected model.ckpt or model.safetensors in {}",
            weights.display()
        )
    }
}

/// Produce a queryable radiance field. Only the planes and MLP survive inference.
pub fn reconstruct(weights: &Path, image: &Path) -> Result<Scene> {
    reconstruct_with_q4(weights, image, false)
}

/// Optionally run DINO and triplane projections with packed Q4_K weights.
/// The checkpoint, biases, attention, normalization and decoder remain F32.
pub fn reconstruct_with_q4(weights: &Path, image: &Path, q4: bool) -> Result<Scene> {
    let vb = load_weights(weights)?;
    let pixels = input::prepare(image)?.to_device(vb.device())?;
    let context = encoder::dino(vb.pp("image_tokenizer.model"), &pixels, q4)
        .context("DINO ViT-B/16 image encoder")?;
    let planes = encoder::triplanes(vb.clone(), &context, q4).context("triplane transformer")?;
    Scene::load(vb.pp("decoder.layers"), planes)
}
