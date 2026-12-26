use candle_core::{Module, Result, Tensor};
use candle_nn::{VarBuilder, group_norm, layer_norm, linear, linear_b, ops::softmax_last_dim};

// Both transformers use 64 channels/head, but only DINO has Q/K/V biases.
// Split queries, not keys: every softmax still covers the entire sequence.
fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    let (tokens, width) = q.dims2()?;
    let heads = width / 64;
    let split = |x: &Tensor| x.reshape(((), heads, 64))?.transpose(0, 1)?.contiguous();
    let (q, kt, v) = (split(q)?, split(k)?.t()?, split(v)?);
    let mut chunks = Vec::new();
    for offset in (0..tokens).step_by(256) {
        let queries = q.narrow(1, offset, (tokens - offset).min(256))?.contiguous()?;
        let scores = (queries.matmul(&kt)? * 0.125)?;
        let output = softmax_last_dim(&scores)?.matmul(&v)?;
        chunks.push(output.transpose(0, 1)?.contiguous()?.reshape(((), width))?);
    }
    Tensor::cat(&chunks, 0)
}

// PyTorch bicubic interpolation, align_corners=false, a=-0.75. The original
// ViT interpolates with scale_factor=(target_grid + 0.1) / pretrained_grid.
fn position_weights() -> Vec<f32> {
    let mut weights = vec![0.; 32 * 14];
    for i in 0..32 {
        let x = (i as f32 + 0.5) * (14.0 / 32.1) - 0.5;
        let start = x.floor() as i32 - 1;
        for j in start..start + 4 {
            let t = (x - j as f32).abs();
            let weight = if t <= 1. {
                (1.25 * t - 2.25) * t * t + 1.
            } else {
                ((-0.75 * t + 3.75) * t - 6.) * t + 3.
            };
            weights[i * 14 + j.clamp(0, 13) as usize] += weight;
        }
    }
    weights
}

fn positions(pos: Tensor) -> Result<Tensor> {
    let w = Tensor::from_vec(position_weights(), (32, 14), pos.device())?;
    let patches = pos.narrow(0, 1, 196)?.reshape((14, 14 * 768))?;
    let rows = w.matmul(&patches)?.reshape((32, 14, 768))?;
    let columns = rows.transpose(0, 1)?.contiguous()?.reshape((14, 32 * 768))?;
    let grid = w.matmul(&columns)?.reshape((32, 32, 768))?.transpose(0, 1)?;
    Tensor::cat(&[pos.narrow(0, 0, 1)?, grid.contiguous()?.reshape((1024, 768))?], 0)
}

pub(crate) fn dino(vb: VarBuilder, pixels: &Tensor) -> Result<Tensor> {
    let emb = vb.pp("embeddings");
    let proj = emb.pp("patch_embeddings.projection");
    // 16x16 convolution with stride 16 has no overlapping patches.
    let patches = pixels.reshape((3, 32, 16, 32, 16))?
        .permute((1, 3, 0, 2, 4))?.contiguous()?.reshape((1024, 768))?;
    let weight = proj.get((768, 3, 16, 16), "weight")?.reshape((768, 768))?;
    let patches = patches.matmul(&weight.t()?)?.broadcast_add(&proj.get(768, "bias")?)?;
    let cls = emb.get((1, 1, 768), "cls_token")?.squeeze(0)?;
    let pos = positions(emb.get((1, 197, 768), "position_embeddings")?.squeeze(0)?)?;
    let mut x = (Tensor::cat(&[cls, patches], 0)? + pos)?;
    for i in 0..12 {
        let block = vb.pp("encoder.layer").pp(i);
        let y = layer_norm(768, 1e-12, block.pp("layernorm_before"))?.forward(&x)?;
        let project = |name: &str| {
            linear(768, 768, block.pp("attention.attention").pp(name))?.forward(&y)
        };
        let a = attention(&project("query")?, &project("key")?, &project("value")?)?;
        x = (x + linear(768, 768, block.pp("attention.output.dense"))?.forward(&a)?)?;
        let y = layer_norm(768, 1e-12, block.pp("layernorm_after"))?.forward(&x)?;
        let y = linear(768, 3072, block.pp("intermediate.dense"))?.forward(&y)?.gelu_erf()?;
        x = (x + linear(3072, 768, block.pp("output.dense"))?.forward(&y)?)?;
    }
    layer_norm(768, 1e-12, vb.pp("layernorm"))?.forward(&x)
}

fn attend(vb: VarBuilder, x: &Tensor, context: &Tensor) -> Result<Tensor> {
    let project = |name: &str, z: &Tensor| {
        linear_b(z.dim(1)?, 1024, false, vb.pp(name))?.forward(z)
    };
    let a = attention(&project("to_q", x)?, &project("to_k", context)?, &project("to_v", context)?)?;
    linear(1024, 1024, vb.pp("to_out.0"))?.forward(&a)
}

pub(crate) fn triplanes(root: VarBuilder, context: &Tensor) -> Result<Tensor> {
    let vb = root.pp("backbone");
    let residual = root.get((3, 1024, 32, 32), "tokenizer.embeddings")?
        .transpose(0, 1)?.contiguous()?.reshape((1, 1024, 3072))?;
    let norm = group_norm(32, 1024, 1e-6, vb.pp("norm"))?.forward(&residual)?;
    let tokens = |t: Tensor| t.squeeze(0)?.t()?.contiguous();
    let mut x = linear(1024, 1024, vb.pp("proj_in"))?.forward(&tokens(norm)?)?;
    for i in 0..16 {
        let block = vb.pp("transformer_blocks").pp(i);
        let norm = |name: &str, z: &Tensor| layer_norm(1024, 1e-5, block.pp(name))?.forward(z);
        let y = norm("norm1", &x)?;
        x = (x + attend(block.pp("attn1"), &y, &y)?)?;
        let y = norm("norm2", &x)?;
        x = (x + attend(block.pp("attn2"), &y, context)?)?;
        let y = norm("norm3", &x)?;
        let gates = linear(1024, 8192, block.pp("ff.net.0.proj"))?.forward(&y)?.chunk(2, 1)?;
        let gated = (&gates[0] * gates[1].gelu_erf()?)?;
        x = (x + linear(4096, 1024, block.pp("ff.net.2"))?.forward(&gated)?)?;
    }
    let x = (linear(1024, 1024, vb.pp("proj_out"))?.forward(&x)? + tokens(residual)?)?;
    // A 2x2 stride-2 transposed convolution is a linear projection followed
    // by spatial interleaving. Keep channels last for grid sampling.
    let up = root.pp("post_processor.upsample");
    let w = up.get((1024, 40, 2, 2), "weight")?.reshape((1024, 160))?;
    x.matmul(&w)?.reshape((3, 32, 32, 40, 2, 2))?
        .permute((0, 1, 4, 2, 5, 3))?.contiguous()?
        .reshape((3, 64, 64, 40))?.broadcast_add(&up.get(40, "bias")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn interpolation_preserves_constants_and_clamps_edges() {
        let weights = position_weights();
        for row in weights.as_chunks::<14>().0 {
            assert!((row.iter().sum::<f32>() - 1.).abs() < 2e-6);
        }
        assert!(weights[0] > 1. && weights[1] < 0.);
    }

    #[test]
    fn chunked_cross_attention_separates_heads_and_keeps_tail() -> Result<()> {
        let q = Tensor::ones((257, 128), DType::F32, &Device::Cpu)?;
        let k = Tensor::zeros((2, 128), DType::F32, &Device::Cpu)?;
        let v = Tensor::arange(0f32, 256., &Device::Cpu)?.reshape((2, 128))?;
        let result = attention(&q, &k, &v)?.to_vec2::<f32>()?;
        assert_eq!(result.len(), 257);
        for row in result {
            assert_eq!(row[0], 64.);
            assert_eq!(row[127], 191.);
        }
        Ok(())
    }
}
