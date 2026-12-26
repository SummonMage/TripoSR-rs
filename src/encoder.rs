use candle_core::quantized::{GgmlDType, QMatMul, QTensor};
use candle_core::{Module, Result, Tensor};
use candle_nn::{Linear, VarBuilder, group_norm, layer_norm, linear, linear_b, ops::softmax_last_dim};

#[derive(Default)]
struct Projections {
    q4: bool,
    layers: usize,
    weights: usize,
    bytes: usize,
}

impl Projections {
    // Stream one projection at a time. Force the packed kernel rather than
    // letting Candle's dequantization environment switches select dense GEMM.
    fn apply(&mut self, x: &Tensor, layer: Linear) -> Result<Tensor> {
        if !self.q4 {
            return layer.forward(x);
        }
        let w = QTensor::quantize(&layer.weight().contiguous()?, GgmlDType::Q4K)?;
        let op = QMatMul::QTensor(w.into());
        let bias = layer.bias().cloned();
        drop(layer);
        let y = op.forward(&x.contiguous()?)?;
        if let QMatMul::QTensor(w) = &op {
            self.layers += 1;
            self.weights += w.shape().elem_count();
            self.bytes += w.storage_size_in_bytes();
        }
        match bias {
            Some(b) => y.broadcast_add(&b),
            None => Ok(y),
        }
    }

    fn report(&self, name: &str) {
        if self.q4 {
            eprintln!("{name}: Q4_K QMatMul: {} projections, {} weights, {} packed bytes",
                self.layers, self.weights, self.bytes);
        }
    }
}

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

pub(crate) fn dino(vb: VarBuilder, pixels: &Tensor, q4: bool) -> Result<Tensor> {
    let mut p = Projections { q4, ..Default::default() };
    let emb = vb.pp("embeddings");
    let proj = emb.pp("patch_embeddings.projection");
    // 16x16 convolution with stride 16 has no overlapping patches.
    let patches = pixels.reshape((3, 32, 16, 32, 16))?
        .permute((1, 3, 0, 2, 4))?.contiguous()?.reshape((1024, 768))?;
    let weight = proj.get((768, 3, 16, 16), "weight")?.reshape((768, 768))?;
    let patches = p.apply(&patches, Linear::new(weight, Some(proj.get(768, "bias")?)))?;
    let cls = emb.get((1, 1, 768), "cls_token")?.squeeze(0)?;
    let pos = positions(emb.get((1, 197, 768), "position_embeddings")?.squeeze(0)?)?;
    let mut x = (Tensor::cat(&[cls, patches], 0)? + pos)?;
    for i in 0..12 {
        let block = vb.pp("encoder.layer").pp(i);
        let y = layer_norm(768, 1e-12, block.pp("layernorm_before"))?.forward(&x)?;
        let mut project = |name: &str| {
            p.apply(&y, linear(768, 768, block.pp("attention.attention").pp(name))?)
        };
        let a = attention(&project("query")?, &project("key")?, &project("value")?)?;
        x = (x + p.apply(&a, linear(768, 768, block.pp("attention.output.dense"))?)?)?;
        let y = layer_norm(768, 1e-12, block.pp("layernorm_after"))?.forward(&x)?;
        let y = p.apply(&y, linear(768, 3072, block.pp("intermediate.dense"))?)?.gelu_erf()?;
        x = (x + p.apply(&y, linear(3072, 768, block.pp("output.dense"))?)?)?;
    }
    p.report("DINO");
    layer_norm(768, 1e-12, vb.pp("layernorm"))?.forward(&x)
}

fn attend(p: &mut Projections, vb: VarBuilder, x: &Tensor, context: &Tensor) -> Result<Tensor> {
    let mut project = |name: &str, z: &Tensor| {
        p.apply(z, linear_b(z.dim(1)?, 1024, false, vb.pp(name))?)
    };
    let a = attention(&project("to_q", x)?, &project("to_k", context)?, &project("to_v", context)?)?;
    p.apply(&a, linear(1024, 1024, vb.pp("to_out.0"))?)
}

pub(crate) fn triplanes(root: VarBuilder, context: &Tensor, q4: bool) -> Result<Tensor> {
    let mut p = Projections { q4, ..Default::default() };
    let vb = root.pp("backbone");
    let residual = root.get((3, 1024, 32, 32), "tokenizer.embeddings")?
        .transpose(0, 1)?.contiguous()?.reshape((1, 1024, 3072))?;
    let norm = group_norm(32, 1024, 1e-6, vb.pp("norm"))?.forward(&residual)?;
    let tokens = |t: Tensor| t.squeeze(0)?.t()?.contiguous();
    let mut x = p.apply(&tokens(norm)?, linear(1024, 1024, vb.pp("proj_in"))?)?;
    for i in 0..16 {
        let block = vb.pp("transformer_blocks").pp(i);
        let norm = |name: &str, z: &Tensor| layer_norm(1024, 1e-5, block.pp(name))?.forward(z);
        let y = norm("norm1", &x)?;
        x = (x + attend(&mut p, block.pp("attn1"), &y, &y)?)?;
        let y = norm("norm2", &x)?;
        x = (x + attend(&mut p, block.pp("attn2"), &y, context)?)?;
        let y = norm("norm3", &x)?;
        let gates = p.apply(&y, linear(1024, 8192, block.pp("ff.net.0.proj"))?)?.chunk(2, 1)?;
        let gated = (&gates[0] * gates[1].gelu_erf()?)?;
        x = (x + p.apply(&gated, linear(4096, 1024, block.pp("ff.net.2"))?)?)?;
    }
    let x = (p.apply(&x, linear(1024, 1024, vb.pp("proj_out"))?)? + tokens(residual)?)?;
    // A 2x2 stride-2 transposed convolution is a linear projection followed
    // by spatial interleaving. Keep channels last for grid sampling.
    let up = root.pp("post_processor.upsample");
    let w = up.get((1024, 40, 2, 2), "weight")?.reshape((1024, 160))?;
    let features = p.apply(&x, Linear::new(w.t()?, None))?;
    p.report("Triplane");
    features.reshape((3, 32, 32, 40, 2, 2))?
        .permute((0, 1, 4, 2, 5, 3))?.contiguous()?
        .reshape((3, 64, 64, 40))?.broadcast_add(&up.get(40, "bias")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device};

    #[test]
    fn packed_projection_handles_strides_and_bias() -> Result<()> {
        let dev = &Device::Cpu;
        let cols = Tensor::arange(0f32, 512., dev)?.reshape((256, 2))?;
        let x = (&cols.t()? / 512.)?;
        let w = (&x / 256.)?;
        let b = Tensor::new(&[1f32, -1.], dev)?;
        let layer = Linear::new(w, Some(b));
        let mut dense = Projections::default();
        let mut packed = Projections { q4: true, ..Default::default() };
        let expected = dense.apply(&x, layer.clone())?;
        let actual = packed.apply(&x, layer)?;
        let error = (actual - expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(error > 0. && error < 0.01, "max error: {error}");
        assert_eq!(dense.layers, 0);
        assert_eq!((packed.layers, packed.weights, packed.bytes), (1, 512, 288));
        Ok(())
    }

    #[test]
    fn packed_projection_never_silently_falls_back_to_f32() -> Result<()> {
        let x = Tensor::ones((1, 32), DType::F32, &Device::Cpu)?;
        let mut p = Projections { q4: true, ..Default::default() };
        assert!(p.apply(&x, Linear::new(x.clone(), None)).is_err());
        assert_eq!(p.layers, 0);
        Ok(())
    }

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
