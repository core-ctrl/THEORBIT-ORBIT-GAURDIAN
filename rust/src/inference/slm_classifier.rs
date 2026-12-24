use half::{bf16, f16};
use ndarray::{Array1, Array2, Axis};
use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const VULN_CATEGORIES: [&str; 5] = [
    "SQL_INJECTION",
    "XSS",
    "SECRET_LEAK",
    "COMMAND_INJECTION",
    "CLEAN",
];

#[derive(Debug, Clone)]
pub struct SlmConfig {
    pub vocab_size: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_layer: usize,
    pub block_size: usize,
}

impl Default for SlmConfig {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            n_embd: 256,
            n_head: 8,
            n_layer: 6,
            block_size: 512,
        }
    }
}

struct AttentionWeights {
    w_q: Array2<f32>,
    w_k: Array2<f32>,
    w_v: Array2<f32>,
    w_out: Array2<f32>,
}

struct FfnWeights {
    w_in: Array2<f32>,
    w_out: Array2<f32>,
}

struct TransformerBlock {
    attn: AttentionWeights,
    ffn: FfnWeights,
}

pub struct OrbitGuardianNeuralSlm {
    pub config: SlmConfig,
    token_embeddings: Array2<f32>,
    position_embeddings: Array2<f32>,
    blocks: Vec<TransformerBlock>,
    head_vuln: Array2<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SlmPrediction {
    pub predicted_category: String,
    pub confidence: f64,
    pub probabilities: HashMap<String, f64>,
}

pub(crate) fn tensor_to_f32_2d(
    tensors: &SafeTensors<'_>,
    name: &str,
) -> Result<Array2<f32>, String> {
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("Missing tensor '{name}': {e}"))?;
    let shape = view.shape();
    if shape.len() != 2 {
        return Err(format!(
            "Expected 2D tensor for '{name}', got shape {:?}",
            shape
        ));
    }
    let data = decode_tensor_f32(view.dtype(), view.data())?;
    Array2::from_shape_vec((shape[0], shape[1]), data)
        .map_err(|e| format!("Shape error for '{name}': {e}"))
}

pub(crate) fn tensor_to_f32_1d(
    tensors: &SafeTensors<'_>,
    name: &str,
) -> Result<Array1<f32>, String> {
    let view = tensors
        .tensor(name)
        .map_err(|e| format!("Missing tensor '{name}': {e}"))?;
    let shape = view.shape();
    if shape.len() != 1 {
        return Err(format!(
            "Expected 1D tensor for '{name}', got shape {:?}",
            shape
        ));
    }
    let data = decode_tensor_f32(view.dtype(), view.data())?;
    Array1::from_shape_vec(shape[0], data).map_err(|e| format!("Shape error for '{name}': {e}"))
}

fn decode_tensor_f32(dtype: Dtype, bytes: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        Dtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        Dtype::F64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c) as f32)
            .collect()),
        Dtype::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16::from_le_bytes(*c).to_f32())
            .collect()),
        Dtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(format!("Unsupported tensor dtype: {other:?}")),
    }
}

fn layer_norm_rows(x: &Array2<f32>) -> Array2<f32> {
    let mut out = x.clone();
    for mut row in out.rows_mut() {
        let mean = row.mean().unwrap_or(0.0);
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (row.len() as f32);
        let denom = var.sqrt() + 1e-5;
        for v in row.iter_mut() {
            *v = (*v - mean) / denom;
        }
    }
    out
}

fn causal_mha(x: &Array2<f32>, w: &AttentionWeights, n_head: usize) -> Array2<f32> {
    let seq_len = x.nrows();
    let d_model = x.ncols();
    let head_dim = d_model / n_head;
    let scale = 1.0 / (head_dim as f32).sqrt();

    let q_all = x.dot(&w.w_q);
    let k_all = x.dot(&w.w_k);
    let v_all = x.dot(&w.w_v);

    let mut concat = Array2::<f32>::zeros((seq_len, d_model));
    for h in 0..n_head {
        let c0 = h * head_dim;
        let c1 = c0 + head_dim;
        let q = q_all.slice(ndarray::s![.., c0..c1]);
        let k = k_all.slice(ndarray::s![.., c0..c1]);
        let v = v_all.slice(ndarray::s![.., c0..c1]);

        let mut scores = q.dot(&k.t()) * scale;
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                scores[(i, j)] = -1e9;
            }
            let max_v = scores
                .row(i)
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..seq_len {
                let e = (scores[(i, j)] - max_v).exp();
                scores[(i, j)] = e;
                sum += e;
            }
            if sum > 0.0 {
                for j in 0..seq_len {
                    scores[(i, j)] /= sum;
                }
            }
        }
        let head_out = scores.dot(&v);
        concat.slice_mut(ndarray::s![.., c0..c1]).assign(&head_out);
    }

    concat.dot(&w.w_out)
}

fn ffn_forward(x: &Array2<f32>, ffn: &FfnWeights) -> Array2<f32> {
    let mut h = x.dot(&ffn.w_in);
    let sqrt_2_pi = (2.0f32 / std::f32::consts::PI).sqrt();
    for v in h.iter_mut() {
        let val = *v;
        *v = 0.5 * val * (1.0 + (sqrt_2_pi * (val + 0.044715 * val * val * val)).tanh());
    }
    h.dot(&ffn.w_out)
}

impl OrbitGuardianNeuralSlm {
    pub fn load_safetensors(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read SLM weights {}: {e}", path.display()))?;
        let tensors = SafeTensors::deserialize(&bytes)
            .map_err(|e| format!("Failed to parse SLM safetensors: {e}"))?;

        let token_embeddings = tensor_to_f32_2d(&tensors, "token_embeddings")?;
        let position_embeddings = tensor_to_f32_2d(&tensors, "position_embeddings")?;
        let head_vuln = tensor_to_f32_2d(&tensors, "head_vuln")?;

        let cfg = SlmConfig {
            vocab_size: token_embeddings.nrows(),
            n_embd: token_embeddings.ncols(),
            n_head: 8,
            n_layer: 6,
            block_size: position_embeddings.nrows(),
        };

        let mut blocks = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let attn = AttentionWeights {
                w_q: tensor_to_f32_2d(&tensors, &format!("block_{i}_wq"))?,
                w_k: tensor_to_f32_2d(&tensors, &format!("block_{i}_wk"))?,
                w_v: tensor_to_f32_2d(&tensors, &format!("block_{i}_wv"))?,
                w_out: tensor_to_f32_2d(&tensors, &format!("block_{i}_wout"))?,
            };
            let ffn = FfnWeights {
                w_in: tensor_to_f32_2d(&tensors, &format!("block_{i}_ffn_in"))?,
                w_out: tensor_to_f32_2d(&tensors, &format!("block_{i}_ffn_out"))?,
            };
            blocks.push(TransformerBlock { attn, ffn });
        }

        Ok(Self {
            config: cfg,
            token_embeddings,
            position_embeddings,
            blocks,
            head_vuln,
        })
    }

    pub fn predict_vulnerability(&self, token_ids: &[usize]) -> SlmPrediction {
        if token_ids.is_empty() {
            let mut probs = HashMap::new();
            probs.insert("CLEAN".to_string(), 1.0);
            return SlmPrediction {
                predicted_category: "CLEAN".to_string(),
                confidence: 1.0,
                probabilities: probs,
            };
        }

        let seq_len = token_ids.len().min(self.config.block_size);
        let mut h = Array2::<f32>::zeros((seq_len, self.config.n_embd));
        for (pos, &id) in token_ids.iter().take(seq_len).enumerate() {
            let clamped = id % self.config.vocab_size;
            let tok_row = self.token_embeddings.row(clamped);
            let pos_row = self.position_embeddings.row(pos);
            let mut dst = h.row_mut(pos);
            for j in 0..self.config.n_embd {
                dst[j] = tok_row[j] + pos_row[j];
            }
        }

        for block in &self.blocks {
            let nx = layer_norm_rows(&h);
            h = &h + &causal_mha(&nx, &block.attn, self.config.n_head);
            let nx2 = layer_norm_rows(&h);
            h = &h + &ffn_forward(&nx2, &block.ffn);
        }

        let pooled = h
            .mean_axis(Axis(0))
            .unwrap_or_else(|| Array1::zeros(self.config.n_embd));
        let logits = pooled.dot(&self.head_vuln);
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - max_l).exp()).collect();
        let sum: f32 = exps.iter().sum();

        let mut best_idx = 0usize;
        let mut best_p = -1.0f32;
        let mut prob_map = HashMap::new();
        for (i, &cat) in VULN_CATEGORIES.iter().enumerate() {
            let p = if sum > 0.0 { exps[i] / sum } else { 0.0 };
            if p > best_p {
                best_p = p;
                best_idx = i;
            }
            prob_map.insert(cat.to_string(), ((p as f64) * 10_000.0).round() / 10_000.0);
        }

        SlmPrediction {
            predicted_category: VULN_CATEGORIES[best_idx].to_string(),
            confidence: ((best_p as f64) * 10_000.0).round() / 10_000.0,
            probabilities: prob_map,
        }
    }
}
