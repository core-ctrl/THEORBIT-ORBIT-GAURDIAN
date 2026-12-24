use crate::inference::slm_classifier::{tensor_to_f32_1d, tensor_to_f32_2d};
use ndarray::{Array1, Array2};
use safetensors::SafeTensors;
use serde::Serialize;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct GuardianNativeConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl GuardianNativeConfig {
    pub fn nano() -> Self {
        Self {
            vocab_size: 16384,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            n_kv_heads: 2,
            intermediate_size: 1365,
            max_seq_len: 1024,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LayerTelemetry {
    pub layer: usize,
    pub name: String,
    pub norm: f64,
    pub mean: f64,
    pub max: f64,
    pub sparsity: f64,
    pub mlp_activity: f64,
    pub attention_energy: f64,
    pub sampled_neurons: Vec<f64>,
}

struct NativeLayerWeights {
    input_norm: Array1<f32>,
    post_attn_norm: Array1<f32>,
    q_proj_t: Array2<f32>,
    k_proj_t: Array2<f32>,
    v_proj_t: Array2<f32>,
    o_proj_t: Array2<f32>,
    gate_proj_t: Array2<f32>,
    up_proj_t: Array2<f32>,
    down_proj_t: Array2<f32>,
}

/// Pure-Rust forward pass for Orbit-Guardian-Native-30M (RoPE + RMSNorm + SwiGLU + GQA).
pub struct GuardianNativeForCausalLM {
    pub config: GuardianNativeConfig,
    embed_tokens: Array2<f32>,
    norm_weight: Array1<f32>,
    lm_head_t: Array2<f32>,
    layers: Vec<NativeLayerWeights>,
    cos_cache: Array2<f32>,
    sin_cache: Array2<f32>,
}

fn rms_norm(x: &Array2<f32>, weight: &Array1<f32>, eps: f32) -> Array2<f32> {
    let mut out = x.clone();
    for mut row in out.rows_mut() {
        let mean_sq = row.iter().map(|&v| v * v).sum::<f32>() / (row.len() as f32);
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for (j, v) in row.iter_mut().enumerate() {
            *v = *v * scale * weight[j];
        }
    }
    out
}

fn apply_rope_to_vec(v: &mut [f32], cos_row: &[f32], sin_row: &[f32]) {
    let half = v.len() / 2;
    for i in 0..half {
        let x1 = v[i];
        let x2 = v[i + half];
        v[i] = x1 * cos_row[i] - x2 * sin_row[i];
        v[i + half] = x2 * cos_row[i + half] + x1 * sin_row[i + half];
    }
}

fn build_rope_cache(max_seq_len: usize, head_dim: usize, theta: f32) -> (Array2<f32>, Array2<f32>) {
    let half = head_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32))
        .collect();
    let mut cos = Array2::<f32>::zeros((max_seq_len, head_dim));
    let mut sin = Array2::<f32>::zeros((max_seq_len, head_dim));
    for pos in 0..max_seq_len {
        for (i, &f) in inv_freq.iter().enumerate() {
            let angle = (pos as f32) * f;
            let c = angle.cos();
            let s = angle.sin();
            cos[(pos, i)] = c;
            cos[(pos, i + half)] = c;
            sin[(pos, i)] = s;
            sin[(pos, i + half)] = s;
        }
    }
    (cos, sin)
}

fn summarize_vec(layer: usize, block_last: &[f32], attn_last: &[f32]) -> LayerTelemetry {
    let n = block_last.len().max(1);
    let norm = block_last
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    let mean = block_last.iter().map(|&v| v as f64).sum::<f64>() / (n as f64);
    let max_val = block_last
        .iter()
        .map(|&v| (v as f64).abs())
        .fold(0.0f64, f64::max);
    let sparsity = block_last.iter().filter(|&&v| v.abs() < 0.05).count() as f64 / (n as f64);
    let attn_energy = attn_last
        .iter()
        .map(|&v| (v as f64) * (v as f64))
        .sum::<f64>()
        .sqrt();
    let stride = (n / 32).max(1);
    let sampled: Vec<f64> = block_last
        .iter()
        .step_by(stride)
        .take(32)
        .map(|&v| ((v as f64) * 10_000.0).round() / 10_000.0)
        .collect();

    let round3 = |x: f64| (x * 1000.0).round() / 1000.0;
    let round4 = |x: f64| (x * 10_000.0).round() / 10_000.0;
    LayerTelemetry {
        layer,
        name: format!("L{}: Transformer Block", layer + 1),
        norm: round3(norm),
        mean: round4(mean),
        max: round3(max_val),
        sparsity: round3(sparsity),
        mlp_activity: round3((norm - attn_energy).max(0.0)),
        attention_energy: round3(attn_energy),
        sampled_neurons: sampled,
    }
}

impl GuardianNativeForCausalLM {
    pub fn load_safetensors(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|e| format!("Failed to read native model {}: {e}", path.display()))?;
        let tensors = SafeTensors::deserialize(&bytes)
            .map_err(|e| format!("Failed to parse native model safetensors: {e}"))?;

        let cfg = GuardianNativeConfig::nano();
        let embed_tokens = tensor_to_f32_2d(&tensors, "embed_tokens.weight")?;
        let norm_weight = tensor_to_f32_1d(&tensors, "norm.weight")?;
        let lm_head_t = if let Ok(w) = tensor_to_f32_2d(&tensors, "lm_head.weight") {
            w.t().to_owned()
        } else {
            embed_tokens.t().to_owned()
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(NativeLayerWeights {
                input_norm: tensor_to_f32_1d(
                    &tensors,
                    &format!("layers.{i}.input_layernorm.weight"),
                )?,
                post_attn_norm: tensor_to_f32_1d(
                    &tensors,
                    &format!("layers.{i}.post_attention_layernorm.weight"),
                )?,
                q_proj_t: tensor_to_f32_2d(&tensors, &format!("layers.{i}.attn.q_proj.weight"))?
                    .t()
                    .to_owned(),
                k_proj_t: tensor_to_f32_2d(&tensors, &format!("layers.{i}.attn.k_proj.weight"))?
                    .t()
                    .to_owned(),
                v_proj_t: tensor_to_f32_2d(&tensors, &format!("layers.{i}.attn.v_proj.weight"))?
                    .t()
                    .to_owned(),
                o_proj_t: tensor_to_f32_2d(&tensors, &format!("layers.{i}.attn.o_proj.weight"))?
                    .t()
                    .to_owned(),
                gate_proj_t: tensor_to_f32_2d(
                    &tensors,
                    &format!("layers.{i}.mlp.gate_proj.weight"),
                )?
                .t()
                .to_owned(),
                up_proj_t: tensor_to_f32_2d(&tensors, &format!("layers.{i}.mlp.up_proj.weight"))?
                    .t()
                    .to_owned(),
                down_proj_t: tensor_to_f32_2d(
                    &tensors,
                    &format!("layers.{i}.mlp.down_proj.weight"),
                )?
                .t()
                .to_owned(),
            });
        }

        let head_dim = cfg.d_model / cfg.n_heads;
        let (cos_cache, sin_cache) = build_rope_cache(cfg.max_seq_len, head_dim, cfg.rope_theta);

        Ok(Self {
            config: cfg,
            embed_tokens,
            norm_weight,
            lm_head_t,
            layers,
            cos_cache,
            sin_cache,
        })
    }

    pub fn forward_last_logits_with_telemetry(
        &self,
        token_ids: &[usize],
    ) -> (Vec<f32>, Vec<LayerTelemetry>) {
        let start = token_ids.len().saturating_sub(self.config.max_seq_len);
        let ids = &token_ids[start..];
        let seq_len = ids.len().max(1);
        let d_model = self.config.d_model;
        let n_heads = self.config.n_heads;
        let n_kv_heads = self.config.n_kv_heads;
        let head_dim = d_model / n_heads;
        let kv_groups = n_heads / n_kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut h = Array2::<f32>::zeros((seq_len, d_model));
        for (pos, &id) in ids.iter().enumerate() {
            let row = self.embed_tokens.row(id % self.embed_tokens.nrows());
            h.row_mut(pos).assign(&row);
        }

        let mut telemetry = Vec::with_capacity(self.layers.len());
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&h, &layer.input_norm, self.config.rms_norm_eps);
            let mut q = normed.dot(&layer.q_proj_t);
            let mut k = normed.dot(&layer.k_proj_t);
            let v = normed.dot(&layer.v_proj_t);

            for pos in 0..seq_len {
                let cos_row = self.cos_cache.row(pos);
                let sin_row = self.sin_cache.row(pos);
                let cos_s = cos_row.as_slice().unwrap();
                let sin_s = sin_row.as_slice().unwrap();
                for head in 0..n_heads {
                    let s = head * head_dim;
                    apply_rope_to_vec(
                        &mut q.row_mut(pos).as_slice_mut().unwrap()[s..s + head_dim],
                        cos_s,
                        sin_s,
                    );
                }
                for kv_h in 0..n_kv_heads {
                    let s = kv_h * head_dim;
                    apply_rope_to_vec(
                        &mut k.row_mut(pos).as_slice_mut().unwrap()[s..s + head_dim],
                        cos_s,
                        sin_s,
                    );
                }
            }

            let mut attn_concat = Array2::<f32>::zeros((seq_len, d_model));
            for head in 0..n_heads {
                let kv_h = head / kv_groups;
                let q_s = head * head_dim;
                let kv_s = kv_h * head_dim;
                for i in 0..seq_len {
                    let mut scores = vec![0.0f32; i + 1];
                    let mut max_s = f32::NEG_INFINITY;
                    for (j, slot) in scores.iter_mut().enumerate() {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q[(i, q_s + d)] * k[(j, kv_s + d)];
                        }
                        let val = dot * scale;
                        *slot = val;
                        if val > max_s {
                            max_s = val;
                        }
                    }
                    let mut sum = 0.0f32;
                    for val in &mut scores {
                        *val = (*val - max_s).exp();
                        sum += *val;
                    }
                    for (j, &w) in scores.iter().enumerate() {
                        let prob = if sum > 0.0 { w / sum } else { 0.0 };
                        for d in 0..head_dim {
                            attn_concat[(i, q_s + d)] += prob * v[(j, kv_s + d)];
                        }
                    }
                }
            }

            let attn_out = attn_concat.dot(&layer.o_proj_t);
            let attn_last: Vec<f32> = attn_out.row(seq_len - 1).to_vec();
            h = &h + &attn_out;

            let normed2 = rms_norm(&h, &layer.post_attn_norm, self.config.rms_norm_eps);
            let mut gate = normed2.dot(&layer.gate_proj_t);
            let up = normed2.dot(&layer.up_proj_t);
            for (g, &u) in gate.iter_mut().zip(up.iter()) {
                let silu = *g / (1.0 + (-*g).exp());
                *g = silu * u;
            }
            let mlp_out = gate.dot(&layer.down_proj_t);
            h = &h + &mlp_out;

            let block_last: Vec<f32> = h.row(seq_len - 1).to_vec();
            telemetry.push(summarize_vec(l_idx, &block_last, &attn_last));
        }

        let final_norm = rms_norm(&h, &self.norm_weight, self.config.rms_norm_eps);
        let last_hidden = final_norm.row(seq_len - 1);
        let logits = last_hidden.dot(&self.lm_head_t);
        (logits.to_vec(), telemetry)
    }
}
