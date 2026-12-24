pub mod bpe;
pub mod native_transformer;
pub mod slm_classifier;

use crate::config::AppConfig;
use bpe::GuardianNativeTokenizer;
use native_transformer::GuardianNativeForCausalLM;
use slm_classifier::OrbitGuardianNeuralSlm;
use tracing::{info, warn};

pub struct ModelRegistry {
    pub bpe_tokenizer: Option<GuardianNativeTokenizer>,
    pub native_lm: Option<GuardianNativeForCausalLM>,
    pub slm_classifier: Option<OrbitGuardianNeuralSlm>,
}

impl ModelRegistry {
    pub fn load_from_config(cfg: &AppConfig) -> Self {
        let bpe_tokenizer = if cfg.native_tokenizer_path.exists() {
            match GuardianNativeTokenizer::from_file(&cfg.native_tokenizer_path) {
                Ok(tok) => {
                    info!(
                        path = %cfg.native_tokenizer_path.display(),
                        vocab_size = tok.vocab_size,
                        "Loaded Guardian Native BPE tokenizer"
                    );
                    Some(tok)
                }
                Err(err) => {
                    warn!(error = %err, "Failed to load Guardian Native BPE tokenizer");
                    None
                }
            }
        } else {
            warn!(
                path = %cfg.native_tokenizer_path.display(),
                "Guardian Native BPE tokenizer not found on disk"
            );
            None
        };

        let native_lm = if cfg.native_weights_path.exists() {
            match GuardianNativeForCausalLM::load_safetensors(&cfg.native_weights_path) {
                Ok(m) => {
                    info!(
                        path = %cfg.native_weights_path.display(),
                        "Loaded Guardian Native 30M Safetensors weights"
                    );
                    Some(m)
                }
                Err(err) => {
                    warn!(error = %err, "Failed to load Guardian Native 30M weights");
                    None
                }
            }
        } else {
            info!(
                path = %cfg.native_weights_path.display(),
                "Guardian Native 30M Safetensors weights absent; neural visualizer will run in explicit demo mode"
            );
            None
        };

        let slm_classifier = if cfg.slm_weights_path.exists() {
            match OrbitGuardianNeuralSlm::load_safetensors(&cfg.slm_weights_path) {
                Ok(m) => {
                    info!(
                        path = %cfg.slm_weights_path.display(),
                        "Loaded OrbitGuardianNeuralSLM Safetensors weights"
                    );
                    Some(m)
                }
                Err(err) => {
                    warn!(error = %err, "Failed to load OrbitGuardianNeuralSLM weights");
                    None
                }
            }
        } else {
            info!(
                path = %cfg.slm_weights_path.display(),
                "OrbitGuardianNeuralSLM Safetensors weights absent; /heal will report unavailable"
            );
            None
        };

        Self {
            bpe_tokenizer,
            native_lm,
            slm_classifier,
        }
    }

    pub fn is_neural_loaded(&self) -> bool {
        self.native_lm.is_some() && self.bpe_tokenizer.is_some()
    }
}
