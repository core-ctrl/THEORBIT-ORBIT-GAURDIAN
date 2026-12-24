use orbit_guardian::config::AppConfig;
use orbit_guardian::inference::native_transformer::GuardianNativeForCausalLM;
use orbit_guardian::inference::slm_classifier::OrbitGuardianNeuralSlm;
use orbit_guardian::inference::ModelRegistry;
use safetensors::tensor::{Dtype, TensorView};
use std::collections::BTreeMap;
use std::fs;
use tempfile::NamedTempFile;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn loads_synthetic_slm_safetensors_and_classifies_deterministically() {
    let vocab_size = 32usize;
    let n_embd = 16usize;
    let block_size = 32usize;

    let mut data_bufs: BTreeMap<String, (Vec<usize>, Vec<u8>)> = BTreeMap::new();
    data_bufs.insert(
        "token_embeddings".into(),
        (
            vec![vocab_size, n_embd],
            f32_bytes(&vec![0.01f32; vocab_size * n_embd]),
        ),
    );
    data_bufs.insert(
        "position_embeddings".into(),
        (
            vec![block_size, n_embd],
            f32_bytes(&vec![0.005f32; block_size * n_embd]),
        ),
    );
    // Make category index 0 (SQL_INJECTION) strongly preferred
    let mut head = vec![0.0f32; n_embd * 5];
    for r in 0..n_embd {
        head[r * 5] = 10.0;
    }
    data_bufs.insert("head_vuln".into(), (vec![n_embd, 5], f32_bytes(&head)));

    for i in 0..6 {
        for name in ["wq", "wk", "wv", "wout"] {
            data_bufs.insert(
                format!("block_{i}_{name}"),
                (
                    vec![n_embd, n_embd],
                    f32_bytes(&vec![0.01f32; n_embd * n_embd]),
                ),
            );
        }
        data_bufs.insert(
            format!("block_{i}_ffn_in"),
            (
                vec![n_embd, n_embd * 4],
                f32_bytes(&vec![0.01f32; n_embd * n_embd * 4]),
            ),
        );
        data_bufs.insert(
            format!("block_{i}_ffn_out"),
            (
                vec![n_embd * 4, n_embd],
                f32_bytes(&vec![0.01f32; n_embd * n_embd * 4]),
            ),
        );
    }

    let views: Vec<(&str, TensorView<'_>)> = data_bufs
        .iter()
        .map(|(k, (shape, bytes))| {
            (
                k.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), bytes).unwrap(),
            )
        })
        .collect();
    let encoded = safetensors::serialize(views, &None).unwrap();
    let tmp = NamedTempFile::new().unwrap();
    fs::write(tmp.path(), &encoded).unwrap();

    let slm = OrbitGuardianNeuralSlm::load_safetensors(tmp.path()).expect("load slm");
    let pred = slm.predict_vulnerability(&[1, 2, 3]);
    assert_eq!(pred.predicted_category, "SQL_INJECTION");
    assert!(pred.confidence > 0.5);
}

#[test]
fn missing_or_corrupt_weights_fail_safely() {
    let tmp = NamedTempFile::new().unwrap();
    fs::write(tmp.path(), b"not-a-valid-safetensors-file").unwrap();
    assert!(OrbitGuardianNeuralSlm::load_safetensors(tmp.path()).is_err());
    assert!(GuardianNativeForCausalLM::load_safetensors(tmp.path()).is_err());

    let mut cfg = AppConfig::from_env();
    cfg.native_weights_path = tmp.path().to_path_buf();
    cfg.slm_weights_path = tmp.path().to_path_buf();
    let registry = ModelRegistry::load_from_config(&cfg);
    assert!(!registry.is_neural_loaded());
    assert!(registry.slm_classifier.is_none());
}
