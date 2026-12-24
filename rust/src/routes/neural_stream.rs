use crate::auth::authenticate_headers;
use crate::error::ApiError;
use crate::routes::AppState;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{header, HeaderMap, HeaderValue};
use axum::response::{Html, IntoResponse};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

#[derive(Debug, Deserialize)]
pub struct WsAuthQuery {
    pub token: Option<String>,
}

pub async fn get_neural_status(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    state.require_auth(&headers, "neural_status").await?;
    let loaded = state.models.is_neural_loaded();
    Ok(Json(json!({
        "model_name": "Orbit-Guardian-Native-30M",
        "architecture": "Decoder-Only Transformer (RoPE + GQA + SwiGLU)",
        "total_parameters": 30548752,
        "vocab_size": 16384,
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "n_kv_heads": 2,
        "intermediate_size": 1365,
        "device": "CPU (Rust Pure Native)",
        "vram_mb": 0.0,
        "gpu_util_percent": 0.0,
        "is_loaded": loaded,
        "status": if loaded { "live" } else { "demo" },
        "demo_mode_available": true,
    })))
}

pub async fn serve_neural_visualizer(State(state): State<AppState>) -> Html<String> {
    let primary = state.cfg.visualizer_dir.join("neural_core.html");
    if let Ok(html) = tokio::fs::read_to_string(&primary).await {
        return Html(html);
    }
    let fallback = state.cfg.visualizer_dir.join("interactive_brain.html");
    if let Ok(html) = tokio::fs::read_to_string(&fallback).await {
        return Html(html);
    }
    Html("<h1>Orbit Neural Core Visualizer initializing...</h1>".to_string())
}

pub async fn ws_neural_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(q): Query<WsAuthQuery>,
    ws: WebSocketUpgrade,
) -> Result<impl IntoResponse, ApiError> {
    let mut effective_headers = headers.clone();
    if !effective_headers.contains_key(header::AUTHORIZATION) {
        if let Some(tok) = q.token.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if let Ok(val) = HeaderValue::from_str(&format!("Bearer {tok}")) {
                effective_headers.insert(header::AUTHORIZATION, val);
            }
        }
    }
    authenticate_headers(&effective_headers, &state.cfg)?;
    Ok(ws.on_upgrade(move |socket| handle_ws(socket, state)))
}

async fn send_json(socket: &mut WebSocket, val: &Value) -> bool {
    let Ok(txt) = serde_json::to_string(val) else {
        return false;
    };
    socket.send(Message::Text(txt.into())).await.is_ok()
}

async fn handle_ws(mut socket: WebSocket, state: AppState) {
    let is_loaded = state.models.is_neural_loaded();
    let status_str = if is_loaded { "live" } else { "demo" };
    if !send_json(
        &mut socket,
        &json!({
            "type": "connected",
            "model_name": "Orbit-Guardian-Native-30M",
            "architecture": "Decoder-Only RoPE SwiGLU GQA (8 Blocks)",
            "total_parameters": 30548752,
            "d_model": 512,
            "n_layers": 8,
            "n_heads": 8,
            "n_kv_heads": 2,
            "device": "CPU (Rust Pure Native)",
            "vram_mb": 0.0,
            "status": status_str,
            "is_demo": !is_loaded,
            "message": format!("Connected to Orbit Neural Core. Mode: {}", status_str.to_uppercase()),
        }),
    )
    .await
    {
        return;
    }

    let paused = Arc::new(AtomicBool::new(false));
    let stopped = Arc::new(AtomicBool::new(false));
    let pause_notify = Arc::new(Notify::new());
    let mut force_demo_mode = false;
    let (tx, mut rx) = tokio::sync::mpsc::channel::<Value>(64);
    let mut active_task: Option<JoinHandle<()>> = None;

    loop {
        tokio::select! {
            Some(frame) = rx.recv() => {
                if !send_json(&mut socket, &frame).await {
                    break;
                }
            }
            incoming = socket.recv() => {
                let Some(Ok(msg)) = incoming else {
                    break;
                };
                let Message::Text(txt) = msg else {
                    continue;
                };
                let Ok(payload) = serde_json::from_str::<Value>(&txt) else {
                    continue;
                };
                let action = payload.get("action").and_then(|v| v.as_str()).unwrap_or("");
                match action {
                    "generate" | "start" => {
                        if let Some(handle) = active_task.take() {
                            stopped.store(true, Ordering::SeqCst);
                            pause_notify.notify_waiters();
                            handle.abort();
                        }
                        stopped.store(false, Ordering::SeqCst);
                        paused.store(false, Ordering::SeqCst);

                        let prompt = payload
                            .get("prompt")
                            .and_then(|v| v.as_str())
                            .unwrap_or("SELECT * FROM users WHERE id = '1'")
                            .to_string();
                        let max_tokens = payload
                            .get("max_tokens")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(1500)
                            .clamp(16, 2048) as usize;
                        let tx_clone = tx.clone();
                        let state_clone = state.clone();
                        let paused_c = Arc::clone(&paused);
                        let stopped_c = Arc::clone(&stopped);
                        let notify_c = Arc::clone(&pause_notify);
                        let demo = force_demo_mode || !state.models.is_neural_loaded();

                        active_task = Some(tokio::spawn(async move {
                            if demo {
                                run_demo_stream(prompt, max_tokens, tx_clone, paused_c, stopped_c, notify_c).await;
                            } else {
                                run_live_native_stream(state_clone, prompt, max_tokens, tx_clone, paused_c, stopped_c, notify_c).await;
                            }
                        }));
                    }
                    "pause" => {
                        paused.store(true, Ordering::SeqCst);
                        let _ = send_json(&mut socket, &json!({
                            "type": "status_change",
                            "status": "paused",
                            "message": "Inference pipeline paused.",
                        })).await;
                    }
                    "resume" => {
                        paused.store(false, Ordering::SeqCst);
                        pause_notify.notify_waiters();
                        let _ = send_json(&mut socket, &json!({
                            "type": "status_change",
                            "status": if state.models.is_neural_loaded() { "live" } else { "demo" },
                            "message": "Inference pipeline resumed.",
                        })).await;
                    }
                    "stop" => {
                        stopped.store(true, Ordering::SeqCst);
                        paused.store(false, Ordering::SeqCst);
                        pause_notify.notify_waiters();
                        if let Some(handle) = active_task.take() {
                            handle.abort();
                        }
                        let _ = send_json(&mut socket, &json!({
                            "type": "status_change",
                            "status": "stopped",
                            "message": "Inference halted.",
                        })).await;
                    }
                    "set_mode" => {
                        let mode = payload.get("mode").and_then(|v| v.as_str()).unwrap_or("live");
                        force_demo_mode = mode == "demo";
                        let eff_demo = force_demo_mode || !state.models.is_neural_loaded();
                        let _ = send_json(&mut socket, &json!({
                            "type": "mode_changed",
                            "mode": if eff_demo { "demo" } else { "live" },
                            "is_demo": eff_demo,
                        })).await;
                    }
                    "ping" => {
                        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
                        let _ = send_json(&mut socket, &json!({ "type": "pong", "time": now })).await;
                    }
                    _ => {}
                }
            }
        }
    }

    if let Some(handle) = active_task.take() {
        handle.abort();
    }
}

async fn wait_if_paused(paused: &AtomicBool, notify: &Notify) {
    while paused.load(Ordering::SeqCst) {
        notify.notified().await;
    }
}

async fn run_demo_stream(
    _prompt: String,
    max_tokens: usize,
    tx: tokio::sync::mpsc::Sender<Value>,
    paused: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    notify: Arc<Notify>,
) {
    const DEMO_POOL: &[&str] = &[
        "SELECT",
        " *",
        " FROM",
        " users",
        " WHERE",
        " tenant_id",
        " = :id",
        " AND",
        " is_active",
        " = true;",
        " /* SAST: Verified */",
        "\n",
        "def",
        " sanitize_query",
        "(user_input: str):",
        "\n    return",
        " escape_sql(user_input)",
    ];
    let start = Instant::now();
    let mut accumulated = String::new();

    for step in 1..=max_tokens {
        if stopped.load(Ordering::SeqCst) {
            let _ = tx
                .send(json!({
                    "type": "stopped",
                    "step": step,
                    "status": "stopped",
                    "message": "Demo generation stopped by user.",
                }))
                .await;
            return;
        }
        wait_if_paused(&paused, &notify).await;
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;

        let tok = DEMO_POOL[(step - 1) % DEMO_POOL.len()];
        accumulated.push_str(tok);
        let elapsed = start.elapsed().as_secs_f64().max(0.001);
        let tok_sec = ((step as f64 / elapsed) * 10.0).round() / 10.0;

        let mut demo_layers = Vec::with_capacity(8);
        for l in 0..8 {
            let wave = ((step as f64) * 0.4 + (l as f64) * 0.8).sin() * 0.5 + 0.5;
            let norm = ((4.5 + (l as f64) * 1.8 + wave * 2.5) * 1000.0).round() / 1000.0;
            let mean = (((wave - 0.5) * 0.08) * 10_000.0).round() / 10_000.0;
            let max_v = ((1.2 + wave * 1.8) * 1000.0).round() / 1000.0;
            let sparsity = ((0.15 + (1.0 - wave) * 0.25) * 1000.0).round() / 1000.0;
            let attn = ((wave * 2.2) * 1000.0).round() / 1000.0;
            let mlp = ((norm - attn).max(0.0) * 1000.0).round() / 1000.0;
            let sampled: Vec<f64> = (0..32)
                .map(|n| {
                    let v = ((step as f64) * 0.3 + (l as f64) + (n as f64) * 0.2).sin() * 0.8
                        + wave * 0.5;
                    (v * 1000.0).round() / 1000.0
                })
                .collect();
            demo_layers.push(json!({
                "layer": l,
                "name": format!("L{}: GQA+SwiGLU", l + 1),
                "norm": norm,
                "mean": mean,
                "max": max_v,
                "sparsity": sparsity,
                "mlp_activity": mlp,
                "attention_energy": attn,
                "sampled_neurons": sampled,
            }));
        }

        if tx
            .send(json!({
                "type": "token",
                "step": step,
                "max_steps": max_tokens,
                "token": tok,
                "token_id": 1000 + step,
                "accumulated_text": accumulated,
                "generated_count": step,
                "tokens_per_sec": tok_sec,
                "latency_ms": 32.5,
                "device": "Demo Simulation (No Weights Loaded)",
                "gpu_vram_mb": 0.0,
                "gpu_util_percent": 0.0,
                "status": "demo",
                "is_demo": true,
                "demo_label": "DEMO / SIMULATION MODE (No real weights)",
                "model_name": "Orbit-Guardian-Native-30M (Demo Simulator)",
                "model_arch": "Decoder-Only (RoPE + GQA + SwiGLU)",
                "d_model": 512,
                "n_layers": 8,
                "layer_telemetry": demo_layers,
            }))
            .await
            .is_err()
        {
            return;
        }
    }

    let _ = tx
        .send(json!({
            "type": "complete",
            "step": max_tokens,
            "generated_count": max_tokens,
            "status": "demo",
            "is_demo": true,
            "message": "Demo generation sequence completed.",
        }))
        .await;
}

async fn run_live_native_stream(
    state: AppState,
    prompt: String,
    max_tokens: usize,
    tx: tokio::sync::mpsc::Sender<Value>,
    paused: Arc<AtomicBool>,
    stopped: Arc<AtomicBool>,
    notify: Arc<Notify>,
) {
    let Some(tok) = &state.models.bpe_tokenizer else {
        return;
    };
    let mut ids = tok.encode_untrusted(&prompt);
    if ids.is_empty() {
        ids.push(tok.pad_token_id.unwrap_or(0));
    }

    let start = Instant::now();
    let mut accumulated = String::new();
    let mut generated_count = 0usize;

    for step in 1..=max_tokens {
        if stopped.load(Ordering::SeqCst) {
            let _ = tx
                .send(json!({
                    "type": "stopped",
                    "step": step,
                    "status": "stopped",
                    "message": "Halted.",
                }))
                .await;
            return;
        }
        wait_if_paused(&paused, &notify).await;

        let step_start = Instant::now();
        let state_bg = state.clone();
        let ids_bg = ids.clone();
        let Ok((mut logits, layer_telemetry)) = tokio::task::spawn_blocking(move || {
            let model = state_bg.models.native_lm.as_ref().expect("checked loaded");
            model.forward_last_logits_with_telemetry(&ids_bg)
        })
        .await
        else {
            break;
        };

        let seen: HashSet<usize> = ids.iter().copied().collect();
        for t in seen {
            if let Some(slot) = logits.get_mut(t) {
                if *slot > 0.0 {
                    *slot /= 1.45;
                } else {
                    *slot *= 1.45;
                }
            }
        }

        let next_id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);

        ids.push(next_id);
        generated_count += 1;
        let token_str = tok.decode(&[next_id], false);
        accumulated.push_str(&token_str);

        let step_ms = (step_start.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        let elapsed = start.elapsed().as_secs_f64().max(0.001);
        let tok_sec = ((generated_count as f64 / elapsed) * 10.0).round() / 10.0;

        if tx
            .send(json!({
                "type": "token",
                "step": step,
                "max_steps": max_tokens,
                "token": token_str,
                "token_id": next_id,
                "accumulated_text": accumulated,
                "generated_count": generated_count,
                "tokens_per_sec": tok_sec,
                "latency_ms": step_ms,
                "device": "CPU (Rust Pure Native)",
                "gpu_vram_mb": 0.0,
                "gpu_util_percent": 0.0,
                "status": "live",
                "is_demo": false,
                "model_name": "Orbit-Guardian-Native-30M",
                "model_arch": "Decoder-Only (RoPE + GQA + SwiGLU)",
                "d_model": 512,
                "n_layers": 8,
                "layer_telemetry": layer_telemetry,
            }))
            .await
            .is_err()
        {
            return;
        }

        if tok.eos_token_id == Some(next_id) {
            break;
        }
        tokio::task::yield_now().await;
    }

    let total_elapsed = start.elapsed().as_secs_f64().max(0.001);
    let _ = tx
        .send(json!({
            "type": "complete",
            "step": generated_count,
            "generated_count": generated_count,
            "accumulated_text": accumulated,
            "status": "live",
            "is_demo": false,
            "tokens_per_sec": ((generated_count as f64 / total_elapsed) * 10.0).round() / 10.0,
            "message": "Generation sequence completed.",
        }))
        .await;
}
