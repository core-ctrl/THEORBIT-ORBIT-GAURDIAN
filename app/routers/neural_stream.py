"""
Orbit Guardian Native - Neural Stream WebSocket & Visualization Router
Integrates real-time token-by-token activation telemetry from Orbit-Guardian-Native-30M
into high-speed WebSockets for the full-screen Three.js neural visualizer.
"""

import os
import json
import asyncio
import time
from typing import Dict, Any, Optional
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

try:
    from guardian.model.instrumented_runner import instrumented_runner
except Exception:
    instrumented_runner = None

def _get_hw_telemetry() -> Dict[str, Any]:
    if instrumented_runner is not None:
        return instrumented_runner.get_hardware_telemetry()
    return {"device": "cpu (torch not installed)", "vram_mb": 0.0, "gpu_util_approx": 0.0}

def _is_model_loaded() -> bool:
    return bool(instrumented_runner is not None and instrumented_runner.is_loaded)

router = APIRouter(tags=["neural-visualization"])

HTML_FILE_PATH = os.path.join("guardian", "visualizer", "neural_core.html")

@router.get("/api/v1/guardian/neural/status")
async def get_neural_status():
    """Returns runtime telemetry, model metadata, and hardware specs."""
    hw = _get_hw_telemetry()
    loaded = _is_model_loaded()
    return JSONResponse({
        "model_name": "Orbit-Guardian-Native-30M",
        "architecture": "Decoder-Only Transformer (RoPE + GQA + SwiGLU)",
        "total_parameters": 30548752,
        "vocab_size": 16384,
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "n_kv_heads": 2,
        "intermediate_size": 1365,
        "device": hw["device"],
        "vram_mb": hw["vram_mb"],
        "gpu_util_percent": hw["gpu_util_approx"],
        "is_loaded": loaded,
        "status": "live" if loaded else "demo",
        "demo_mode_available": True
    })

@router.get("/neural-core", response_class=HTMLResponse)
@router.get("/visualize", response_class=HTMLResponse)
@router.get("/interactive-brain", response_class=HTMLResponse)
async def serve_neural_visualizer():
    """Serves the full-screen cinematic Three.js neural network visualizer."""
    if os.path.exists(HTML_FILE_PATH):
        with open(HTML_FILE_PATH, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    # Fallback to interactive_brain.html if neural_core.html not created yet
    fallback_path = os.path.join("guardian", "visualizer", "interactive_brain.html")
    if os.path.exists(fallback_path):
        with open(fallback_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Orbit Neural Core Visualizer initializing...</h1>")

@router.websocket("/api/v1/guardian/ws/visualize")
@router.websocket("/ws/neural-stream")
async def websocket_neural_stream(websocket: WebSocket):
    """
    Bidirectional WebSocket connection for live token-by-token forward pass streaming.
    Streams per-layer activation metrics, attention energy, and hardware telemetry.
    Supports controls: start, pause, resume, stop, select_layer, mode.
    """
    await websocket.accept()

    pause_event = asyncio.Event()
    pause_event.set()  # Not paused initially
    stop_event = asyncio.Event()
    active_generation_task: Optional[asyncio.Task] = None
    force_demo_mode = False

    # Send initial greeting & architecture metadata
    hw = _get_hw_telemetry()
    loaded = _is_model_loaded()
    status_str = "live" if loaded else "demo"
    await websocket.send_json({
        "type": "connected",
        "model_name": "Orbit-Guardian-Native-30M",
        "architecture": "Decoder-Only RoPE SwiGLU GQA (8 Blocks)",
        "total_parameters": 30548752,
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "n_kv_heads": 2,
        "device": hw["device"],
        "vram_mb": hw["vram_mb"],
        "status": status_str,
        "is_demo": not loaded,
        "message": f"Connected to Orbit Neural Core. Mode: {status_str.upper()}"
    })

    async def run_generation_stream(
        prompt: str,
        max_tokens: int = 1500,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        model_name: str = "auto"
    ):
        nonlocal force_demo_mode
        try:
            if not _is_model_loaded() or force_demo_mode:
                # Synthetic high-fidelity demo generator for testing / offline demo
                words = prompt.strip().split()
                if not words:
                    words = ["SEC_SCAN", "VERIFY", "TOKEN"]
                demo_pool = [
                    "SELECT", " *", " FROM", " users", " WHERE", " tenant_id", " = :id",
                    " AND", " is_active", " = true;", " /* SAST: Verified */", "\n",
                    "def", " sanitize_query", "(user_input: str):", "\n    return", " escape_sql(user_input)"
                ]
                start_t = time.perf_counter()
                for step in range(1, max_tokens + 1):
                    if stop_event.is_set():
                        await websocket.send_json({
                            "type": "stopped",
                            "step": step,
                            "status": "stopped",
                            "message": "Demo generation stopped by user."
                        })
                        break
                    await pause_event.wait()
                    await asyncio.sleep(0.06)

                    tok = demo_pool[(step - 1) % len(demo_pool)]
                    elapsed = max(0.001, time.perf_counter() - start_t)
                    tok_sec = round(step / elapsed, 1)

                    # Generate realistic synthetic layer activations for demo
                    import math
                    demo_layers = []
                    for l in range(8):
                        wave = math.sin(step * 0.4 + l * 0.8) * 0.5 + 0.5
                        norm = round(4.5 + l * 1.8 + wave * 2.5, 3)
                        mean = round((wave - 0.5) * 0.08, 4)
                        max_v = round(1.2 + wave * 1.8, 3)
                        sparsity = round(0.15 + (1.0 - wave) * 0.25, 3)
                        attn = round(wave * 2.2, 3)
                        mlp = round(max(0.0, norm - attn), 3)
                        sampled = [round(math.sin(step * 0.3 + l + n * 0.2) * 0.8 + wave * 0.5, 3) for n in range(32)]
                        demo_layers.append({
                            "layer": l,
                            "name": f"L{l+1}: GQA+SwiGLU",
                            "norm": norm,
                            "mean": mean,
                            "max": max_v,
                            "sparsity": sparsity,
                            "mlp_activity": mlp,
                            "attention_energy": attn,
                            "sampled_neurons": sampled
                        })

                    await websocket.send_json({
                        "type": "token",
                        "step": step,
                        "max_steps": max_tokens,
                        "token": tok,
                        "token_id": 1000 + step,
                        "accumulated_text": "".join(demo_pool[:step]),
                        "generated_count": step,
                        "tokens_per_sec": tok_sec,
                        "latency_ms": 32.5,
                        "device": "Demo Simulation (GPU Virtual)",
                        "gpu_vram_mb": 234.0,
                        "gpu_util_percent": 45.0,
                        "status": "demo",
                        "is_demo": True,
                        "demo_label": "DEMO / SIMULATION MODE (No real weights)",
                        "model_name": "Orbit-Guardian-Native-30M (Demo Simulator)",
                        "model_arch": "Decoder-Only (RoPE + GQA + SwiGLU)",
                        "d_model": 512,
                        "n_layers": 8,
                        "layer_telemetry": demo_layers
                    })

                await websocket.send_json({
                    "type": "complete",
                    "step": max_tokens,
                    "generated_count": max_tokens,
                    "status": "demo",
                    "is_demo": True,
                    "message": "Demo generation sequence completed."
                })
            else:
                # Real Native SLM forward pass execution
                final_answer = ""
                async for frame in instrumented_runner.stream_generate(
                    prompt=prompt,
                    model_name=model_name,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    pause_event=pause_event,
                    stop_event=stop_event
                ):
                    if frame.get("type") == "complete":
                        final_answer = frame.get("accumulated_text", "")
                    await websocket.send_json(frame)

                # Continuous Learning Flywheel: Harvest and sanitize interaction for self-improvement
                if final_answer and not force_demo_mode:
                    try:
                        from guardian.guardian_runtime.continuous_learner import continuous_learner
                        continuous_learner.evaluate_and_record(
                            user_prompt=prompt,
                            assistant_response=final_answer,
                            model_name=model_name
                        )
                    except Exception:
                        pass
        except asyncio.CancelledError:
            pass
        except Exception as e:
            try:
                await websocket.send_json({
                    "type": "error",
                    "message": f"Generation error: {str(e)}",
                    "status": "error"
                })
            except Exception:
                pass

    try:
        while True:
            data = await websocket.receive_text()
            try:
                payload = json.loads(data)
            except Exception:
                continue

            action = payload.get("action", "")

            if action == "generate" or action == "start":
                # Cancel previous generation if running
                if active_generation_task and not active_generation_task.done():
                    stop_event.set()
                    active_generation_task.cancel()
                    await asyncio.sleep(0.05)

                stop_event.clear()
                pause_event.set()

                prompt = payload.get("prompt", "SELECT * FROM users WHERE id = '1'")
                model_choice = payload.get("model", "auto")
                max_tokens = min(2048, max(16, int(payload.get("max_tokens", 1500))))
                temperature = float(payload.get("temperature", 0.2))
                top_k = int(payload.get("top_k", 40))
                top_p = float(payload.get("top_p", 0.9))
                repetition_penalty = float(payload.get("repetition_penalty", 1.1))

                active_generation_task = asyncio.create_task(
                    run_generation_stream(
                        prompt=prompt,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        model_name=model_choice
                    )
                )

            elif action == "pause":
                pause_event.clear()
                await websocket.send_json({
                    "type": "status_change",
                    "status": "paused",
                    "message": "Inference pipeline paused."
                })

            elif action == "resume":
                pause_event.set()
                await websocket.send_json({
                    "type": "status_change",
                    "status": "live" if instrumented_runner.is_loaded else "demo",
                    "message": "Inference pipeline resumed."
                })

            elif action == "stop":
                stop_event.set()
                pause_event.set()
                if active_generation_task and not active_generation_task.done():
                    active_generation_task.cancel()
                await websocket.send_json({
                    "type": "status_change",
                    "status": "stopped",
                    "message": "Inference halted."
                })

            elif action == "set_mode":
                mode = payload.get("mode", "live")
                force_demo_mode = (mode == "demo")
                await websocket.send_json({
                    "type": "mode_changed",
                    "mode": "demo" if force_demo_mode else ("live" if instrumented_runner.is_loaded else "demo"),
                    "is_demo": force_demo_mode or not instrumented_runner.is_loaded
                })

            elif action == "ping":
                await websocket.send_json({"type": "pong", "time": time.time()})

    except WebSocketDisconnect:
        if active_generation_task and not active_generation_task.done():
            active_generation_task.cancel()
