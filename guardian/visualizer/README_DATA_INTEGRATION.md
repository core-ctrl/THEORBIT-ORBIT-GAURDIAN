# Neuron Link UI — Data Integration & Architecture Guide

This document explains how to wire real layer weights, attention scores, and activations from `Orbit-Local-Coder-1B` (60 layers) into the **NeuronLinkGraph** component and 3D visualizer.

---

## 1. Data Schema

The visualizer consumes a structured payload:

```typescript
interface NeuronLinkData {
  layers: { index: number; name: string; tag?: string }[];
  nodes: {
    id: string;
    name: string;
    layer: number;
    index: number;
    type: 'q' | 'kv' | 'mlp_up' | 'mlp_down' | 'norm' | 'input' | 'output';
    value: number; // Normalized activation [0.0 - 1.0]
    dim?: number;  // Projection dimension (e.g. 896, 4864)
  }[];
  connections: {
    id: string;
    sourceLayer: number;
    sourceNode: number;
    targetLayer: number;
    targetNode: number;
    weight: number; // Attention score or weight magnitude [0.0 - 1.0]
    color?: string; // Optional custom stroke
  }[];
}
```

---

## 2. Extracting Real Data from Orbit-1B

You can extract real weight matrices and attention maps directly using `guardian/model/instrumented_runner.py`:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json

def export_neuron_link_payload(model_path="guardian/models/orbit_1b_upscaled", output_json="guardian/visualizer/data/neuron_link_real.json"):
    # Load model
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map="cpu")
    
    layers_data = []
    nodes_data = []
    connections_data = []
    
    # 60 Layers
    for l_idx, layer in enumerate(model.model.layers):
        q_weight = layer.self_attn.q_proj.weight.data # [896, 896]
        k_weight = layer.self_attn.k_proj.weight.data # [128, 896]
        
        # Calculate mean activation / norm per head
        for h in range(14):
            head_norm = float(torch.norm(q_weight[h*64:(h+1)*64, :]).item())
            nodes_data.append({
                "id": f"L{l_idx}_Q{h}",
                "name": f"Q{h}",
                "layer": l_idx,
                "index": h,
                "type": "q",
                "value": min(1.0, head_norm / 50.0),
                "dim": 64
            })
            
        # Connect to next layer
        if l_idx < 59:
            connections_data.append({
                "id": f"conn_{l_idx}_{h}",
                "sourceLayer": l_idx,
                "sourceNode": h,
                "targetLayer": l_idx + 1,
                "targetNode": (h * 3) % 18,
                "weight": min(1.0, head_norm / 45.0)
            })

    payload = {
        "layers": [{"index": i, "name": f"Layer {i}"} for i in range(60)],
        "nodes": nodes_data,
        "connections": connections_data
    }
    
    with open(output_json, "w") as f:
        json.dump(payload, f, indent=2)

if __name__ == "__main__":
    export_neuron_link_payload()
```

---

## 3. Real-Time Telemetry Streaming

To stream live token generation pulses from the llama.cpp / engine backend:
- Establish a WebSocket on `ws://localhost:8080/ws/telemetry`.
- On every generated token step, send:
  ```json
  {
    "event": "TOKEN_PULSE",
    "token": "def",
    "active_layers": [0, 1, 19, 20, 39, 40, 59],
    "head_activations": [0.82, 0.45, 0.91, 0.12]
  }
  ```
- The visualizer automatically triggers `triggerSignalPulseWave()` and illuminates the active paths.
