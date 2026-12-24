"""
Offline weight conversion utility for Orbit Guardian Rust runtime.
Converts Python `.npz` (OrbitGuardianNeuralSLM) or `.pt` (GuardianNativeForCausalLM)
weights into `.safetensors` files loadable directly by `orbit-guardian` with zero Python at runtime.

Usage (requires Python + numpy/torch/safetensors offline):
  python rust/scripts/convert_weights_to_safetensors.py \
    --slm-npz weights/guardian_slm_weights.npz \
    --slm-out weights/guardian_slm_weights.safetensors

  python rust/scripts/convert_weights_to_safetensors.py \
    --native-pt guardian/weights/native_model.pt \
    --native-out guardian/weights/native_model.safetensors
"""

import argparse
from pathlib import Path


def convert_slm_npz(src: Path, dst: Path) -> None:
    import numpy as np
    from safetensors.numpy import save_file

    data = np.load(src)
    tensors = {k: np.asarray(data[k], dtype=np.float32) for k in data.files}
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst))
    print(f"Converted SLM weights {src} -> {dst} ({len(tensors)} tensors)")


def convert_native_pt(src: Path, dst: Path) -> None:
    import torch
    from safetensors.torch import save_file

    state = torch.load(src, map_location="cpu", weights_only=True)
    sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
    tensors = {k: v.detach().cpu().contiguous() for k, v in sd.items() if isinstance(v, torch.Tensor)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst))
    print(f"Converted Native LM weights {src} -> {dst} ({len(tensors)} tensors)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slm-npz", type=Path)
    parser.add_argument("--slm-out", type=Path, default=Path("weights/guardian_slm_weights.safetensors"))
    parser.add_argument("--native-pt", type=Path)
    parser.add_argument("--native-out", type=Path, default=Path("guardian/weights/native_model.safetensors"))
    args = parser.parse_args()

    if args.slm_npz:
        convert_slm_npz(args.slm_npz, args.slm_out)
    if args.native_pt:
        convert_native_pt(args.native_pt, args.native_out)


if __name__ == "__main__":
    main()
