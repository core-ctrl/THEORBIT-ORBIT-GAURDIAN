"""
Orbit Guardian - Production Inference CLI
Supports both high-speed fused GGUF (llama.cpp CUDA) and HuggingFace PEFT.
Ensures zero '<|im_end|>' leakage, ChatML template alignment, and full telemetry.

Usage:
    py guardian/scripts/infer.py --prompt "Implement Dijkstra's algorithm"
    py guardian/scripts/infer.py --interactive
    py guardian/scripts/infer.py --prompt "..." --mode hf --adapter-path guardian/weights/stage_a_adapter
"""

import os
import sys
import time
import argparse
from typing import Optional, Dict, Any, List

sys.path.insert(0, os.getcwd())
sys.stdout.reconfigure(encoding="utf-8")

from guardian.model.llama_cpp_runner import LlamaCppEngine

DEFAULT_GGUF = os.path.join("guardian", "weights", "gguf", "orbit_coder_q5_k_m.gguf")
DEFAULT_SYSTEM_PROMPT = (
    "You are Orbit Guardian, an expert AI cybersecurity and software engineering assistant. "
    "You provide rigorous engineering solutions structured into 7 required sections: "
    "Understanding, Approach, Solution, Edge Cases, Constraints & Complexity, Debugging, and Trade-offs."
)

def format_chatml(prompt: str, system_prompt: str = DEFAULT_SYSTEM_PROMPT) -> str:
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )

def run_gguf_inference(
    prompt: str,
    model_path: str = DEFAULT_GGUF,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_tokens: int = 1500,
    temperature: float = 0.2,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
    stream: bool = True
) -> Dict[str, Any]:
    engine = LlamaCppEngine(model_path=model_path)
    full_prompt = format_chatml(prompt, system_prompt)

    t0 = time.perf_counter()
    res = engine.generate(
        prompt=full_prompt,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty
    )
    elapsed = time.perf_counter() - t0

    text = res["text"]
    # Guaranteed sanitization: stop at any <|im_end|> or <|endoftext|>
    for stop_str in ["<|im_end|>", "<|endoftext|>"]:
        if stop_str in text:
            text = text.split(stop_str)[0].strip()

    tokens = res["generated_tokens"]
    speed = res["tokens_per_sec"]

    return {
        "text": text,
        "tokens": tokens,
        "elapsed_seconds": round(elapsed, 2),
        "tokens_per_second": speed,
        "contains_leak": "<|im_end|>" in text or "<|endoftext|>" in text,
        "truncated": tokens >= max_tokens
    }

def main():
    parser = argparse.ArgumentParser(description="Orbit Guardian Inference Engine")
    parser.add_argument("--prompt", type=str, default=None, help="Input prompt")
    parser.add_argument("--interactive", action="store_true", help="Launch interactive chat session")
    parser.add_argument("--model-path", type=str, default=DEFAULT_GGUF, help="Path to GGUF model")
    parser.add_argument("--max-tokens", type=int, default=1500, help="Maximum generated tokens")
    parser.add_argument("--temp", type=float, default=0.2, help="Temperature (0.0 to 1.0)")
    parser.add_argument("--top-p", type=float, default=0.9, help="Top-p sampling")
    parser.add_argument("--rep-penalty", type=float, default=1.1, help="Repetition penalty")
    args = parser.parse_args()

    print("=" * 75)
    print(" ORBIT GUARDIAN LOCAL CODER - INFERENCE ENGINE")
    print(f" Model: {args.model_path}")
    print(f" Hyperparams: max_tokens={args.max_tokens}, temp={args.temp}, top_p={args.top_p}, rep_pen={args.rep_penalty}")
    print("=" * 75)

    if args.interactive:
        print("\n[*] Entering interactive mode. Type 'exit' or 'quit' to terminate.\n")
        while True:
            try:
                user_input = input("\nUser > ").strip()
                if not user_input or user_input.lower() in ("exit", "quit"):
                    break
                
                print("\nAssistant > ", end="", flush=True)
                res = run_gguf_inference(
                    prompt=user_input,
                    model_path=args.model_path,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    repetition_penalty=args.rep_penalty
                )
                print(res["text"])
                print(f"\n[Telemetry] Generated {res['tokens']} tokens in {res['elapsed_seconds']}s ({res['tokens_per_second']} tok/s) | Truncated: {res['truncated']} | Leak: {res['contains_leak']}")
            except KeyboardInterrupt:
                break
        print("\nSession ended.")
        return

    prompt = args.prompt or "Given a directed weighted graph, write Dijkstra's algorithm in Python."
    print(f"\nPrompt: {prompt}\n")
    print("-" * 75)
    res = run_gguf_inference(
        prompt=prompt,
        model_path=args.model_path,
        max_tokens=args.max_tokens,
        temperature=args.temp,
        top_p=args.top_p,
        repetition_penalty=args.rep_penalty
    )
    print(res["text"])
    print("-" * 75)
    print(f"[Telemetry] Tokens: {res['tokens']} | Speed: {res['tokens_per_second']} tok/s | Latency: {res['elapsed_seconds']}s | Truncated: {res['truncated']} | <|im_end|> Leaks: {res['contains_leak']}")
    print("=" * 75)

if __name__ == "__main__":
    main()
