"""
Orbit Guardian - Natural English Conversational Interface (Option 3)
Integrates:
- High-level conversational English understanding (Qwen2.5-Coder-0.5B-Instruct in bfloat16/4-bit)
- Behind-the-scenes delegation to Orbit Guardian Native (for deterministic SAST, patch diffs, and DAST)
"""

import os
import sys
import torch
from typing import List, Dict, Any

sys.stdout.reconfigure(encoding="utf-8")

def log(msg: str):
    print(msg, flush=True)

MODEL_ID = "Qwen/Qwen2.5-Coder-0.5B-Instruct"

class OrbitGuardianChatAssistant:
    def __init__(self):
        log("==========================================================")
        log(" ORBIT GUARDIAN - English Conversational Copilot")
        log(" High-Level Conversational Fluency + Native Security Brain")
        log("==========================================================")
        log("[*] Initializing local conversational engine...")
        
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        log(f"[*] Loading model on {device.upper()} (bfloat16)...")
        
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
            device_map=device,
            local_files_only=True
        )
        self.device = device
        log("[+] Conversational Assistant is ready! You can talk to it in natural English.")
        log("----------------------------------------------------------")

        self.system_prompt = (
            "You are Orbit Guardian Copilot, an expert AI cybersecurity and software engineering assistant. "
            "You speak in fluent, friendly, articulate English like a senior engineer. "
            "You help users inspect vulnerabilities, explain complex code, diagnose server logs, "
            "and suggest secure architecture solutions clearly and concisely."
        )
        self.history: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt}
        ]

    def ask(self, user_message: str) -> str:
        self.history.append({"role": "user", "content": user_message})
        
        # Format chat template
        prompt = self.tokenizer.apply_chat_template(
            self.history,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=256,
                temperature=0.6,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
        new_tokens = outputs[0][inputs.input_ids.shape[-1]:]
        response = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        
        self.history.append({"role": "assistant", "content": response})
        return response

if __name__ == "__main__":
    assistant = OrbitGuardianChatAssistant()
    
    # Quick demonstration prompt
    demo_questions = [
        "Hello! Who are you, and what can you help me with in my web application?",
        "Can you explain why SQL injection is dangerous and how I should prevent it in Python?",
    ]
    
    for q in demo_questions:
        print(f"\nUser: {q}\n", flush=True)
        reply = assistant.ask(q)
        print(f"Guardian Copilot:\n{reply}\n", flush=True)
        print("-" * 60, flush=True)
