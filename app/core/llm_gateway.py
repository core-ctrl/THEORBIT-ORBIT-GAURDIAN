import os
import json
import httpx
from typing import Tuple, Optional, List
from app.schemas.models import ModelOption

class LlmGateway:
    """
    Multi-Provider LLM & AI Gateway for Orbit Guardian.
    Supports user model switching from frontend:
    - Orbit Guardian Native (Zero-cost built-in expert engine)
    - Google Gemini (Gemini 1.5 Flash / 2.0)
    - Anthropic Claude (Claude 3.5 Sonnet / Thinking)
    - OpenAI GPT-4o
    - Ollama Local (LLaMA 3, DeepSeek-Coder running on localhost)
    """

    @classmethod
    def get_available_models(cls) -> List[ModelOption]:
        has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
        has_openai = bool(os.getenv("OPENAI_API_KEY"))
        has_gemini = bool(os.getenv("GEMINI_API_KEY"))
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

        return [
            ModelOption(
                id="guardian-native",
                name="Orbit Guardian Native (CyberSec & SRE)",
                provider_type="native",
                badge="Built-in (Zero Cost)",
                available=True,
                description="Deterministic offline cybersecurity inspection, AST heuristics, and statistical Z-Score anomaly engine."
            ),
            ModelOption(
                id="google-gemini",
                name="Google Gemini 1.5 Flash",
                provider_type="cloud_llm",
                badge="High Speed",
                available=has_gemini,
                description="Google's fast multimodal model with large context window for log and code analysis."
            ),
            ModelOption(
                id="anthropic-claude",
                name="Claude 3.5 Sonnet",
                provider_type="cloud_llm",
                badge="Deep Thinking",
                available=has_anthropic,
                description="Anthropic's flagship code generation, vulnerability patching, and reasoning model."
            ),
            ModelOption(
                id="openai-gpt4",
                name="OpenAI GPT-4o",
                provider_type="cloud_llm",
                badge="Omni",
                available=has_openai,
                description="OpenAI high-intelligence model for multi-tier vulnerability diagnosis and root-cause tracing."
            ),
            ModelOption(
                id="ollama-local",
                name="Ollama Local (LLaMA 3 / DeepSeek)",
                provider_type="local_llm",
                badge="100% Private (Local)",
                available=True,
                description="Local open-source weights running via Ollama on http://localhost:11434 with zero external telemetry."
            ),
            ModelOption(
                id="local-instruct",
                name="Orbit Local Instruct (Fluent English Copilot)",
                provider_type="local_llm",
                badge="100% Private (GPU/CPU)",
                available=True,
                description="Local 4-bit/bfloat16 instruct model running on your laptop GPU for natural, fluent English conversation and code explanation."
            )
        ]

    @classmethod
    def get_configured_providers(cls) -> list[str]:
        providers = ["guardian-native", "local-instruct"]
        if os.getenv("ANTHROPIC_API_KEY"): providers.append("anthropic-claude")
        if os.getenv("OPENAI_API_KEY"): providers.append("openai-gpt4")
        if os.getenv("GEMINI_API_KEY"): providers.append("google-gemini")
        providers.append("ollama-local")
        return providers

    # Known valid model IDs accepted from the frontend
    VALID_MODEL_IDS = frozenset({
        "guardian-native",
        "local-instruct",
        "google-gemini",
        "anthropic-claude",
        "openai-gpt4",
        "ollama-local",
    })

    _local_instruct_model = None
    _local_instruct_tokenizer = None

    @classmethod
    def _get_local_instruct(cls):
        if cls._local_instruct_model is None:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM
            model_id = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
            cls._local_instruct_tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            cls._local_instruct_model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
                device_map=device,
                local_files_only=True
            )
        return cls._local_instruct_model, cls._local_instruct_tokenizer

    @classmethod
    async def _call_local_instruct(cls, system_prompt: str, user_prompt: str) -> Tuple[str, str]:
        try:
            import torch
            model, tok = cls._get_local_instruct()
            device = "cuda" if torch.cuda.is_available() else "cpu"
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=350,
                    temperature=0.6,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tok.eos_token_id
                )
            new_tokens = outputs[0][inputs.input_ids.shape[-1]:]
            response = tok.decode(new_tokens, skip_special_tokens=True).strip()
            return response, "local-instruct-qwen"
        except Exception as e:
            return "", ""

    @classmethod
    async def generate_completion(
        cls,
        system_prompt: str,
        user_prompt: str,
        preferred_model: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Routes the prompt to the preferred model selected by the user,
        or falls back in priority order (Local Instruct -> Gemini -> Claude -> GPT-4o -> Ollama -> Native).
        """
        # --- Validate preferred_model ---
        if preferred_model and preferred_model not in cls.VALID_MODEL_IDS:
            print(
                f"[LlmGateway] WARNING: Unknown model id '{preferred_model}' received. "
                "Falling back to local-instruct. "
                f"Valid options: {sorted(cls.VALID_MODEL_IDS)}"
            )
            preferred_model = "local-instruct"

        # --- Explicit native engine request ---
        if preferred_model == "guardian-native":
            return "", "guardian-native"

        # --- Build ordered caller list based on preference ---
        callers = []
        if preferred_model == "local-instruct":
            callers.append(cls._call_local_instruct)
        if preferred_model == "google-gemini" or (not preferred_model and os.getenv("GEMINI_API_KEY")):
            callers.append(cls._call_gemini)
        if preferred_model == "anthropic-claude" or (not preferred_model and os.getenv("ANTHROPIC_API_KEY")):
            callers.append(cls._call_claude)
        if preferred_model == "openai-gpt4" or (not preferred_model and os.getenv("OPENAI_API_KEY")):
            callers.append(cls._call_openai)
        if preferred_model == "ollama-local":
            callers.append(cls._call_ollama)

        # --- Append remaining callers as fallback pool ---
        all_callers = [cls._call_local_instruct, cls._call_gemini, cls._call_claude, cls._call_openai, cls._call_ollama]
        for c in all_callers:
            if c not in callers:
                callers.append(c)

        # --- Try each caller in order, silently skip failures ---
        for caller in callers:
            try:
                text, prov = await caller(system_prompt, user_prompt)
                if text:
                    return text, prov
            except Exception:
                continue

        # --- All providers failed — use guardian-native offline engine ---
        return "", "guardian-native"

    @classmethod
    async def _call_claude(cls, system_prompt: str, user_prompt: str) -> Tuple[str, str]:
        anthropic_key = os.getenv("ANTHROPIC_API_KEY")
        if not anthropic_key:
            return "", ""
        async with httpx.AsyncClient(timeout=25.0) as client:
            res = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": anthropic_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json"
                },
                json={
                    "model": os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-20241022"),
                    "max_tokens": 1800,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}]
                }
            )
            if res.status_code == 200:
                data = res.json()
                text = "".join([c.get("text", "") for c in data.get("content", [])])
                return text, "anthropic-claude-3-5-sonnet"
        return "", ""

    @classmethod
    async def _call_openai(cls, system_prompt: str, user_prompt: str) -> Tuple[str, str]:
        openai_key = os.getenv("OPENAI_API_KEY")
        if not openai_key:
            return "", ""
        async with httpx.AsyncClient(timeout=25.0) as client:
            res = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {openai_key}",
                    "Content-Type": "application/json"
                },
                json={
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o"),
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "max_tokens": 1800
                }
            )
            if res.status_code == 200:
                data = res.json()
                return data["choices"][0]["message"]["content"], "openai-gpt-4o"
        return "", ""

    @classmethod
    async def _call_gemini(cls, system_prompt: str, user_prompt: str) -> Tuple[str, str]:
        gemini_key = os.getenv("GEMINI_API_KEY")
        if not gemini_key:
            return "", ""
        async with httpx.AsyncClient(timeout=25.0) as client:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={gemini_key}"
            res = await client.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [
                        {"role": "user", "parts": [{"text": f"{system_prompt}\n\nTask:\n{user_prompt}"}]}
                    ]
                }
            )
            if res.status_code == 200:
                data = res.json()
                text = data["candidates"][0]["content"]["parts"][0]["text"]
                return text, "google-gemini-1.5-flash"
        return "", ""

    @classmethod
    async def _call_ollama(cls, system_prompt: str, user_prompt: str) -> Tuple[str, str]:
        ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_MODEL", "llama3")
        async with httpx.AsyncClient(timeout=30.0) as client:
            res = await client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    "stream": False
                }
            )
            if res.status_code == 200:
                data = res.json()
                return data.get("message", {}).get("content", ""), f"ollama-{model}"
        return "", ""

