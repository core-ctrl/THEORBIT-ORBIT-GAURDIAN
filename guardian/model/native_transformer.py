"""
Orbit Guardian Native - Original Decoder-Only Transformer Architecture
100% Original PyTorch Implementation:
- Rotary Position Embeddings (RoPE)
- Root Mean Square Layer Normalization (RMSNorm)
- SwiGLU Feed-Forward Networks
- Grouped-Query Attention (GQA) with PyTorch SDPA (Flash/Memory Efficient Attention)
- Tied Output Embeddings
- Dual Heads: Generative LM Head + Independent Fast SAST Classification Head
"""

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class GuardianNativeConfig:
    vocab_size: int = 16384
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 2
    intermediate_size: int = 1365
    max_seq_len: int = 1024
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    num_cwe_classes: int = 16
    dropout: float = 0.0

    @classmethod
    def nano_config(cls) -> "GuardianNativeConfig":
        """Guardian-Nano ~40M Parameters (Optimized for 4GB RTX 2050)."""
        return cls(
            d_model=512,
            n_layers=8,
            n_heads=8,
            n_kv_heads=2,
            intermediate_size=1365,
            max_seq_len=1024
        )

    @classmethod
    def base_config(cls) -> "GuardianNativeConfig":
        """Guardian-Base ~105M Parameters."""
        return cls(
            d_model=768,
            n_layers=12,
            n_heads=12,
            n_kv_heads=4,
            intermediate_size=2048,
            max_seq_len=1024
        )

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len, dim]
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 1024, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        
        # Calculate frequency bands
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return self.cos_cached[:seq_len], self.sin_cached[:seq_len]

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # cos, sin: [seq_len, head_dim] -> unsqueeze for [1, seq_len, 1, head_dim]
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

class GroupedQueryAttention(nn.Module):
    def __init__(self, config: GuardianNativeConfig):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.num_key_value_groups = config.n_heads // config.n_kv_heads

        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads"

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = True
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        q = self.q_proj(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim)

        # Apply RoPE
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Transpose for PyTorch SDPA [batch, n_heads, seq_len, head_dim]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Expand KV heads to match Q heads for GQA
        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        # Scaled Dot-Product Attention with native Flash / Memory Efficient kernel
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

        # Transpose back: [batch, seq_len, n_heads * head_dim]
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.o_proj(out)

class TransformerBlock(nn.Module):
    def __init__(self, config: GuardianNativeConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ffn = SwiGLU(config.d_model, config.intermediate_size)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, is_causal=True)
        x = x + self.ffn(self.ffn_norm(x))
        return x

class GuardianNativeForCausalLM(nn.Module):
    """
    Orbit Guardian Native Model:
    Complete Decoder-Only Architecture with Tied Embeddings
    and Dual Generative + Fast SAST Classification Heads.
    """
    def __init__(self, config: Optional[GuardianNativeConfig] = None):
        super().__init__()
        self.config = config or GuardianNativeConfig.nano_config()

        # Word Token Embeddings
        self.embed_tokens = nn.Embedding(self.config.vocab_size, self.config.d_model)
        
        # Rotary Embeddings
        self.rotary_emb = RotaryEmbedding(
            dim=self.config.d_model // self.config.n_heads,
            max_seq_len=self.config.max_seq_len,
            theta=self.config.rope_theta
        )

        # Transformer Layers
        self.layers = nn.ModuleList([
            TransformerBlock(self.config) for _ in range(self.config.n_layers)
        ])

        # Final RMS Normalization
        self.norm = RMSNorm(self.config.d_model, eps=self.config.rms_norm_eps)

        # Head 1: Generative Causal LM Head (Tied weights with embed_tokens)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        # Head 2: Independent Fast SAST Classification Head (CWE + Severity Detection)
        self.sast_classifier = nn.Sequential(
            nn.Linear(self.config.d_model, 256),
            nn.SiLU(),
            nn.Linear(256, self.config.num_cwe_classes)
        )

        # Weight initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        sast_labels: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        batch_size, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(x, seq_len)

        for layer in self.layers:
            x = layer(x, cos, sin)

        hidden_states = self.norm(x)

        # Generative Logits
        lm_logits = self.lm_head(hidden_states)

        # Fast SAST Classification (Mean-pooled over sequence)
        pooled = hidden_states.mean(dim=1)
        sast_logits = self.sast_classifier(pooled)

        loss = None
        lm_loss = None
        sast_loss = None

        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            lm_loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )
            loss = lm_loss

        if sast_labels is not None:
            sast_loss = F.cross_entropy(sast_logits, sast_labels)
            loss = (loss + 0.5 * sast_loss) if loss is not None else sast_loss

        return {
            "loss": loss,
            "lm_loss": lm_loss,
            "sast_loss": sast_loss,
            "logits": lm_logits,
            "sast_logits": sast_logits,
            "hidden_states": hidden_states
        }

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        eos_token_id: Optional[int] = None
    ) -> torch.Tensor:
        """Autoregressive text generation with top-k sampling."""
        self.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                cond_ids = input_ids[:, -self.config.max_seq_len:]
                outputs = self(cond_ids)
                next_token_logits = outputs["logits"][:, -1, :]

                if temperature > 0:
                    probs = F.softmax(next_token_logits / temperature, dim=-1)
                    if top_k > 0:
                        topk_probs, topk_indices = torch.topk(probs, min(top_k, probs.size(-1)))
                        next_token = topk_indices.gather(
                            -1, torch.multinomial(topk_probs, num_samples=1)
                        )
                    else:
                        next_token = torch.multinomial(probs, num_samples=1)
                else:
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

                input_ids = torch.cat([input_ids, next_token], dim=-1)
                if eos_token_id is not None and next_token.item() == eos_token_id:
                    break

        return input_ids

    def get_num_params(self, non_embedding: bool = False) -> int:
        """Calculate parameter count."""
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.embed_tokens.weight.numel()
        return n_params
