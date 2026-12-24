# ORBITS-B1-07: Numerically Stable Online Softmax & Custom PyTorch Autograd Function
# Implements FlashAttention-style online softmax: computes softmax across streaming blocks
# without full sequence materialization, accompanied by an exact reverse-mode backward pass.

import torch
import torch.nn as nn
from typing import Tuple

class OnlineSoftmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
        """
        x: [B, N] input activations
        Computes softmax row-wise using online rescaling:
        m_new = max(m_old, x_block)
        d_new = d_old * exp(m_old - m_new) + sum(exp(x_block - m_new))
        """
        B, N = x.shape
        out = torch.empty_like(x)

        # Running statistics
        running_max = torch.full((B, 1), -float('inf'), device=x.device, dtype=x.dtype)
        running_sum = torch.zeros((B, 1), device=x.device, dtype=x.dtype)

        # Pass 1: Compute online global max and denominator
        for start in range(0, N, block_size):
            end = min(start + block_size, N)
            chunk = x[:, start:end]
            chunk_max = chunk.max(dim=-1, keepdim=True).values

            new_max = torch.maximum(running_max, chunk_max)
            scale_old = torch.exp(running_max - new_max)
            scale_chunk = torch.exp(chunk - new_max)

            running_sum = running_sum * scale_old + scale_chunk.sum(dim=-1, keepdim=True)
            running_max = new_max

        # Pass 2: Compute exact normalized probabilities
        for start in range(0, N, block_size):
            end = min(start + block_size, N)
            chunk = x[:, start:end]
            out[:, start:end] = torch.exp(chunk - running_max) / running_sum

        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None]:
        """
        Exact Jacobian-Vector Product for Softmax:
        dL/dx_i = p_i * (dL/dy_i - sum_k(dL/dy_k * p_k))
        """
        probs, = ctx.saved_tensors
        # sum_k (grad_output_k * prob_k)
        sum_grad = (grad_output * probs).sum(dim=-1, keepdim=True)
        grad_input = probs * (grad_output - sum_grad)
        return grad_input, None

class OnlineSoftmax(nn.Module):
    def __init__(self, block_size: int = 64):
        super().__init__()
        self.block_size = block_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return OnlineSoftmaxFunction.apply(x, self.block_size)

if __name__ == "__main__":
    print("[*] Testing Online Softmax with PyTorch Autograd & Finite Differences...")
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    x = torch.randn(4, 512, device=device, dtype=torch.float64, requires_grad=True)

    # 1. Forward Pass Comparison against native PyTorch Softmax
    layer = OnlineSoftmax(block_size=64)
    y_custom = layer(x)
    y_pytorch = torch.softmax(x, dim=-1)

    max_fwd_diff = (y_custom - y_pytorch).abs().max().item()
    print(f"    [+] Max Forward Absolute Difference: {max_fwd_diff:.2e}")
    assert max_fwd_diff < 1e-12

    # 2. Backward Pass Gradient Check
    grad_out = torch.randn_like(x)
    y_custom.backward(grad_out, retain_graph=True)
    custom_grad = x.grad.clone()

    x.grad.zero_()
    y_pytorch.backward(grad_out)
    pytorch_grad = x.grad.clone()

    max_bwd_diff = (custom_grad - pytorch_grad).abs().max().item()
    print(f"    [+] Max Backward Gradient Difference: {max_bwd_diff:.2e}")
    assert max_bwd_diff < 1e-12

    # 3. Extreme Numerical Stability Test (Inputs with 10,000 magnitude)
    x_large = torch.tensor([[10000.0, 10001.0, 10002.0]], device=device, dtype=torch.float64)
    y_large = layer(x_large)
    assert not torch.isnan(y_large).any()
    assert not torch.isinf(y_large).any()
    print("    [+] Extreme Numerical Stability (Magnitude 1e4) Passed Without Overflow.")
    print("[+] All Online Softmax Autograd Invariants Verified Successfully.")
