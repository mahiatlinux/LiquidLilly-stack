"""Compute precision selection for CUDA inference.

LFM3-Audio and Caramel are trained and published in bfloat16, which is native
on Ampere and newer GPUs (compute capability 8.0+). On older CUDA GPUs such as
Turing (T4, sm_75), PyTorch emulates bf16 arithmetic through fp32 upcasting,
which runs several times slower than the native fp16 tensor-core path those
chips do have. Measured on a Tesla T4 end to end, fp16 raises voice generation
from 0.28x to 0.80x realtime with numerically finite, coherent output.
"""

import torch


def compute_dtype(device="cuda"):
    """bf16 where it is natively supported, fp16 on older CUDA GPUs."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return torch.bfloat16
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16
