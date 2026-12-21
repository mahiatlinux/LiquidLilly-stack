"""Compute precision selection for inference."""

import torch


def compute_dtype(device="cuda"):
    """bf16 where it is natively supported, fp16 on older CUDA GPUs."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return torch.bfloat16
    if torch.cuda.get_device_capability(device) < (8, 0):
        return torch.float16
    return torch.bfloat16
