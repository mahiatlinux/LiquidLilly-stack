"""Load LFM3 and its feature extractor from the pinned local snapshot."""

from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoModelForMultimodalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from .precision import compute_dtype

ROOT = Path("models/hearing")
INT8_PATH = ROOT / "model-int8.safetensors"


def load_int8(path, device="cuda"):
    from accelerate import init_empty_weights

    from .quantization import quantize_language

    dtype = compute_dtype(device)
    config = AutoConfig.from_pretrained(
        str(ROOT), trust_remote_code=True, local_files_only=True
    )
    # Construct only shapes for parameters. Keep the generated RoPE buffers on CPU.
    with init_empty_weights(include_buffers=False):
        model = AutoModel.from_config(config, trust_remote_code=True, dtype=dtype)
    del model.depth_decoder, model.codebook_embedding
    quantize_language(model.language_model)
    weights = load_file(path)
    if dtype == torch.float16:
        # assign=True takes the checkpoint dtype. Keep INT8 weights and FP32 scales intact.
        for name, weight in weights.items():
            if weight.dtype == torch.bfloat16:
                weights[name] = weight.to(dtype)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().to(device)


def load_backbone(folder, quantize, device="cuda"):
    if quantize == "int8" and INT8_PATH.is_file():
        model = load_int8(INT8_PATH, device)
    else:
        from peft import PeftModel

        model = AutoModelForMultimodalLM.from_pretrained(
            str(ROOT),
            dtype=compute_dtype(device),
            trust_remote_code=True,
            local_files_only=True,
            device_map=device,
        ).model.eval()
        model.language_model = (
            PeftModel.from_pretrained(
                model.language_model, folder / "adapter", local_files_only=True
            )
            .merge_and_unload(safe_merge=True)
            .eval()
        )
        if quantize == "int8":
            from .quantization import quantize_language

            quantize_language(model.language_model)
            if device == "cuda":
                torch.cuda.empty_cache()
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT), local_files_only=True, trust_remote_code=True
    )
    cls = get_class_from_dynamic_module(
        "feature_extraction_lfm3_audio.Lfm3AudioFeatureExtractor",
        str(ROOT),
        local_files_only=True,
    )
    return model, tokenizer, cls()
