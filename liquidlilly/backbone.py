"""Load LFM3 and its feature extractor from the pinned local snapshot."""

from pathlib import Path

import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module

ROOT = Path("models/hearing")


def load_original():
    model = AutoModelForMultimodalLM.from_pretrained(
        str(ROOT),
        dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=True,
        device_map="cuda",
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(
        str(ROOT), local_files_only=True, trust_remote_code=True
    )
    cls = get_class_from_dynamic_module(
        "feature_extraction_lfm3_audio.Lfm3AudioFeatureExtractor",
        str(ROOT),
        local_files_only=True,
    )
    extractor = cls()
    return model, tokenizer, extractor
