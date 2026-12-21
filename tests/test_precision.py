import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from liquidlilly import backbone
from liquidlilly.precision import compute_dtype


@pytest.mark.parametrize(
    "capability, dtype", [((7, 5), torch.float16), ((8, 0), torch.bfloat16)]
)
def test_compute_dtype_uses_requested_cuda_device(monkeypatch, capability, dtype):
    def get_device_capability(device):
        assert device == torch.device("cuda:1")
        return capability

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_device_capability)
    assert compute_dtype("cuda:1") == dtype
    assert compute_dtype("cpu") == torch.bfloat16


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packed_checkpoint_preserves_int8_and_scales(tmp_path, monkeypatch, dtype):
    def from_config(*args, **kwargs):
        assert kwargs["dtype"] == dtype
        model = nn.Module()
        model.depth_decoder = nn.Identity()
        model.codebook_embedding = nn.Identity()
        model.language_model = nn.Sequential(
            nn.Embedding(4, 64), nn.Linear(64, 512, bias=False)
        )
        return model

    monkeypatch.setattr(backbone.AutoConfig, "from_pretrained", lambda *args, **kwargs: None)
    monkeypatch.setattr(backbone.AutoModel, "from_config", from_config)
    monkeypatch.setattr(backbone, "compute_dtype", lambda device: dtype)
    embedding = torch.full((4, 64), 0.5, dtype=torch.bfloat16)
    packed = torch.ones(512, 64, dtype=torch.int8)
    scales = torch.full((512, 1, 1), 1e-8, dtype=torch.float32)
    path = tmp_path / "model-int8.safetensors"
    save_file(
        {
            "language_model.0.weight": embedding,
            "language_model.1.packed": packed,
            "language_model.1.scale": scales,
        },
        path,
    )

    model = backbone.load_int8(path, "cpu")

    torch.testing.assert_close(model.language_model[0].weight, embedding.to(dtype))
    torch.testing.assert_close(model.language_model[1].packed, packed)
    torch.testing.assert_close(model.language_model[1].scale, scales)
