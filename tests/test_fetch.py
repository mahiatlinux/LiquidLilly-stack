import hashlib
import json
from pathlib import Path

import pytest

from liquidlilly import fetch


def test_fetch_reuses_verified_files_and_rejects_corruption(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch, "PACKAGE", tmp_path)
    file = Path("liquidlilly1/adapter/adapter_model.safetensors")
    digest = hashlib.sha256(b"weights").hexdigest()
    source = {"directory": ".", "revision": "v1", "files": {str(file): digest}}
    Path("assets.json").write_text(json.dumps({"example/model": source}))
    Path("adapter_config.json").write_text("{}")
    downloads = []

    def download(repo, name, *, revision, local_dir):
        downloads.append((repo, name, revision, local_dir))
        file.parent.mkdir(parents=True)
        file.write_bytes(b"weights")

    monkeypatch.setattr(fetch, "hf_hub_download", download)
    fetch.fetch()
    assert file.with_name("adapter_config.json").read_text() == "{}"
    fetch.fetch()
    file.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch.fetch()
    assert downloads == [("example/model", str(file), "v1", ".")]


def test_int8_fetch_needs_no_original_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(fetch, "PACKAGE", tmp_path)
    path = Path("models/hearing/model-int8.safetensors")
    digest = hashlib.sha256(b"packed").hexdigest()
    source = {"directory": ".", "revision": "int8-rev", "files": {str(path): digest}}
    sources = {fetch.ORIGINAL: {}, fetch.INT8: source}
    Path("assets.json").write_text(json.dumps(sources))
    downloads = []

    def download(repo, name, *, revision, local_dir):
        downloads.append((repo, name, revision, local_dir))
        path.parent.mkdir(parents=True)
        path.write_bytes(b"packed")

    monkeypatch.setattr(fetch, "hf_hub_download", download)
    fetch.fetch(int8=True)
    assert downloads == [(fetch.INT8, str(path), "int8-rev", ".")]
    assert not Path("liquidlilly1/adapter").exists()
    path.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch.fetch(int8=True)
