"""Download the pinned weights and upstream inference files. Verify even cached files."""

import hashlib
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

PACKAGE = Path(__file__).resolve().parent


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}. Remove the file and run setup again.")


def fetch() -> None:
    sources = json.loads((PACKAGE / "assets.json").read_text())
    for repo, source in sources.items():
        print(f"Checking {repo}", flush=True)
        for name, digest in source["files"].items():
            path = Path(source["directory"]) / name
            if not path.is_file():
                hf_hub_download(
                    repo, name, revision=source["revision"], local_dir=source["directory"]
                )
            verify(path, digest)
    shutil.copyfile(PACKAGE / "adapter_config.json", "liquidlilly1/adapter/adapter_config.json")
    print("Model files verified.")


if __name__ == "__main__":
    fetch()
