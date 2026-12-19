"""Start a local LiquidLilly1 call server."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    if not Path("liquidlilly1/adapter/adapter_config.json").is_file():
        parser.error("Download the models first with python -m liquidlilly.fetch")

    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from aiohttp import web

    from .conversation import Conversation
    from .server import app

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A CUDA GPU with bfloat16 support is required")
    torch.set_num_threads(2)
    print("Loading LiquidLilly1…", flush=True)
    call = Conversation()
    call.warm()
    web.run_app(app(call, args.port), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
