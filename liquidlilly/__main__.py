"""Start a local LiquidLilly1 call server."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--quantize", choices=["int8"], help="Use INT8 language weights to reduce VRAM"
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Port must be between 1 and 65535")
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from aiohttp import web

    from .backbone import INT8_PATH
    from .conversation import Conversation
    from .server import app

    packed = args.quantize == "int8" and INT8_PATH.is_file()
    if not packed and not Path("liquidlilly1/adapter/adapter_config.json").is_file():
        option = " --quantize int8" if args.quantize else ""
        parser.error(f"Download the models first with python -m liquidlilly.fetch{option}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A CUDA GPU with bfloat16 support is required")
    torch.set_num_threads(2)
    print(f"Loading LiquidLilly1 ({args.quantize or 'bf16'})…", flush=True)
    call = Conversation(quantize=args.quantize)
    call.warm()
    web.run_app(app(call, args.port), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
