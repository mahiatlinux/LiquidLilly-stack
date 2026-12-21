"""Start a local LiquidLilly1 call server."""

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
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
    from .precision import compute_dtype
    from .server import app

    packed = args.quantize == "int8" and INT8_PATH.is_file()
    if not packed and not Path("liquidlilly1/adapter/adapter_config.json").is_file():
        option = " --quantize int8" if args.quantize else ""
        parser.error(f"Download the models first with python -m liquidlilly.fetch{option}")
    if sys.platform == "darwin":
        import mlx.core as mx

        from .mac import MacConversation as Conversation

        if not mx.metal.is_available():
            parser.error("LiquidLilly needs Apple silicon with Metal support")
    else:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (7, 5):
            parser.error("A CUDA GPU with compute capability 7.5 or newer is required")

        from .conversation import Conversation

    dtype = "fp16" if compute_dtype(Conversation.torch_device) == torch.float16 else "bf16"
    if dtype == "fp16":
        try:
            from causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: F401
        except (ImportError, OSError):
            print(
                "causal-conv1d is unavailable. On Turing, calls may stall with the "
                "PyTorch fallback. See 'CUDA causal convolution' in the README.",
                file=sys.stderr,
            )
    torch.set_num_threads(2)
    print(
        f"Loading LiquidLilly1 ({args.quantize or dtype} on {Conversation.backend})…",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=1) as worker:
        call = worker.submit(Conversation, quantize=args.quantize).result()
        worker.submit(call.warm).result()
        web.run_app(
            app(call, args.port, worker), host="127.0.0.1", port=args.port, access_log=None
        )


if __name__ == "__main__":
    main()
