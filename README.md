# LiquidLilly-stack

Local, full-duplex voice calls with [LiquidLilly1](https://huggingface.co/mahiatlinux/LiquidLilly1). You can interrupt mid-sentence, correct a detail, or keep talking while the model answers.

**v1 is experimental.** I built this for fun on a small budget. It can miss a short greeting, repeat a question, or clip the end of a word.

This release includes the browser client, inference and [INT8 quantization code](liquidlilly/quantization.py), plus both checkpoints on Hugging Face. **The training code hasn’t been released yet.**

## Run a call

Install [uv](https://docs.astral.sh/uv/) and use Python 3.13. The same commands work on both platforms. `uv` installs the GPU backend for your machine.

| Platform | Requirements | Tested on |
| --- | --- | --- |
| macOS | Apple silicon, macOS 15 or later, native arm64 Python | M4 MacBook Air, 24 GB, macOS 27.2 |
| Linux x86-64 | NVIDIA GPU with compute capability 7.5 or later and a CUDA 13 compatible driver | RTX 5060 Ti (16 GB), Tesla T4 (16 GB) |

**On Mac, start with INT8.** The [MLX backend](liquidlilly/mac) runs the models on Metal. It uses the same checkpoints as Linux, without CUDA, Triton or a conversion step. Intel Macs and Python under Rosetta are unsupported.

Both checkpoints are public. Choose one and allow extra disk space for the Python environment.

| Checkpoint | Weight files | Server VRAM on RTX 5060 Ti |
| --- | ---: | ---: |
| [LiquidLilly1](https://huggingface.co/mahiatlinux/LiquidLilly1) · original | 6.99 GB | 6.9 GiB |
| [LiquidLilly1-INT8](https://huggingface.co/mahiatlinux/LiquidLilly1-INT8) · lower VRAM | 5.03 GB | 5.2 GiB |

Install the stack once. If you already cloned it, run `uv sync --frozen --no-dev` in the repo.

```bash
git clone https://github.com/mahiatlinux/LiquidLilly-stack.git
cd LiquidLilly-stack
uv sync --frozen --no-dev
```

**On Turing (Tesla T4, RTX 20 series, GTX 16 series),** the CUDA backend uses fp16. Start with INT8 and install [causal-conv1d](#cuda-causal-convolution) before running a call.

**For INT8**, download and run the packed model directly. The fetch command verifies files you already have and downloads only missing files.

```bash
.venv/bin/python -m liquidlilly.fetch --quantize int8
.venv/bin/python -m liquidlilly --quantize int8
```

**For the original model**, use the same commands without the INT8 flag.

```bash
.venv/bin/python -m liquidlilly.fetch
.venv/bin/python -m liquidlilly
```

On first launch, the server synthesizes a small set of acknowledgments and warms up the GPU. On Mac, look for `Loading LiquidLilly1 (int8 on mlx)` or `(bf16 on mlx)`. Wait for the server URL, then open [127.0.0.1:8765](http://127.0.0.1:8765/) in a browser on the same machine. Choose **Start call**, grant microphone access, and start talking. Headphones help reduce echo.

Mac playback buffers up to eight 160 ms packets before it starts, or fewer if the reply ends sooner. Short acknowledgments play immediately. On the M4, a reply can take a few seconds to start. Longer replies and interruptions can lag if inference falls behind.

The small waveform above the controls follows your microphone. Only Lilly’s replies fade in letter by letter. Caption timing follows audio playback and can drift slightly from the spoken words. The app doesn’t transcribe your speech.

Use the microphone button to mute or unmute and the moon button to switch to dark mode. The buttons use Lato Medium when installed and fall back to the system font.

**End call** disconnects the microphone and resets the conversation. Press **Ctrl+C** in the terminal to release the GPU. For later calls, repeat only the launch command for your checkpoint. Append `--port 9000` to use a different port.

### CUDA causal convolution

`causal-conv1d` accelerates the hearing encoder on Linux. It is strongly recommended on Turing. On a Tesla T4, a call using the PyTorch fallback went silent after about two replies. With the extension installed, the reporter got at least nine turns from the same input. [See the T4 report.](https://github.com/mahiatlinux/LiquidLilly-stack/issues/2)

After `uv sync`, install the [v1.7.0 wheel](https://github.com/Dao-AILab/causal-conv1d/releases/tag/v1.7.0) for the pinned Python 3.13, PyTorch 2.10 and CUDA 13.0 environment on Linux x86-64.

```bash
uv pip install --python .venv/bin/python --no-deps \
  'https://github.com/Dao-AILab/causal-conv1d/releases/download/v1.7.0/causal_conv1d-1.7.0%2Bcu13torch2.10cxx11abiTRUE-cp313-cp313-linux_x86_64.whl'
.venv/bin/python -c 'from causal_conv1d import causal_conv1d_fn, causal_conv1d_update'
```

Repeat the wheel install after an exact `uv sync`, which removes packages outside the lockfile. To build from source, install the [CUDA 13.0 Toolkit](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-installation-guide-linux/) with `nvcc` and the CUDA runtime headers. The v1.7.0 build includes `sm_75` for Turing.

```bash
uv pip install --python .venv/bin/python setuptools wheel ninja
CUDA_HOME=/usr/local/cuda-13.0 CAUSAL_CONV1D_FORCE_BUILD=TRUE \
  uv pip install --python .venv/bin/python --no-build-isolation --no-deps \
  'causal-conv1d @ git+https://github.com/Dao-AILab/causal-conv1d.git@v1.7.0'
```

## How INT8 works

The INT8 checkpoint includes the merged dialogue adapter. It stores 142 large language projections in groups of 64 weights with one FP32 scale per group. MLX shifts the signed bytes to unsigned values and adjusts the group bias without requantizing the weights. The hearing encoder, vocabulary readout, interruption classifier and voice model remain floating point. On CUDA, Caramel’s token embedding table uses about 287 MiB of system RAM and sends only the requested rows to the GPU.

Already have the original weights? You can run `.venv/bin/python -m liquidlilly --quantize int8` without another download. The stack uses the packed file when present and otherwise quantizes the original in memory at startup. Both versions can share a directory. To return to the original precision, fetch the original once and launch without the flag.

VRAM figures above come from `nvidia-smi` after warm-up on a 16 GB RTX 5060 Ti. Three short synthetic calls produced the same final captions in both modes. Other replies can differ, and rebuilding context after an interruption can take a few extra milliseconds.

## How it works

Every 80 ms the browser sends two channels to the local server, one from the microphone and one containing the audio the browser actually played. LFM3-Audio-2B processes both streams directly. A rank-64 adapter and a learned interface let it generate words, pauses, and tone cues as it listens. A separate prediction head helps it decide when to yield.

Caramel-2 starts voicing the reply while the model is still generating it. The Mac backend uses five flow steps per patch instead of twelve on CUDA. The browser can queue up to 16 packets on Mac or two on Linux. An interruption discards unplayed packets and fades out the current one. No separate transcription service is involved.

The server accepts one call at a time on the loopback interface. It saves no call recordings. Setup downloads the weights, tokenizers, configuration, and upstream model code at [pinned revisions](liquidlilly/assets.json) and verifies each file with SHA-256. The runtime loads the verified LFM3 Python code locally and can run offline.

## Checks

The tests run without model weights. MLX tests run on Mac and CUDA kernel tests run on NVIDIA GPUs. The audio worklet test requires Node.js.

```bash
uv sync --frozen
.venv/bin/python -m pytest -q
.venv/bin/ruff check
.venv/bin/ruff format --check
node tests/audio.cjs
```

## License

The original stack code is [MIT licensed](LICENSE). The Caramel-2 inference port is adapted from [Cloudy](https://cloudy.so) under [Apache 2.0](licenses/Caramel-2.txt). See [NOTICE](NOTICE) and the model terms for [LiquidLilly1](https://huggingface.co/mahiatlinux/LiquidLilly1/blob/main/LICENSE.md) and [LiquidLilly1-INT8](https://huggingface.co/mahiatlinux/LiquidLilly1-INT8/blob/main/LICENSE.md).
