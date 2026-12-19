# LiquidLilly-stack

Local, full-duplex voice calls with [LiquidLilly1](https://huggingface.co/mahiatlinux/LiquidLilly1). You can interrupt mid-sentence, correct a detail, or keep talking while the model answers.

**v1 is experimental.** I built this for fun on a small budget. It can miss a short greeting, repeat a question, or clip the end of a word.

## Run a call

The stack targets Linux x86-64 with Python 3.13, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU with bfloat16 support and a CUDA 13 compatible driver. I tested it on a 16 GB RTX 5060 Ti.

Choose one checkpoint. You need Hugging Face read access to the version you choose and space for the Python environment.

| Private checkpoint | Weight files | Server VRAM on RTX 5060 Ti |
| --- | ---: | ---: |
| [LiquidLilly1](https://huggingface.co/mahiatlinux/LiquidLilly1) · original | 6.99 GB | 6.9 GiB |
| [LiquidLilly1-INT8](https://huggingface.co/mahiatlinux/LiquidLilly1-INT8) · lower VRAM | 5.03 GB | 5.2 GiB |

Install the stack once. Skip login if you’re already authenticated.

```bash
git clone https://github.com/mahiatlinux/LiquidLilly-stack.git
cd LiquidLilly-stack
uv sync --frozen --no-dev
.venv/bin/hf auth login
```

**For INT8**, download and run the packed model directly. You can skip the original weights.

```bash
.venv/bin/python -m liquidlilly.fetch --quantize int8
.venv/bin/python -m liquidlilly --quantize int8
```

**For the original model**, use

```bash
.venv/bin/python -m liquidlilly.fetch
.venv/bin/python -m liquidlilly
```

On first launch, the server synthesizes a small set of acknowledgments and warms up the GPU. Once the server is listening, open [127.0.0.1:8765](http://127.0.0.1:8765/) in a browser on the same machine. Choose **Start call**, grant access, and start talking. Headphones help reduce echo.

The small waveform above the controls follows your microphone. Only Lilly’s replies fade in letter by letter. Caption timing follows audio playback and can drift slightly from the spoken words. The app doesn’t transcribe your speech.

Use the microphone button to mute or unmute and the moon button to switch to dark mode. The buttons use Lato Medium when installed and fall back to the system font.

**End call** disconnects the microphone and resets the conversation. Press **Ctrl+C** in the terminal to release the GPU. For later calls, repeat only the launch command for your checkpoint. Append `--port 9000` to use a different port.

## How INT8 works

The INT8 checkpoint includes the merged dialogue adapter. It stores 142 large language projections in groups of 64 weights with one FP32 scale per group. The hearing encoder, vocabulary readout, interruption classifier and voice model retain their original precision. Caramel’s token embedding table uses about 287 MiB of system RAM and sends only the requested rows to the GPU.

Already have the original weights? You can run `.venv/bin/python -m liquidlilly --quantize int8` without another download. The stack uses the packed file when present and otherwise quantizes the original in memory at startup. Both versions can share a directory. To return to the original precision, fetch the original once and launch without the flag.

VRAM figures above come from `nvidia-smi` after warm-up on a 16 GB RTX 5060 Ti. Three short synthetic calls produced the same final captions in both modes. Other replies can differ, and rebuilding context after an interruption can take a few extra milliseconds.

## How it works

Every 80 ms the browser sends two channels to the local server, one from the microphone and one containing the audio the browser actually played. LFM3-Audio-2B processes both streams directly. A rank-64 adapter and a learned interface let it generate words, pauses, and tone cues as it listens. A separate prediction head helps it decide when to yield.

Caramel-2 starts voicing the reply while the model is still generating it. The browser queues at most two 160 ms packets and can fade out pending speech on interruption. No separate transcription service is involved.

The server accepts one call at a time on the loopback interface. It saves no call recordings. Setup downloads the weights, tokenizers, configuration, and upstream model code at [pinned revisions](liquidlilly/assets.json) and verifies each file with SHA-256. The runtime loads the verified LFM3 Python code locally and can run offline.

## Checks

The tests run without model weights. CUDA kernel tests skip when no GPU is available. The audio worklet test requires Node.js.

```bash
uv sync --frozen
.venv/bin/python -m pytest -q
.venv/bin/ruff check
.venv/bin/ruff format --check
node tests/audio.cjs
```

## License

The original stack code is [MIT licensed](LICENSE). The Caramel-2 inference port is adapted from [Cloudy](https://cloudy.so) under [Apache 2.0](licenses/Caramel-2.txt). See [NOTICE](NOTICE) and the model terms for [LiquidLilly1](https://huggingface.co/mahiatlinux/LiquidLilly1/blob/main/LICENSE.md) and [LiquidLilly1-INT8](https://huggingface.co/mahiatlinux/LiquidLilly1-INT8/blob/main/LICENSE.md).
