# Qwen3.8-27B on CPU or hybrid CUDA

This offline example runs one prompt through the pinned Q4_K_M model. The
one-image path uses the matching BF16 projector and an AVX-512 BF16 CPU.
See the [model and tokenizer pins](../../../docs/qwen35/SOURCES.md).

Place `tokenizer.json` and `chat_template.jinja` from the pinned
[Qwen revision](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0)
in a local directory. The example verifies both files and the supplied GGUFs
before running inference.

```powershell
cargo run --release --locked --offline -p candle-examples --example qwen38 -- `
  --model D:\Models\Qwen3.8-27B-Q4_K_M.gguf --tokenizer-dir D:\Models\Qwen3.8-tokenizer `
  --prompt "What is two plus two? Answer with one digit."
```

For an image, append `--image C:\Images\sample.png --mmproj D:\Models\mmproj-Qwen3.8-27B-BF16.gguf`
and give a prompt about that image. These switches must appear together. The
example resizes PNG or JPEG input with aspect-preserving patch alignment and
Pillow bicubic sampling. Inputs are limited to 16 MiB and 4,096 pixels per
edge. Prompt tokens, projected image rows and the requested output share
the profile's position budget. `--profile short` is the default with 128
positions and up to 64 image rows. `--profile practical` allows 512 positions
and up to 256 image rows with the same pinned files on either backend.
The [capacity results](../../../docs/qwen35/VISION.md#practical-context-and-image-profile)
include 32 generated tokens at the full 512-position budget and timings for
square, portrait and landscape inputs.

The example uses greedy decoding and Qwen's non-thinking generation prompt.
`--max-new-tokens` defaults to 8. `--json` reports the input token IDs,
preprocessed image dimensions and SHA-256, generated token IDs and decoded text.

For hybrid CUDA, add `--features cuda` to the Cargo arguments and
`--device cuda` after `--`. The example uses CUDA device 0 for decoder
projections and keeps the recurrent state and BF16 image projector on the CPU.
Omitting `--device` selects CPU. An explicit CUDA request requires a CUDA
build and a working device.

On Windows, the RTX 4090 produced the same input and output token IDs, image
preprocessing result and EOS stops as the CPU for the pinned text and PNG
fixtures. Peak total dedicated device memory was 18,181 MiB for text and
18,186 MiB for the image run. [CPU comparison and CUDA proof](D:/Compact_Evidence/candle/runs/qwen38-hybrid-entry-20261129/qualification.json).
