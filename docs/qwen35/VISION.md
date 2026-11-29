# Qwen3.8-27B GGUF image parity

The BF16 projector was added at publisher revision
`7af3b8fef254c9246345e0aa6dfc5ea8b5c45f02`. The revision lists the identical
Q4_K_M backbone SHA-256 used for the earlier text qualification. Candle
verified the 931,146,016-byte projector against its published SHA-256.
The exact artifacts and upstream references are listed in [SOURCES.md](SOURCES.md).

## Runtime interface

The [Candle example](../../candle-examples/examples/qwen38/README.md) accepts a
prompt and an optional PNG or JPEG. It verifies the pinned tokenizer and chat
template, retains both vision boundary tokens, and expands the single image
placeholder through `prefill_image`.

`qwen35::vision::ImageProjector::load` takes the projector path, expected
SHA-256, hidden size of the admitted text model, patch ceiling and CPU device.
`encode_rgb8` takes one pre-sized RGB8 image. Width and height must be
multiples of the patch size times the spatial merge size. `CpuModel::prefill_image`
and `HybridGpuModel::prefill_image` take the token prefix, projected image,
and token suffix. The supplied sequences include the vision boundary tokens.
The text model places image embeddings using interleaved M-RoPE and tracks the
rotary position separately from the cache length.

For host-managed cancellation, both models expose `prefill_image_with_cancel`.
It polls before each text token and projected image row. Admission errors
preserve state. Cancellation clears the KV and recurrent caches and resets
both positions. This API starts after image projection.

The GGUF encoder uses AVX-512 BF16 on the host. The hybrid path feeds those
embeddings to the CUDA-resident text projections. It shares the model graph
with the existing Qwen3-VL encoder through an explicit GGUF arithmetic path.
The GGUF arithmetic follows the reference's F16 patch operands, BF16 linear
operands, F16 GELU table rounding, and separate reductions for strided
attention scores and contiguous attention values. The two 256 × 256 proof
images exercise the single-image path in a 128-token context.

## Verification

- CPU passed the two-image prefill, cached decode and exact reset replay gate
  against llama.cpp b11765. The RTX 4090 then passed the same gate with the CPU
  projector and the CUDA decoder in the same session.
- Both backends measured zero projector RMS error and zero maximum
  log-probability error at nine decimal places. All four greedy tokens and
  both reset replays matched on each backend. The two images produced distinct
  prefill answer tokens.
- An independent component capture matched all 27 CPU encoder block outputs
  and all 327,680 projected values bit-for-bit for the first image.
- The hybrid run sampled 17,984 MiB peak total dedicated GPU memory. Both
  owned inference processes exited cleanly and released their resources.

[Artifact and reference receipt](D:/Compact_Evidence/candle/runs/qwen38-27b-vision-20261129/artifact-and-reference.json) ·
[CPU parity](D:/Compact_Evidence/candle/runs/qwen38-27b-vision-20261129/cpu-vision-green.json) ·
[RTX 4090 parity](D:/Compact_Evidence/candle/runs/qwen38-27b-vision-20261129/cuda-vision-green.json)

## Admission cleanup

The later cleanup checks the expected tensor inventory, shape, dtype, alignment,
file extent and disjoint byte ranges before allocating projector weights. It
rejects non-finite normalization epsilon and verifies CPU capabilities at the
reference arithmetic entry points. Eleven focused native tests passed, and
the exact publisher projector loaded with zero forwards. [Cleanup receipt](D:/Compact_Evidence/candle/runs/qwen38-vision-review-20261129/cleanup.json).

The hardened candidate then passed both existing image cases against the
same llama.cpp oracle on CPU, followed by the RTX 4090 decoder with the host
encoder. On each run, all four greedy tokens matched, both resets were exact,
and the maximum projector and log-probability errors were zero to nine decimal
places. Both Jobs released their resources. The hybrid run peaked at
18,139 MiB of total dedicated GPU memory. [Hardened-source receipt](D:/Compact_Evidence/candle/runs/qwen38-vision-requalification-20261129/qualification-final.json).

## Publication readiness

The Qwen-only candidate on `28fb09e4` resolves three projector lints through
type annotations. The same pinned Windows toolchain produced identical BF16
tail and F16 projection values before and after the change. All 12 focused
tests and strict Clippy passed with seven model or device cases ignored.
The earlier production CPU and hybrid RTX 4090 results retain their original
source identity. [Candidate and native proof](D:/Compact_Evidence/candle/runs/snac-qwen-moe-20261129/qwen/qualification.json).

The model-free cancellation follow-up verified reset and exact replay at the
prefix, image and suffix boundaries. The no-cancel prefill and cached-decode
control logits matched the prior source bit for bit. [Cancellation proof](D:/Compact_Evidence/candle/runs/qwen38-vision-cancellation-20261129/qualification.json).

## Published runtime qualification

Runtime commit `e1a3cf34dd280dc41dceddfefd2910a200659fdd` (tree
`53a32674951a8568ebec1b9eaa69f2ba63c5eab8`) passed the four production runs
with the [pinned GGUFs](SOURCES.md) and the llama.cpp b11765 reference.
CPU text and CPU image passed before hybrid RTX 4090 text and image.

| Backend | Text, two prompts | Single-image, two 256 x 256 fixtures |
|---|---|---|
| Windows CPU | 6/6 greedy tokens, two exact resets, maximum log-probability error 0.000996759 | 4/4 greedy tokens, two exact resets, zero measured projector and log-probability error to nine decimal places |
| Windows hybrid RTX 4090 | Same token/reset counts and maximum error, 18,233 MiB peak total VRAM | Same token/reset counts and measured errors, 18,192 MiB peak total VRAM |

The limit for the text comparison was 0.05. Both image runs use the AVX-512
BF16 host encoder and test image prefill, cached decode and replay with a
128-token context. Each test and its bounded Windows Job wrapper exited
zero. All four owned processes were verified gone.

[Qualification receipt](D:/Compact_Evidence/candle/runs/qwen38-e1a3cf34-production-parity-20261129/qualification.json)
SHA-256 `4a4738fafda4910c48303aa03781ed5a921a82fcb1de1baaac9e881c035ae82f`.

## Prompt and image-file example

`cargo run --release --locked --offline -p candle-examples --example qwen38`
accepts an ordinary text prompt with an optional image and projector. The
CPU text fixture matched all 23 input token IDs and generated `4` (ID 19).
The image fixture matched all 29 template token IDs, including both vision
boundaries. The 240 × 240 PNG resized to 256 × 256 with byte-exact Pillow
RGB output and 64 projected rows. The generated answer was `Red` (ID 5844),
matching the CPU llama.cpp oracle. Both cases exercised cached decoding
through the EOS stop and released their Windows Jobs.

[CPU entry-point receipt](D:/Compact_Evidence/candle/runs/qwen38-prompt-entry-20261129/qualification.json)
binds the working source, release executable and exact fixtures. The
hybrid RTX 4090 matched the CPU prompt IDs, generated IDs, image size and
RGB hash, and EOS stops. Image projection stayed on the CPU. Peak total
device memory was 18,181 MiB for text and 18,186 MiB for the PNG fixture.
[Hybrid CUDA receipt](D:/Compact_Evidence/candle/runs/qwen38-hybrid-entry-20261129/qualification.json).

## Practical context and image profile

`--profile practical` allows 512 positions shared by text tokens, projected
image rows and generated tokens. It allows up to 256 image rows. The `short`
default retains 128 positions and 64 image rows. Both profiles use the same
pinned Q4_K_M backbone, BF16 projector, tokenizer and chat template.

The larger profile passed on the 64 GB Windows host using CPU first and then
hybrid RTX 4090. Text and square-image cases both used 480 prefill positions
and generated 32 tokens. The source square PNG resized from 800 × 800 to
512 × 512 for exactly 256 image rows. Portrait PNG and landscape JPEG inputs
resized to 256 × 384 and 384 × 256 respectively, each with 96 rows.

| Case | CPU prefill | RTX 4090 hybrid prefill |
|---|---:|---:|
| Text at the position ceiling | 160.5 s | 58.5 s |
| Square image at the position ceiling | 156.6 s | 57.7 s |
| Portrait PNG | 39.1 s | 13.4 s |
| Landscape JPEG | 39.4 s | 13.4 s |

The square image took another 6.1 s on CPU or 6.9 s in the hybrid run for
file preprocessing and host projection. The peak Windows Job commit was
18.9 GiB on CPU and 19.4 GiB in the hybrid run. The RTX 4090 peaked at
18,131 MiB total dedicated use and retained at least 6,008 MiB free.

Both runs refused a decode past position 512 and preserved the full session
position. The qualification harness cancelled text and image prefill after
partial progress, verified the session reset to zero, reused the loaded model
for all four cases, and replayed the short control with bit-exact logits on
each backend. Generated IDs and stop reasons matched between backends for
all four cases. Both Windows Jobs exited zero and released their resources.

[Capacity qualification receipt](D:/Compact_Evidence/candle/runs/qwen38-practical-profile-20261129/qualification.json)
SHA-256 `ef442e299d1ee6748cce4e7ba29a5e8e95206d398fcdb7b5bc089cf3e3e9d9a3`.
