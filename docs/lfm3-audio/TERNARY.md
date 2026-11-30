# LFM3 FFN quality evaluation

The reference commands measure one frozen LFM3-1.7B checkpoint on
Windows CPU and, for the sensitivity replay, on RTX 4090. Use the pinned
offline Python environment and a single bounded Windows Job per lane.
The commands require local model files. No model weights, cached packages
or run output are included in this repository.

## Run the LFM3-1.7B FFN sensitivity pilot

The [frozen cases](../../tools/lfm3/ffn_pilot_cases.json) contain eight
calibration prompts and eight independently labeled held-out prompts. The
probe checks signed 512-wide Hadamard rotation on real activations before
fitting PTQ1_0 blocks for `w1`, `w3` and `w2` in zero-based layers 0, 12 and
23. It scores each projection in isolation, restores it, then scores all
nine together. Packed files carry row-major 28-byte blocks and are decoded
and inverse-rotated to F32 for the measurement. The teacher uses exact
BF16 checkpoint values with F32 arithmetic. This is a reference quality
comparison. Native packed residency and throughput still require a
separate Candle run.

Use `python -B -m tools.lfm3.ffn_sensitivity --help` for the inputs.
Pass a `candle.lfm3.reference-inputs.v1` file manifest covering the exact
model, normalized config, tokenizer, frozen cases, runtime and probe.
See the retained driver for the binding schema and checkpoint paths. Run
CPU first in a bounded Windows Job. The CUDA replay takes `--packed`
pointing to the completed CPU artifact directory and reads back every file
digest. The [retained CPU/CUDA driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-sensitivity-20261129/run-reference-v4.ps1)
shows the exact commands and limits.

Use `python -B -m tools.lfm3.ffn_q4_compare --help` for the separate GGUF
comparison. The [pinned LiquidAI GGUF](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/blob/b3f2ae5d73cd3c91bf40e8ba752c648aa05dffdf/LFM3-1.7B-Q4_K_M.gguf)
requires an LFM3-capable llama.cpp build. The
[retained comparator driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-sensitivity-20261129/run-q4-b11960.ps1)
uses the verified Windows x64 b11960 bundle and a loopback-only server. It
checks the exact prompt and answer token IDs, then scores the two alternatives
from unmasked next-token log probabilities. A missing answer token is a
failure. See the [bounded pilot results](STATUS.md#lfm3-17b-ffn-sensitivity).

## Measure the layer 0 w3 quality policy

The [chat cases](../../tools/lfm3/ffn_quality_cases.json) separate eight
development cases from 24 held-out cases. Freeze the prompts with
`python -B -m tools.lfm3.ffn_chat_quality freeze --help`. The evaluator
uses the pinned LiquidAI template with thinking disabled. It records the
exact token IDs for each chat prompt, the common prefix of its answer
alternatives, and their first differing token IDs. Choice NLL measures
only that token decision. Greedy generation independently checks JSON
syntax, duplicate keys, shape and values, and records truncation.

Run `reference` and `q4` on the development split before using the frozen
held-out split. The reference scores the teacher, then replaces only
layer 0 `w3` with the decoded and inverse-rotated pilot bytes. The Q4
runner checks that its tokenizer reproduces the chat IDs and verifies
ordinary generation on loopback. Both use CPU. Run the held-out commands
twice and use `compare` to verify repeated token and score equality, grade
both baselines, and calculate the paired regressions. The
[retained development driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-quality-20261129/run-chat-quality.ps1)
and [held-out driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-quality-20261129/run-chat-held-out.ps1)
record the exact assets and Windows Job limits. The
[chat quality status](STATUS.md#lfm3-layer-0-w3-chat-quality) records the
precision decision.

## Calibrate layer 0 w3 on parsing answers

Freeze the [recovery cases](../../tools/lfm3/ffn_recovery_cases.json) with
the chat quality `freeze` command. Current locks preserve authored answer
token IDs. Legacy locks still support receipt replay. Refreeze them before
a new fit. See `python -B -m tools.lfm3.ffn_w3_recovery --help` for the CPU
comparison. The fit uses rotated activation energy from development
parsing answer positions and the original layer 0 `w3` weights. It reuses the 512-wide rotation, group
size, scale search and PTQ1 encoding. Greedy generation on the entire
development split compares the retained and retuned projections.

Development admission requires strictly lower mean parsing choice loss
and preservation of every exact structured answer the retained PTQ1
projection produced. The held-out command checks every development case in
lock order, the decision and the payload digest before loading the model.
The repeat comparison checks the model identities, PTQ1 payload and Q4
server binary before accepting matching outputs.
[Retained CPU driver](D:/Compact_Evidence/candle/runs/lfm3-w3-recovery-20261129/run-recovery.ps1).

## Compare parsing orders on CPU

Use `python -B -m tools.lfm3.ffn_parsing_diagnostic freeze --help` to pin the
authored and sorted choice prefixes for the two development parsing cases.
The `reference` lane reuses the retained PTQ1 generations after checking
their prompt, payload and Job identity. It evaluates both orders for BF16
and PTQ1. The `q4` lane uses the same tokenizer IDs with the pinned official
Q4_K_M on numeric loopback. Generation grades remain independent of the
choice scores. [Retained CPU driver](D:/Compact_Evidence/candle/runs/lfm3-parsing-diagnostic-20261129/run-parsing.ps1).

## Test an explicit required-key prompt

Use `python -B -m tools.lfm3.ffn_prompt_control freeze --help` with the
[single-instruction variants](../../tools/lfm3/ffn_prompt_control_cases.json).
The freezer reproduces the original chat prompts before replacing the
selected instruction and records both answer key orders. The CPU reference
and Q4 lanes use the same strict generation grade as the earlier parsing
diagnostic. The two-case lock contains only development cases.
[Retained CPU driver](D:/Compact_Evidence/candle/runs/lfm3-prompt-control-20261129/run-prompt-control.ps1).

## Compare prompt contracts across development cases

Use `python -B -m tools.lfm3.ffn_prompt_breadth freeze --help` with the
[breadth cases](../../tools/lfm3/ffn_prompt_breadth_cases.json). The freezer
keeps the same facts, task, and expected object in each pair. It adds only
the required keys and types, and runs each arm first once per family.
Both CPU runners require eight unique, adjacent pairs with matching expected
objects, identical facts and tasks, and counterbalanced order. They grade
the entire generated answer and report missing fields, extra fields and extra
text separately. Unreadable objects have unknown field coverage.

The [qualification cases](../../tools/lfm3/ffn_prompt_qualification_cases.json)
state literal copy rules and the absent-value convention in both arms. The
[qualification CPU driver](D:/Compact_Evidence/candle/runs/lfm3-prompt-qualification-20261129/run-prompt-qualification.ps1)
records the exact paths, model pins and Job limits. Use the `required` arm
for the [qualified Windows CPU structured-JSON profile](STATUS.md#lfm3-prompt-contract-qualified-on-windows-cpu).
Put literal copy and absent-value rules in the task, then name each required
key and its type in the response instruction. Include the expected nested
key names and types when the response contains a tool call.

For a new set, use the repository freezer and CPU commands with a fresh
manifest and evidence directory. Bind the new lock to both Jobs and verify
the same digest before comparing their reports.

---
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-ffn-sensitivity | change=record the production-weight pilot and the independent GGUF comparator
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-ffn-chat-quality | change=record the frozen chat evaluation and comparison commands
