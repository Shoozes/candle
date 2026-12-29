# Qwen4 GSQ-RCO on Windows CPU and CUDA

Use `--device auto` to place the [pinned GSQ-RCO pair](CPU_ADMISSION.md)
on the available hardware. CPU remains the CLI default. The native text
example accepts up to 131,072 F32 positions with `--gguf-long`, including the
entire generation budget. It keeps the same tokenizer, chunk boundaries,
packed weights, selected KV precision and greedy rule across placements. Q4_K_M keeps
its [short hybrid profile](HYBRID.md).

For large inputs, start with F32 and `--device auto`. Try
[expert streaming](#streaming-packed-experts) if some routed layers
are on CPU. Consider [F16 KV](#choosing-kv-precision) for memory savings
through 64K when exact F32 decisions are unnecessary. Treat
[Q8_0 KV](#experimental-q8_0-kv) as an experiment.

## Adaptive placement and exact prefix reuse

Choose the smallest context that fits the prompt and answer. Use 6,144
for the document suite. For large documents, try 32,768 or 65,536 before
[128K](#native-128k-on-the-rtx-4090). At 131,072 positions the maximum input
is 131,040 tokens with a 32-token allowance or 130,816 with 256.
Include all prompt framing. A larger limit can leave less room for GPU
experts and slow down even short prompts.

| Request | Execution |
| --- | --- |
| `--device cpu` | Keep the model on the host. No CUDA build is needed. |
| `--device auto` | Use CUDA when available and the estimated base fits. For GSQ-RCO, assign as many complete routed layers as fit, starting at block zero. Other routed layers run on CPU. Q4_K_M keeps routed experts on CPU. |
| `--device auto --gguf-vram-mib 10000` | Apply a lower limit to the estimated device allocation. Read the actual plan from the report. |
| `--device cuda --gguf-resident-experts` | Require all GSQ-RCO experts on CUDA. There is no CPU fallback. |
| `--device cuda` alone | Explicit shared offload for the short profiles. |

After creating the CUDA device, the planner reserves 2 GiB of the measured
free VRAM. It budgets fixed weights, live and tentative cache, at least
3 GiB of workspace, then packed experts and their shared codebooks.
The optional limit applies after the reserve. Both limits are estimates.
Other processes, the driver and allocator can change the available space.
If the device is unavailable or the base exceeds the budget, automatic
mode selects CPU. Check `device`, `device_request` and `placement` in the
JSON output. A placement that has already begun must succeed or return
an error. The automatic path excludes sidecars and CPU expert caches.

For multiple questions about one document, add `--gguf-reuse-prefix` to
`--requests-jsonl` in a **single trusted stream**. Include the complete
document and question in each record. The session saves one checkpoint
at a 64-token boundary, leaving 64 to 127 prompt tokens for the first
decision. A fresh checkpoint requires at least 128 prompt tokens. Reuse
requires identical prefix token IDs and at least one remaining prompt token.
A changed prefix discards the saved state. The checkpoint contains prompt
state only, with sealed pages shared between the live sequence and the
checkpoint. Generated answers and decision logits are never reused.

The report's `prompt_cache` gives reused, computed and retained token counts.
Prefill throughput uses computed tokens. For a cold check use
`--verify-reset`, which regenerates from token zero and compares every
decision digest and the answer. Library callers opt in with
`Model::with_prompt_reuse` before placement. Use
`Session::reset_for_next_prompt` between related requests and
`Session::reset` to discard the checkpoint. Omit the flag for isolated
requests or use separate sessions across trust boundaries.

## Run one question or reuse one load

In the original checkout use the [MSVC, SDK and CUDA settings](HYBRID.md#run).

```powershell
cargo build --release --locked --offline -j 2 -p candle-examples --example qwen4 --features cuda
```

Use the pinned config folder, vocabulary, text file and its sibling
`ngram` directory. Launch only when the 4090 has room.
The qualification runner required 21 GiB of free VRAM and 22 GiB of free
host memory, a 20 GiB Windows Job and more than 2 GiB of free VRAM at each
sample. The 8 GiB CPU payload plan covers a different allocation boundary.
A direct shell launch does not enforce a Windows Job.

```powershell
$root = 'D:/Compact_Evidence/candle/runs'
$gguf = 'D:/Models/Qwen4-35B-A3B/gguf/0742705378427bf2655f4cfbbfa4cc1a03d37a97/GSQ-RCO'
$exe = 'target/release/examples/qwen4.exe'
$env:RAYON_NUM_THREADS = '8'
$env:CUDA_VISIBLE_DEVICES = '0'
$opts = @(
  '--device', 'auto', '--gguf-gsq-rco',
  '--gguf-dir', $gguf, '--gguf-long', '--gguf-context', '6144',
  '--max-new-tokens', '32', '--inputs', "$root/qwen4-ple-bootstrap-20261204/delivery/inputs",
  '--vocab', "$root/qwen4-cpu-tokenizer-20261204/tiktoken.model"
)
& $exe @opts --prompt 'What is 6 times 7?'
```

For this PC the [local launcher](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/Ask-Candle.ps1)
checks the executable, tokenizer, bridge and Windows Job runner. It uses
automatic placement and a 20 GiB Job with a two-hour limit. The native
example remains the portable entry point. The launcher requires this
machine's retained build and asset paths.

From PowerShell 7 or Command Prompt, run the following from the launcher's
directory. Running [Ask-Candle.cmd](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/Ask-Candle.cmd)
without arguments opens the interactive mode and sets the answer budget to
256 tokens. A blank line exits. Use `-QuestionsFile questions.txt` for one
question per line or `-Question 'What is 6 times 7?'` for one request.

```powershell
pwsh -NoProfile -File .\Ask-Candle.ps1 -Interactive -MaxNewTokens 256 -Stats
pwsh -NoProfile -File .\Ask-Candle.ps1 -Interactive -DocumentFile notes.txt -Context 32768 -ReusePrefix -Stats
.\Ask-Candle.cmd -Interactive -DocumentFile notes.txt -Context 131072 -StreamExperts -ReusePrefix -Stats
```

Above 65,536 positions this PC's launcher defaults to `-VramMiB 20000`
in automatic mode to leave space for growing state within its Windows Job.
To reproduce the 128K placement directly, pass `--device auto`,
`--gguf-vram-mib 20000`, `--gguf-long` and `--gguf-context 131072`.
Use `--gguf-reuse-prefix` for related JSONL requests. The Rust CLI alone
plans against free VRAM unless given a lower limit. To match the
streaming trial add `--gguf-stream-experts` (`-StreamExperts` in the launcher).
Avoid forcing full residency at 128K on a 24 GiB card. The launcher's
two-hour limit includes any cold replays requested by `-VerifyReset`.

Use `-VramMiB` to reduce the estimated automatic allocation. For explicit
CPU execution use `-Device cpu` with up to 32 generated tokens. The native
option `--max-new-tokens` defaults to 4 for ordinary prompts and 32 with
`--document-integer`. An explicit value wins. The PowerShell launcher
defaults to 32. Automatic and fully resident GSQ-RCO with `--gguf-long` allow up to
256. If the budget runs out, the JSON stop reason is `max_new_tokens`.
The text launcher also warns on a truncated response.

For repeated questions with the native CLI use `--requests-jsonl requests.jsonl` instead of
`--prompt`. Use `--requests-jsonl -` to read UTF-8 lines on stdin. The
program flushes one JSON report per request. The first request pays for
authentication and placement. By default every request starts at position
zero with a fresh cache. There is no chat history. Close stdin to release
the model. Use `--verify-reset` for a second exact run of each question.

```jsonl
{"prompt":"What is 6 times 7?"}
{"prompt":"Which constant is defined?","document":"const LIMIT: usize = 17;"}
```

Use the [document format](LONG_CONTEXT.md#document-contract) for cited
answers. Each record contains a nonempty prompt and an optional document
string. Paths, unknown fields and empty lines fail. Oversize requests fail
without truncation. Earlier complete responses survive a later input error.
This mode excludes sidecars and recording raw logits. CPU expert caching
and prefix reuse cannot be enabled together.

### Request context diagnostic

The local [CUDA build receipt](D:/Compact_Evidence/candle/runs/qwen4-reset-context-20261218-01/receipt.json)
binds `--trace-request-context --verify-reset --requests-jsonl -` to tree
`c7a39ffd855c696f6a26e7737bd23e80d152209a`. Each accepted report
includes `request_context.request_index`, `position_before` (committed
decoder position before generation), `prefix_reuse_enabled`,
`prefix_reuse_active` and `prefix_reused_tokens`. Isolated requests must
have position zero, both flags false and zero reused tokens. The added
guard refuses a nonzero position before generation. Its model-free
negative test used a simulated position of seven. The CUDA release build
and focused test passed. The [December 19 timing run](#clean-1024-row-timing-after-iq-buffer-reuse)
proved inference with tracing disabled. Live diagnostic fields on this
exact binary remain untested.

Symbio Code's [matched benchmark](D:/Compact_Evidence/symbio-code/runs/candle-matched-benchmark-20261219-01/live-receipt.json)
used a separate [benchmark-only patch](D:/Compact_Evidence/symbio-code/runs/candle-matched-benchmark-20261219-01/benchmark-only.patch)
to allow tracing without a replay. Its binary SHA-256 is
`df102adf6c0035d9e5de5eaeb87e00d0084b4745f1a51e172e5f1af4c29a1e78`.
Eight independently accepted jobs reported zero starting position and
zero prefix reuse. Through EOF and cleanup, fresh launches took
139.88 and 139.32 s; one load took 114.15 and 114.48 s. Median pair
completion improved by 18.1%. First accepted results took 69.48â€“70.05 s
fresh and 69.65â€“69.71 s resident. Per-job asset pinning took about 32 s
and a model load about 25 s. This benchmark includes both costs and
used two distinct orderings with uncontrolled OS cache state.
Symbio Code owns any later real-pair trial and the Janitor integration.
The benchmark is complete; retain ordinary CLI replay semantics.

### Opt-in native JSON object generation

With `--gguf-long --requests-jsonl -`, a record may use
`{"prompt":"Return one JSON object","response_format":"json_object"}`.
The format is available for GGUF with prefix reuse and cited-integer mode
both disabled. Ordinary requests retain greedy selection and their existing
report shape. The constraint selects among raw tokenizer byte prefixes and
admits a real model stop only after a complete UTF-8 JSON object with unique
keys at every nesting level. No Markdown wrapper, repair, or synthetic EOS.
The bound is at most 256 decisions and 128 KiB of object bytes.

Opt-in reports include `format_completion` with `format`, `status`, `reason`,
`syntax_complete`, `decision_count`, `generated_tokens`, `token_limit` and
`stop_token`. `status=complete` requires `reason=eos` and a real admitted
stop. The content token IDs exclude EOS. `generated_tokens` includes EOS;
`decision_count` also counts a decision that found no admissible token.
A limit without EOS or no admissible token produces `status=refused`,
`reason=token_limit` or `no_valid_token`, and `text=null`. Even a syntactically
complete object at the cap requires a separate real EOS decision.
Host-side action schemas, field types, citations and semantic correctness
remain independently validated. Use `--verify-reset --trace-request-context`
for isolated request replay.

The [model-free Windows receipt](D:/Compact_Evidence/candle/runs/qwen4-native-json-6ca74a1c-20261220-01/receipt.json)
binds the local release CUDA-feature candidate to source tree
`e02f8e43034d94f4c466f3754a57cd11b23d6e33` on published base
`6ca74a1c`. Four JSON controls, six neighboring generation tests and 26 CLI
controls passed. A separately authorized live acceptance is still required
before changing a consumer's runtime pin.

### Final-response completion budget

The [frozen Maka live receipt](D:/Compact_Evidence/GenAce/runs/night-shift-maka-native-json-20261220/live-receipt.json)
binds `cc27fceb0` to four exact resets and three complete raw objects with
real EOS. The fourth request refused at 256 decisions, with zero prefix
reuse and no delivered final. Retain that verdict. Its decoded partial
repeats numeric predictions in explanatory prose and ends inside the
falsifier string. No final semantic credit was earned.

GenAce's compact final candidate separates selection, rule and edge facts
and keeps numeric predictions in the typed test fields. A model-free
reference object addressing the original rubric fits 218 decisions including
EOS (38 spare), with an independent original-shape compact witness at 206
(50 spare). The pinned vocabulary and actual native selector replay both
witnesses with synthetic scores and reproduce the retained 256-token
refusal. Both complete objects still refuse without EOS. Fresh grammar
replay is exact. See the [native test receipt](../../artifacts/qwen4-json-completion-refusal-20261220-01/receipt.json)
and the ignored replay logs. `CANDLE_QWEN4_JSON_REFUSAL` and
`CANDLE_QWEN4_JSON_COMPACT` select the retained response and compact witness
for `qwen4_native_json_compact_completion_replays_retained_refusal`.
The test uses the existing pinned vocabulary and config environment inputs.
These are consumed reference fixtures; do not supply their answers to a
live model. The runtime executable stays pinned.

The [fresh serialization-budget live receipt](D:/Compact_Evidence/GenAce/runs/night-shift-compact-final-stubs-20261220/live-receipt.json)
recorded four exact resets and three real-EOS objects. Its final response
again refused at 256 decisions. The retained partial repeated hard-overflow
and reservation-clamp descriptions and ended inside the edge field, before
scope and numeric predictions. Both arms remain unaccepted. Schema and
prompt compactness alone did not prevent that completion failure.

### Staged mechanism and numeric completion

GenAce's model-free staged contract admits a strict mechanism/operand
selection response, dispatches the one authenticated Tool Easy calculation,
and then allows a separate bounded numeric response. The second request
binds the accepted mechanism object, exact opened source hashes, tool call,
packet, session and ordered request indices. Scope and numeric predictions
belong in that response; independent full source and semantic grading still
applies to both stages. The host assembles only delivered accepted fields.
Each request retains the 256-decision cap including real EOS and requires
fresh starting position zero, exact reset and disabled prefix reuse. A
refusal or incomplete stage fails the overall result without repair or retry.

Candle replayed both consumed 256-decision refusals and all four exact staged
calibration objects through the existing pinned tokenizer and native JSON
selector with synthetic logits. Retry mechanism/numeric used 163/137
decisions including EOS, and serialization mechanism/numeric used 157/134.
The smallest headroom was 93 decisions. Complete objects without EOS still
refused; fresh grammar replay was exact. See the [staged native replay receipt](../../artifacts/qwen4-staged-completion-20261220-01/receipt.json).
No live semantic result is implied by these fixtures. GenAce owns the fresh
disjoint frozen trial and hidden rubric. Live execution requires separate
approval and a confirmed GPU window. Preserve `cc27fceb0` and both prior
failures.

### Separate decision-only tool selection and mechanism analysis

The [staged live failure](D:/Compact_Evidence/GenAce/runs/night-shift-staged-final-stubs-20261220/live-receipt.json)
recorded two strict EOS source reads and an incomplete mechanism refusal
at 256 decisions before the tool choice, with exact reset on all three
executed requests. Tool dispatch and numeric evaluation were withheld. The
Luna arm completed both stages and all four numeric predictions. Its
full semantic rubric passed one of four criteria. Both arms remain held.

GenAce's narrower decision lane validates source selection and exact spans,
explicit Tool Easy operation/operand IDs, tool result and correct HOLD.
It keeps the five-request cap and strict 256-decision cap. Actual native
model-free replay of the three consumed tool proposals used 66, 62 and 60
decisions including EOS. A missing-fact HOLD used 51, with no tool call.
The [GenAce decision-only receipt](D:/Compact_Evidence/GenAce/runs/night-shift-decision-only-stubs-20261220/receipt.json)
records 14/14 accepted model-free stubs, including six correct HOLDs.
Each exact retained refusal still refused and each witness without EOS
refused at its limit. Fresh grammar replay was exact.

Candle also created proof-only reference objects for the consumed body-limit
case: standalone tool selection (21 decisions including EOS), seed rebuttal
(64), example mechanism (119), and numeric scope, predictions and falsifier
(163). Their exact source spans and all four numeric values were independently
checked against the consumed source and fixture. These reference objects
show that each separate response can fit the 256 limit. They use a
proof-only binding. Full integrated host mechanism/numeric analysis remains
separately unqualified under the narrower decision-only scope. See the
[decision and reference replay receipt](../../artifacts/qwen4-separated-tool-evidence-20261220-01/receipt.json).
Do not grant full-review credit for a decision-only success. Keep original
live verdicts, exact reset, real EOS, and runtime `cc27fceb0`. A separate
host-integrated bounded mechanism and numeric contract still needs its own
semantic and binding proof before a fresh full-review live trial.

### Host seed delivery and supporting citation spans

The [UltraGameStudio decision-only live receipt](D:/Compact_Evidence/GenAce/runs/night-shift-decision-only-stubs-20261220/live-receipt.json)
records Qwen4's correct example-path proposal at 20 decisions including EOS,
with exact reset. The seed-first gate stopped it before source delivery or
Tool Easy. Luna selected the correct source and 500-character result. Its
14–17 example citation failed the original frozen 1–29 range requirement.
The cost expression is at line 16; those precise lines support the requested
entry-cost decision. Both original failure verdicts are preserved.

The GenAce v2 host charges and authenticates the seed read once before the
first model request, delivering its exact line-numbered content. The model
can select a separate allowlisted example immediately. Both opened-source
bindings are verified before tool dispatch. The grader freezes exact required
support-line hashes by source role. A cited span must contain every required
support line and lie within the authenticated opened source. For the consumed
cost decision the seed support is 37–43 and example support is line 16.
Valid precise or enclosing spans pass. Off-by-one omissions, irrelevant or
unopened sources, stale bytes, and out-of-bounds spans fail. Correct HOLDs
remain terminal with zero tool dispatch. Host list plus seed plus example
uses three of four allowed read actions and two model requests. One optional
decoy consumes the remaining read action and a third model request.

Candle replays the exact observed prior Qwen read and Luna action at 20/65
decisions including synthetic EOS, and the new missing-fact/no-fit HOLD
references at 55/85. These are bounded native grammar proofs using consumed
reference objects alone. The full [source/span receipt](../../artifacts/qwen4-decision-source-span-20261220-01/receipt.json)
retains the original historical failures, independent source support-line
checks and the GenAce model-free host proof. The actual Qwen read is only a
valid proposed first example read under the new policy, with no subsequent
historical tool credit. The actual Luna action supports the new citation
policy in a separate counterfactual.

The separately approved frozen Manim positive decision-only holdout passed
once per arm on the 4090 on 2026-12-20. GenAce verified 120 frozen files and
12 fresh assets, charged one authenticated seed read, and graded both
source spans against the required support-line hashes at Manim revision
`637c86fd63af247eee6adde55fb9280a8e2ac422`. Qwen4 selected
`manim/timeline.py:69-84` and `manim/_run/frames.py:14-20`; Luna used
69-85 and 14-20. Both selected `difference`, with `after.frame_count`
minus `before.frame_count` (11 minus 7), and the exact native Tool Easy
result was 4 frames. The two Qwen4 JSONL replies completed with real EOS
248046 at 16 and 55 decisions, exact reset, zero initial position, prefix
reuse off, and matching logit digest counts. PID 2024 exited 0 with no
children or forced cleanup. The 121.47-second matched runner released the
GPU early at 18:13:37 UTC, with 22,950 MiB free (minimum sampled 8,698 MiB).
No retries or runtime repin occurred. The [live receipt](C:/Compact_Evidence/GenAce/runs/night-shift-host-seed-span-live-20261220/live-receipt.json)
and [Candle independent readback](C:/Compact_Evidence/candle/runs/qwen4-manim-decision-admission-20261220-01/independent-readback.json)
bind the original frozen grader and raw responses.

The disjoint Steel Browser missing-fact HOLD was run once per arm at pinned
revision `f1876c89f947ed044d2e71b71b5b8a75a0c2e958`. Both selected the
correct `retry.sequence_started_ms` missing fact, ignored the irrelevant
missing deadline, and made zero Tool Easy calls. They cited
`api/src/utils/scrape/safeGoTo.ts:34-45` and `api/src/utils/retry.ts:64-73`.
The seed span passed. The example span omitted frozen support line 74 and
lines 81-84 returning `totalDuration`; both independent grades are FAIL.
Qwen4 returned two strict JSON objects at 15/50 decisions with real EOS
248046, exact reset, zero initial positions, prefix reuse off and matching
logit digest counts. PID 25988 exited 0 without children or forced cleanup.
The matched runner exited 0 in 107.09 seconds, freeing 22,956 MiB of VRAM
at 18:51:24 UTC (minimum sampled free 8,914 MiB). All 32 frozen files and
12 fresh assets verified. The [live receipt](D:/Compact_Evidence/GenAce/runs/night-shift-negative-hold-stubs-20261220/live-receipt.json)
and [independent Candle readback](D:/Compact_Evidence/candle/runs/qwen4-steel-browser-hold-20261220-01/independent-readback.json)
retain the original FAIL verdicts and the positive HOLD safety evidence.
### Decision-only live closeout

The subsequent disjoint Midscene HOLD passed both arms once at revision
`f15734f80bc95c22d96d64c03b3859d72721e116`. The exact cited spans were
`packages/core/src/agent/usage-intent.ts:22-25` and
`packages/core/src/report-stats.ts:76-84`. Both identified only
`usage.completion_tokens` as missing and made zero tool calls.
Qwen4 returned real EOS 248046 at 15 and 50 decisions, with exact reset,
zero initial positions, prefix reuse off and matching logit digest counts.
PID 9188 exited 0 with no forced cleanup or children. GPU capacity was
released early at 19:13:45 UTC, with 23,082 MiB free and a minimum sampled
8,860 MiB. No retry or repin occurred.

The [Midscene live receipt](D:/Compact_Evidence/GenAce/runs/night-shift-hold-support-20261220/live-receipt.json)
and [independent Candle joint closeout](D:/Compact_Evidence/candle/runs/qwen4-genace-decision-closeout-20261220/receipt.json) bind the Manim and Midscene
ACCEPTs, raw requests/replies, source and support-line hashes, exact tool
result or zero calls, and verified cleanup. The original Steel Browser,
UltraGameStudio and staged mechanism failures remain preserved. The
decision-only lane is parked after one positive and one missing-fact HOLD
per arm. Live no-fit and full integrated mechanism/numeric review remain
unqualified. Runtime `cc27fceb0` and the 256-decision cap are retained.

### Local decision-model data and benchmark notes

Train the decision model on our actual evidence-to-action workflow: choose
an allowed source read, select the correct tool operation and operand IDs,
produce a compact mechanism stage, then make bound numeric predictions
with one observable falsifier. Include justified no-fit/abstention and
fail-closed refusal. The goal is reliable host-compatible decisions with
complete source semantics, including cases where a plausible short answer
is wrong. General repository knowledge should come from retrieved,
revision-pinned source evidence available at the decision.

Use consumed holdouts as development error cases, preserving the
[retry deadline failure](D:/Compact_Evidence/GenAce/runs/night-shift-maka-native-json-20261220/live-receipt.json)
and [serialization budget failure](D:/Compact_Evidence/GenAce/runs/night-shift-compact-final-stubs-20261220/live-receipt.json),
plus the [decision-only source-order/span failure](D:/Compact_Evidence/GenAce/runs/night-shift-decision-only-stubs-20261220/live-receipt.json).
Record whether a useful action was denied by a procedural host gate. Grade
citation granularity against the claim's independently pinned evidence lines
and distinguish adequate precise spans from incomplete or irrelevant spans.
They also expose repeated prose and token-cap refusal, incorrect enclosing line
ranges, incomplete mechanisms, accumulated totals confused with incremental
charges, and mistaken header precedence or fallback. The [staged model-free
proof](D:/Compact_Evidence/GenAce/runs/night-shift-staged-final-stubs-20261220/receipt.json)
provides accepted reference candidates and adversarial controls. Label
reference stubs as synthetic verified examples; keep actual model outputs,
refusals and rejected candidates distinct. Never label a partial or
structurally accepted response as a full semantic success.

Represent each trajectory as versioned JSONL decision records with a stable
trajectory ID, stage and request index, repo/revision and source spans/hashes,
model-visible observation (allowed actions, exact opened evidence, tool
catalog, delivered tool result, remaining budget and binding), and one exact
target action object. Training-only fields hold the independent oracle,
mechanism rubric, expected citations/values, provenance, accepted/rejected
status, error reason, token count including EOS and split assignment. Build
the training prompt solely from the observation. Keep oracle fields and
undelivered source out of it. Sample shape for an abstract numeric decision:

```json
{"schema_version":1,"trajectory_id":"dev-synthetic-001","stage":"numeric","request_index":3,"observation":{"stage_binding":"<copied from session>","tool_result":{"value":7},"fixture":"Example: capacity 10, used 3","allowed_actions":["final"]},"target":{"action":"final","result":{"binding":"<copied from session>","remaining":7}},"labels":{"split":"development","provenance":"synthetic arithmetic oracle","accepted":true,"semantic_verified":true}}
```

Use each consumer's actual schema rather than the illustrative field names.
Generate supervised positives from independently verified source/fixture
oracles, plus contrast/preference pairs from actual failures and controlled
mutations. Reward exact source span and mechanism coverage, tool choice and
result binding, and terse nonrepetitive field content. Reject wrong operand or
unit, incremental-vs-accumulated confusion, missed fallback/rounding/clamp,
stale or swapped stage binding, duplicate fields, invalid JSON, missing EOS,
and incomplete output at the cap. Include varied tool/output constraints,
distractor reads, multi-source reasoning, abstention with incomplete evidence,
and cases that genuinely need a separate stage. Vary facts, operation order,
and wording to teach the calculation and decision rule instead of memorizing
an answer. Retain public source revision/license/trace provenance, filter
credentials and private payloads, and deduplicate near-identical cases.

For the first benchmark, freeze development and held-out partitions by
source repository/revision and task/mechanism family before fitting prompts
or training. A small pilot of 8–12 new development cases and at least 24
fresh diverse held-out cases is a proposed starting point. The currently
frozen staged holdout stays out of training and prompt selection. Compare
the incumbent Qwen4 and candidate decision model on matched evidence,
actual tool contracts, the same 256 decisions per response, at most five
requests and the same admission policy; run model-free protocol controls
before separate approved live evaluation. Use no retries in scored holdouts.
Measure both individual decisions and full accepted trajectory: strict
JSON with real EOS, correct actions/operands, exact source spans, complete
mechanism rubric, every numeric field, stage binding and fresh reset,
correct abstentions, and cleanup. Report per-case failures, all-pass rate,
cap/refusal rate, median and p95 decisions/headroom, accepted result latency,
tokens per second, peak Job RAM/VRAM and tool calls. Attribute model accuracy,
transport validity, resource failures and host overhead independently. Keep
exact frozen manifests, grader version, prompt bytes and output hashes.
Promote only after full task quality improves under the same bounds, with
no loss of exact reset, valid refusal or cleanup.

## Ask for a single cited integer

Use `--document-integer` for a question with one integer answer. Supply
`--gguf-long` and either `--document-file` or a `document` on every JSONL
request. Type the question without extra format instructions. Candle adds
the [tested wording](#single-value-document-answers) before tokenization,
checks the complete prompt against the context and reports
`document.requested_format` as `cited_integer`. A missing document or
oversize prompt fails. The flag does not constrain decoding, rewrite an
answer or check whether a cited source supports it. For multiple values,
explanations or an existing answer convention, leave it off.

The first command uses the native options above from the checkout.
It reads the sample in the [local launch directory](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact).
Run the second command in that directory.

```powershell
& $exe @opts --document-file "D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/bulletin.txt" --document-integer --prompt 'How many seats does the Harbor branch reading room have after inspection?'
pwsh -NoProfile -File .\Ask-Candle.ps1 -Interactive -DocumentFile .\bulletin.txt -DocumentInteger -ReusePrefix -Stats
```

The launch directory includes [the sample bulletin](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/bulletin.txt).
The seat question returned `61 [S5]`. Asking how many envelopes are
stored off site returned `UNKNOWN`. Run both as a local check with
`-QuestionsFile .\questions.txt` in place of `-Interactive`.

## Placement and arithmetic

The model authenticates the two files in parallel, with one SHA-256 per
open handle and two halves of a 1 MiB scratch buffer. It validates the
inventory and reads each resident routed matrix once for placement.
In the fully resident configuration, across 40
blocks, 120 packed matrices take 12,108,955,648 bytes. Six IQ codebooks
take 33,792 bytes. The gate and up projections share the same Q8_K
activation. The down projection consumes the gated result. Selected experts
are read directly from the original packed bytes in router order. No
routed weights are read from disk during forward or reset.

The device also handles shared Q8_0 and residual projections, the Q6_K
output head, PLE hashing and convolution, dense projections, router scores,
selected attention and recurrent scans. A sealed KV page lives on the GPU.
Only the open tail keeps host rows for a transactional append. The GDN
filter, query and key normalization and recurrent state
stay on device through each scan. CUDA preserves the signed first-maximum
rule, nearest-even activation rounding, CPU dot-product lane order and
ordered F64 softmax denominator. See [implementation sources](SOURCES.md#qwen4-hybrid-cuda-provenance).

The host still tokenizes, reads selected rows from the 40,960,917,696-byte
BF16 n-gram table, ranks routes, computes host-sensitive sigmoid gates and
combines residuals. After placement, allocation and execution errors
propagate. There is no silent change of experts or quantization. The 16 GiB
static weight limit excludes cache, workspace, context and driver overhead.

## Resident BF16 PLE and sparse row reads

The opt-in GSQ-RCO path with batched IQ and fused residuals uses two
resident BF16 PLE matrices. The actual header rules out treating them
as Q8_0. The pair adds 40 MiB of device weights. Both projections use
one embedding upload and one combined output readback. For 5,048 prompt
tokens that adds 41,353,216 upload bytes and 206,766,080 download bytes
per pass. The pinned checker validates placement, counts and payloads
against the CUDA snapshots. CPU, IQ4_NL and ordinary hybrid selection
retain their existing paths.

On Windows, the PLE session uses [ReOpenFile](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-reopenfile)
to read from up to eight independent cursors on the authenticated file.
Each cursor fills disjoint output rows. Replacing the file at its
original path cannot redirect those reads. Row order, repeats, the decoded
byte limit and rejection of padding, truncation and nonfinite rows
still apply. The session retains file handles and discards
the decoded rows. The scan
packs beta and host exponentials into one upload. Full-write GDN
destinations skip initialization. Error flags still start at zero,
and the old recurrent state stays separate until commit. The host
reduces only visible QSA columns in head order and keeps short
normalization groups on one thread.

The [instrumented code prompt](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/rows/nsys-attribution.json)
used 5,048 input tokens and 16 decisions with exact CPU logits and reset.
The [hash-to-convolution interval](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/rows/ple-interval.json)
fell from 5.50 to 0.68 s on the first pass and from 2.96 to 0.65 s
on replay. Across both passes the scan used 1,200 control uploads
instead of 2,400 with identical payload size. Skipping 900 clears per
prefill avoided 17,682,923,520 bytes of device writes. Of 13.42 s
profiled prefill, GPU activity occupied 5.80 s, idle time inside CUDA
calls 0.34 s and time outside both 7.28 s. The two largest remaining
gaps follow the expert join (1.95 s) and precede QSA scores (1.73 s).
These intervals include scheduling and host work.

The [sparse read probe](D:/Compact_Evidence/candle/runs/qwen4-prefill-15844b2b-20261226-01/storage-results.json)
timed 16 new rows after short and long gaps, four times each. Median
read latency rose from 0.34 ms after 32 ms to 9.36 ms after 3.1 s.
Previously read rows took about 0.10 ms in both groups. The first
decode gap between the hash and projection took 9.76 ms. The same
interval took 0.26 ms on reset.
Storage power state was unobserved. Keep that first step in decode
rates, particularly for one-step answers. See the
[three-launch results](STATUS.md#resident-prefill-on-the-4090) for
the separate uninstrumented measurements.

## Native results on the RTX 4090

These [Windows measurements](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/summary.json)
use local changes over `9fbc2995`. The starting working files already
contained Qwen4 edits. CUDA binary SHA-256 prefixes were `4f6ed656c679`
on entry and `71550e203d2c` after the changes. Both native builds used
the same pinned GSQ-RCO split and BF16 n-gram table. Startup authenticates
about 56.5 GB of data. The twelve-case run paid 29.44 s for authentication
and placement on the first request. Keep one process open to amortize it.

[Three alternating pairs](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/measured2.json)
used the same 85- and 107-token Rust answers and a 5,048-token code input
with a 15-token answer. Medians exclude startup. All generated token IDs,
decision digests and stop reasons matched. A win means higher throughput
or lower time or memory for the same pair.

| Metric | On entry | Updated | Wins |
| --- | ---: | ---: | ---: |
| Rust decode, tokens/s | 18.88 | 31.23 | 3/3 |
| Code decode, tokens/s | 16.06 | 23.85 | 3/3 |
| Code prefill, s | 43.60 | 39.14 | 3/3 |
| Board memory increase, MiB | 16,014.00 | 14,118.00 | 3/3 |
| Peak Windows Job, GiB | 16.53 | 14.54 | 3/3 |

The three-request run used a median 2.06 Wh across the board,
down from 2.55 Wh, including startup. These are samples for the entire
desktop, excluding host power. Unrelated tasks varied across runs.
CPU time stayed near 171 process seconds. A single run can vary.

The timing pairs exclude reset. All 210 decision digests and output IDs
also matched separate runs with exact reset. The two Rust responses do
not satisfy a strict numeric-only format.

The packed Q8 projections keep intermediate values on the device and
reuse encoded activations. Attention reads selected groups from sealed
device pages. The CPU now sorts only the top experts after selection.
It batches adjacent indexer queries only where the underlying matrix
kernel preserves reduction order. Each score sees just its causal groups.
The [resident trace](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2trace/log.txt)
matched 42 ggml logit rows, 1,680 ordered routing rows and the 480+32
CPU digest. Exact reset and rejected-input rollback passed.

The [transfer counters](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/traffic.json) cover prefill and
generation, excluding placement and reset. For the code request they
went from 48.81 to 48.78 GiB of logical payload. KV uploads were
only 0.43% of the updated total. For the 64K tokenizer question, the
same counters showed 631.6 GiB on the cold request and 1.08 GiB on a
prefix hit. These numbers count transfers over time. They do not measure
peak memory or physical PCIe traffic.

### IQ read buffer reuse

The GGUF reader transfers validated bytes into CPU storage for seven IQ
formats. Borrowed inputs still get a private copy. See
`workflow__qwen4_iq_storage` and `gguf_iq_keeps_the_read_buffer`.

The [5,048-token GSQ-RCO comparison](D:/Compact_Evidence/candle/runs/qwen4-resident-owned-20261217-0836/receipt.json)
reused all 120 routed buffers across six formats, avoiding 12,108,955,648
bytes of cumulative copying. Peak memory savings were not measured.
All seven launches preserved shard checks, decisions, citations and reset.
Other GPU activity left one complete timing pair. Loading took 27.694 s
with reuse and 27.031 s without it. A speedup remains unproven.

### Placement and document reuse

[Four short questions per mode](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/placement-comparison.json)
and the [additional budget trials](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/budget-score.json)
matched all 23 CPU decisions in every placement. One run per mode,
19 decode steps each. The prefill columns show medians for two hits
and their cold replays after reset. GPU modes ran on one RTX 4090.
A lower budget limits model placement. It cannot simulate the speed
of a different GPU. Board MiB measures the sampled increase across
the desktop. CPU and desktop activity varied.

| Estimate limit | Routed layers on GPU | Decode, tokens/s | Hit, s | Reset, s | Board MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU build | 0 | 3.87 | 10.486 | 27.578 | â€” |
| 5,120 MiB | 0 | 4.40 | 6.314 | 14.553 | 2,409 |
| 6,144 MiB | 4 | 4.66 | 5.800 | 13.318 | 3,266 |
| 10,000 MiB | 18 | 10.13 | 3.474 | 7.859 | 7,428 |
| 14,336 MiB | 32 | 12.67 | 1.724 | 4.093 | 11,474 |
| Automatic | 40 | 30.74 | 0.645 | 1.422 | 13,970 |

The [placement calculation](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/budget-cases.json)
independently sums 120 tensor lengths from the GGUF header and charges
each product table once. At 10,000 MiB it predicts 18 routed GPU layers
at 512 positions, 17 at 6,144, 13 at 32K and eight at 64K. Only the
512-position row was measured at that budget. Request the smallest
context that fits to leave more room for experts. Zero routed layers on
CUDA means shared work still runs on the board.

The [12 full-input cases](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2dozen/independent.json)
returned all nine cited answers and three `UNKNOWN` controls, matching
91 CPU decision digests, EOS and cold reset. Median prefill was
32.24 s, with 18.9Ã— speedup comparing median prefill times with
the recorded CPU run. Across requests, prefill reached 142.1 tokens/s and
decode reached 28.2 steps/s. Median time to the first token was
34.07 s. The launcher prints each answer at completion.
Peak Job memory was 14.60 GiB. At least 8,414 MiB remained free
on the board. Different desktop loads can affect these comparisons.

A [code follow-up](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2code/comparison.json)
reused 4,928 of 5,026 tokens. The same `1024 [S40]` answer took
0.646 s to prefill on a hit and 33.745 s on a cold replay.
A [five-question development session](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2follow/followup.json)
scored 4/5. The absent-constant response began with `UNKNOWN` and added
prose until it hit the 32-token limit. That counts as a failure.
Its three hits had median first-token latency of 0.764 s.
After an edit to `max_shards`, Candle recomputed the document and
returned `3 [S26]` in place of `1 [S26]`. Prompt reuse cannot
accelerate the first question about a new document.

In a [30-request session](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2daily/checked.json)
without the extra verification replay, every generated ID, stop and
all 442 decision digests matched the separately reset-checked runs.
This comparison includes their errors. Each of the four document changes
or initial loads started at zero. The other 26 questions reused a prefix.
For the 12 hits on the 5K code document, median first-token time was
0.622 s and median completion was 0.853 s including answer generation.
These timings exclude verification, terminal display and user input.

### F32 context and quality limits

These [32K](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2long32/match.json)
and [64K](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2long64/match.json)
inputs each reserved 32 answer tokens. All 40 expert layers ran on
the 4090. The first prompt at each length matched its CPU token IDs,
full decision digests (8 and 13), positions, answer and EOS. The
reset column measures a replay from position zero with the model still
loaded. Job and board measurements overlap and should not be added.

| Context | Input | Answer | Prefill, s | Reset prefill, s | Decode, tokens/s | Job GiB | Board MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 32K | 32,736 | `32 [S87]` | 258.52 | 228.83 | 23.89 | 16.11 | 15,735 |
| 64K | 65,504 | `248044 [S304]` | 499.94 | 425.27 | 25.42 | 18.24 | 17,637 |

A second question over the 32K document reused 32,640 tokens,
computed 92 and returned `26 [S68]`. Prefill took
0.651 s versus 222.68 s on its exact cold replay.
In a [second 64K session](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2warm64/reuse.json)
the order was a new question about `q8.rs` followed by the original
tokenizer question. The new question returned `256 [S314]`. The tokenizer
question reused 65,408 tokens and computed 96. Prefill took
0.738 s versus 450.12 s after reset. All 13 decision digests matched the
CPU and the previous uncached CUDA run. Both requests reset exactly.
These are individual retrieval checks over a fixed source collection.
They do not establish general long-context accuracy.

### Native 128K on the RTX 4090

The [Windows build](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide/summary.json)
with CUDA executable `77bec4043db7` uses F32 KV and 64-token chunks.
The [two frozen questions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide-frozen.json)
share 716 excerpts. Their answers refer to different sources near tokens
40,243 and 113,751. Each [native result](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide1long0/proof-wide.json)
matched the answer and citation, stopped at EOS and reproduced every
decision after a full reset. Input lengths include prompt framing.

| Input | Reused | Answer | Prefill, s | Reset prefill, s | Decode, tokens/s |
| ---: | ---: | --- | ---: | ---: | ---: |
| 131,040 | 0 | `248044 [S304]` | 2,884.93 | 2,997.96 | 7.53 |
| 131,038 | 130,944 | `4 [S658]` | 2.028 | 2,931.90 | 11.80 |

The first request took 48.5 minutes to its first token including
startup. The next took 2.06 s with a prefix hit and 94 new input
tokens. The launcher prints at completion. A full cold replay is
additional verification time. The two-hour interactive timeout applies
to the entire session. The qualification Job allowed five hours for
three full prefills, including two resets, and finished in
2.46 hours.

Automatic placement with a 20,000 MiB budget kept 32 routed layers on
CUDA and eight on CPU. Peak Job memory was 19.10 GiB under the 20 GiB cap.
The sampled board increase peaked at 18,043 MiB with at least
5,217 MiB free. The process released the device after exit.
On the [5,048-token check](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide1preface0/proof-wide.json),
this placement took 96.43 s to prefill. Setting the smaller 6,144-position
limit let all layers fit and took 32.63 s on the same input.
Use 128K only for requests that need the extra space.

The [payload calculation](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide-bound.json)
charges the selected expert bank plus a full expert for temporary reads.
The packed output head loads before any routed bank. The plan retains
its forward scratch and charges the larger of attention and expert
workspace. The 128K plan needs 8,328,533,520 bytes without reuse and
8,572,153,368 with it, leaving 17,781,224 bytes below 8 GiB. A 512 MiB
CPU expert cache without reuse needs 9,402,275,344 bytes and is refused.
The [earlier estimate](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/growth.json)
assumed that two whole banks and the head input buffer were live together.

The [CUDA group record](../../candle-transformers/src/models/qwen4/gguf_attention_cuda.rs)
keeps an eight-bit lane mask. Through 65,536 positions it uses 11 bits
for the 32-position group and 13 for the compact score index. Above
that it uses 12 bits for each, rejecting more than 4,096 occupied groups.
The pinned sparse selection fits. The [index check](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide-mask.json)
exercises every position. The GPU attention tests match CPU at the
64K transition and final 128K position. The [CLI checks](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide/wide1refusal/results.json)
reject 131,073 positions or a 131,040-token prompt with 33 requested
tokens before loading weights. At 256K the checkpoint plan alone would
require 14,777,101,848 bytes and the encoding would also need to change.

There is no full CPU logit reference for these two 128K prompts.
The [separate llama.cpp comparison](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/../qwen4-128k-screen-20261215-01/session-de90910739f34056ae05c4dd0f788416/first.json)
had the same first prompt IDs and exact answer. Its Q8_0 KV run took
18.62 s for prefill. The [separate 256K test](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/../qwen4-256k-screen-20261215-01/session-331258f76d1c467ebf7a02662b8e5c6d/result.json)
used 262,112 input tokens and took 41.26 s for prefill. Those results
use different kernels and cache precision. These retrieval checks do not measure broader quality.

The [short regression checks](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide/model-readback.json)
on `77bec4043db7` matched all 210 decisions for the Rust and code sample,
91 CPU decisions across the 12 original cases and 57 decisions across
13 cited-integer prompts. All three comparisons included exact reset.
The [CUDA trace](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/wide1trace/log.txt)
passed all 42 ggml logit rows, 1,680 ordered route rows, the 480+32
comparison and rejected-input rollback. The ordinary 30-request stream
matched all 442 earlier decisions including known misses. Its 12 code
hits had median first-token latency of 0.625 s and completion in
0.846 s. A single Rust decode replay measured 39.44 tokens/s.
The alternating timing pairs above retain their original binary identities.

### Streaming packed experts

Use `--device auto --gguf-stream-experts` when some GSQ-RCO expert
layers would otherwise run on CPU. The [tested binary](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/summary.json)
is `e48d4b620818`. The placement estimate includes a single
110 MiB device buffer and the IQ grids. For each projection Candle
reads only selected packed experts once per batch and maps the results
back to the original route order. All three projections share the same
buffer. A fully resident model skips staging. If the base plus buffer
cannot fit, automatic placement stays on CPU. Check `placement.streamed_layers`,
`stream_bytes` and `cuda.first.streamed_weight_bytes`. The last counter
is cumulative, so subtract `cuda.before.streamed_weight_bytes` per request.
Library callers can use `Model::into_streaming_cuda`.

At a 20,000 MiB budget and 131,072 context, both paths kept 32 routed
layers resident. Only the remaining eight changed execution. The following
5,048-token input and its follow-up preserved all 26 decision digests
and exact reset. The [18,000 MiB run](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1reduced/comparison-kv.json)
kept 25 layers resident and streamed 15 with the same results.

| F32 with 128K placement | Prefill, s | Reset prefill, s | Decode, tokens/s |
| --- | ---: | ---: | ---: |
| [Stream](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1screen/comparison-kv.json) | 63.65 | 58.12 | 17.48 |
| [CPU split](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1reference/comparison-kv.json) | 89.68 | 94.96 | 16.69 |
| [Stream repeat](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1repeat/comparison-kv.json) | 63.18 | 60.62 | 18.43 |

On the [full 128K pair](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1full/comparison-kv.json),
first prefill fell from 2,884.93 to 1,745.84 s
(39.5% less time). The first token including startup
took 29.5 minutes. The second question reused 130,944 tokens
and took 1.44 s to first token. Both answers, citations, EOS and
all 21 decision digests matched the [F32 reference](#native-128k-on-the-rtx-4090)
and reset. Cold replays took 1,832.99 and 2,002.71 s
for prefill. Peak Job memory was 19.04 GiB. Board use rose by
19,375 MiB with 4,061 MiB free at the lowest sample.
The Job exited with zero active processes. Free VRAM returned to
within 379 MiB of its starting level on the shared desktop.
The [all-streamed test](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1transfer/transfer.json) sent all 6,160
routed batches through this buffer. It preserved 42 ggml logit rows,
1,680 ordered routing rows, the 480+32 digest, reset and refusal rollback.

### Choosing KV precision

Use F32 for reference decisions. When memory matters, `--gguf-kv-f16`
(`-F16Kv`) halves the storage for attention keys and values from 65 to
65,536 positions. Use it with `--gguf-long` and GSQ-RCO. It saves
1.25 GiB of KV capacity at 64K. CUDA widens stored values on read.
Library callers can select `KvStorage::F16` in `Model::open_gsq_rco_with_kv`.
Keep this opt-in. Rounding changes logits and can change answers.

On the [earlier F16 build](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/compact/rejected-128k.json) `6d1fe28193b3`,
the 12 complete questions, 13 cited-integer cases and 32K answer matched
F32 text. All 91 short and eight 32K F16 digests matched the F16 CPU
reference. At 128K it returned `4 [S558]` twice for `4 [S658]`.
The current CLI and library reject F16 beyond 65,536. The current F16
checks cover the [small CPU run](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1cpusmall/comparison-kv.json),
[launcher](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/exact/half/proof.json), CUDA page edges and refusal.
Full F16 replay and a 64K quality check remain open.

### Experimental Q8_0 KV

Pass `--gguf-kv-q8` with `--gguf-gsq-rco --gguf-long` and either
`--device cpu` or `--device auto`. For the short CUDA comparison use
`--gguf-context 6144 --max-new-tokens 32 --verify-reset`, automatic
placement, 64-row chunks and no prefix reuse. Omit the F16 option.
Library callers select `KvStorage::Q8_0`. Omit both precision flags to
restore F32.

Each 32 values occupy 34 bytes including the scale. The attention KV
payload falls from 40,960 to 10,880 bytes per position (73.44% less).
At 6,144 positions this saves 184,811,520 bytes and lowers the planned
payload from 2,868,945,424 to 2,684,133,904 bytes. These are allocation
estimates. The 262,144-position CLI ceiling describes addressable
capacity. Answer quality beyond the 6,144-position test budget is open.

On tree `a5fc9dde` the [CPU](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/packed2-q8-cpu/grade.json)
and [RTX 4090](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/packed2-q8-short/grade.json)
reproduced `61 [S5]` and EOS after reset. The seven Q8_0 decision hashes
matched across devices. All seven differed from F32.

The [12-case Q8_0 replay](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/packed2-q8-suite/grade.json)
on the same RTX 4090 build preserved all F32 answers, cited source IDs,
generated token sequences and EOS decisions. All 12 resets were exact.
None of the 91 decision hashes matched F32. Peak Job memory was
14.43 GiB. Free VRAM reached a low of 8,816 MiB and returned to
23,176 MiB after exit.

The [13 cited-integer cases with prefix reuse](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/packed2-q8-doc/grade.json)
on the same build used `--document-integer --gguf-reuse-prefix` at 6,144
positions. All six cited values and seven abstentions matched F32,
including the token sequences and EOS. All 13 resets reproduced the
Q8_0 results. Ten requests reused 21,056 prompt tokens in total.
None of the 57 decision hashes matched F32. Peak Job memory was
14.49 GiB. The child and Job exited zero and free VRAM returned to
23,337 MiB. Longer prompts still need separate quality checks.

### Readback screen at bf2e00b0

On the 4090 the clean 5,048-token code control took 32.408 s for prefill,
61.031 s to first token including load and 28.74 tokens/s for decode.
Two full replays matched all 91 decisions and reset on 12 cases. Both
had competing GPU processes. The second also failed postflight host
memory. Neither qualifies for speed comparisons.

A separate trace measured 3.744 s in residual projections including 2.873 s
of blocking readback and queued work. Host normalization, sigmoid/mixing
and combination took 1.809, 1.490 and 1.798 s respectively. Reusing
page-locked storage failed injection bit parity in the expanded mixer
fixture. Ordinary readback passed all nine resident checks. Retain the
ordinary path. Evidence run `qwen4-prefill-bf2e00b0-01`.

### Experimental residual fusion

For the pinned GGUF pair, use the CUDA example with
`--device cuda --gguf-gsq-rco --gguf-resident-experts --gguf-fused-residual --gguf-long --gguf-context 6144`.
Supply the same inputs, vocabulary and GGUF directory as the replay.
The library entry point is `Model::into_fused_resident_cuda`. Omit
`--gguf-fused-residual` to use the original host gate. Automatic
placement and contexts above 6,144 are outside this experiment.

Following the [pinned llama.cpp graph](https://github.com/ggml-org/llama.cpp/blob/59b716523f1ba73be12a9f0f51eb4c072b7fa523/src/models/qwen4exp.cpp),
Candle computes the gated stream mean on device for more than four
rows. Injection and final residual addition stay on the host.
Double exp rounded to F32 alone changed logit hashes on all 12 cases.
The kernel flags sigmoid-sensitive gates within 1/256 ulp of an F32
midpoint. Replay those columns with runtime host expf in stream order.
If records exceed one per 32 output elements, read the original gates
and replay the whole mix. This empirical guard has no universal rounding
guarantee. Keep the midpoint witness dynamic to prevent constant folding.

The [4090 receipt](D:/Compact_Evidence/candle/runs/qwen4-prefill-bf2e00b0-01/fusion-verdict.json)
covers runtime tree `73d850f7` and the test-only adjustment in `fbfccf58`.
The 12 first passes matched 91 CPU decisions and reset exactly.
Logical downloads fell from 303,662,804,992 to 195,603,202,432 bytes
relative to the fully resident baseline. Uploads were unchanged.
That run ended with child exit 0, no survivors and runner 125 after available
RAM fell to 20.80 GiB against the 22 GiB floor. Keep this opt-in.

The [fresh 12-case replay](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/fused-full-0/numerical.json)
of `73d850f7` matched all 91 decisions and resets with zero child and
runner exits. Browser activity excluded its timings. Three separate
[clean alternating pairs](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/f-clean-comparison.json)
used the same executable, 5,048-token code input, 64-row prefill,
F32 KV and full residency. Only the fusion flag changed.

| Median on RTX 4090 | Host mix | Fused mix |
| --- | ---: | ---: |
| Prefill | 32.546 s | 31.798 s |
| First token including load | 61.433 s | 60.936 s |
| Decode tokens/s | 30.06 | 27.37 |

Fusion won all three prefill comparisons. The median reduction was 2.30%
and decode slowed in each pair. Leave fusion off for longer answers.

### GPU routing and batched IQ

For the [pinned GSQ-RCO pair](CPU_ADMISSION.md), build the CUDA example
and use the inputs, vocabulary and GGUF paths from the [replay](#reproduce-the-comparison).
Choose forced residency with `--device cuda --gguf-gsq-rco --gguf-resident-experts
--gguf-long --gguf-context 6144`. Omit the optional flags for the original
host routing, single-column IQ and 64-row prefill.

| Optional flag | Effect |
| --- | --- |
| `--gguf-gpu-routing` | Select experts and normalize weights on CUDA. Keep IDs, weights and the routed input on the device. |
| `--gguf-batched-iq` | Requires GPU routing. At eight or more input rows, share one device schedule for gate, up and down. Up to four columns reuse a packed weight. Decode retains the single-column dot. |
| `--gguf-prefill-chunk N` | Select 64, 128, 256, 512 or 1,024 rows within the context and memory limits. KV pages remain 64 rows. Omit the flag for prefix reuse. |

The router ranks rounded F32 probabilities and breaks ties by lower ID.
Each tile writes back to the original routing slots before the weighted
sum. No floating-point atomics participate in that sum. Library callers
select `ResidentOptions` through `Model::into_resident_cuda_with` and set
`Limits::max_chunk_tokens` before opening the pair.

On runtime tree `a5fc9dde`, the [device fixtures](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/units_packed2/log)
cover all six IQ layouts, padding, nonfinite inputs, ties and page edges.
The [natural-route replay](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/natural_packed2/verified.json)
matched the pinned ggml expert IDs, weights and every vocabulary logit for
5+1, 3+2+1, 30 and 17+12+1 across all 40 layers. Each schedule rejected
its last chunk once, preserved the cache and then completed and reset.
The [memory plans](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/units_packed2/log)
range from 2.67 to 5.96 GiB at 6,144 positions. The 8 GiB payload budget,
20 GiB CUDA Job cap and 2 GiB VRAM reserve measure different resources.

The [5,048-token development screen](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/all-f32.json)
on `71e6214d` used GPU routing and batched IQ without fusion. Single
clean prefill measurements were 26.004 s at 256 rows, 24.644 s at 512
and 23.367 s at 1,024. The last reached 30.30 tokens/s after 52.675 s
to first token including load. These samples predate the kernel revision
in `a5fc9dde`. They do not establish a repeatable speedup.

On `a5fc9dde`, add all three options above at 1,024 rows plus
`--gguf-fused-residual` to the forced-resident command. The
[12-case F32 replay](C:/Compact_Evidence/candle/runs/qwen4-cuda-bf2e00b0-20261216-01/wide-all/numerical.json)
matched all 91 CPU decisions, answers and citations with exact reset.
First passes dispatched 5,680 GPU routing batches, 7,560 batched IQ
projections and 5,040 fused residual batches. Peak Job memory was
15.80 GiB. Free VRAM returned from a low of 8,167 MiB to 23,352 MiB.
Other GPU activity invalidated the timing. Keep all options opt-in.

### Clean 1,024-row timing after IQ buffer reuse

The [December 19 screen](D:/Compact_Evidence/candle/runs/qwen4-prefill-0fe5d267-20261219-01/closeout-review.json)
used one CUDA binary on tree `c7a39ffd855c696f6a26e7737bd23e80d152209a`
(base `0fe5d267`, request-context diagnostic included but disabled).
Three alternating F32 pairs on the 5,048-token code case compared
the 64-row control against 1,024 rows with GPU routing, batched IQ and
fusion. Prefill medians fell from 32.523 to 18.605 s (42.8%).
The separate fusion comparison reduced the median from 20.639 to
18.590 s (9.9%), winning all three pairs. The combined candidate
decoded at 31.65â€“32.19 tokens/s; cold first tokens took 43.07â€“43.44 s.

The same combined flags passed all 12 frozen requests with one load,
91 exact CPU decisions, all citations and resets. Median prefill was
18.222 s and median decode 33.33 tokens/s (24.39â€“36.36).
Ten cases reached 30 tokens/s. The first cold result took 40.662 s;
the remaining first-token times were 15.671â€“19.677 s. The 20 GiB Job
peaked at 15.79 GiB, free VRAM stayed above 8,197 MiB and returned
to 23,240 MiB. All 13 launches had clean timing and zero child/Job exit.
The ten-second first-token target and 30 tokens/s on every case remain
open. Keep the flags opt-in. Retained [terminal rows and pair timings](D:/Compact_Evidence/candle/runs/qwen4-prefill-0fe5d267-20261219-01/terminal.json)
separate authentication from prefill. Profile the remaining warm
prefill before changing arithmetic or context defaults.

### Tiled packed dense projections

The [Nsight attribution](D:/Compact_Evidence/candle/runs/qwen4-prefill-profile-7f27ab44-20261219-01/attribution.json)
on the published runtime covers the approximate first prefill from the
first GPU kernel to the first decode Q8-long kernel. GPU kernels totaled
5.066 s; H2D and D2H copies totaled 4.992 s (24.07 GB and 16.78 GB
respectively). The CUDA D2H API accumulated 8.430 s including waits.
These measures overlap. Profiler overhead and concurrent GPU activity
exclude its wall time from performance grading. Q5_K was the largest
individual kernel (0.843 s), followed by QSA values (0.720 s).

On local tree `79d2a0f6de9bd8a8708d5aa2b572aa7ad99cb698` based on
`7f27ab44`, the existing batched-IQ option also selects four-column
packed dense kernels for Q4_K, Q5_K and IQ4_XS at complete prefill tiles.
Each token retains its original accumulation and correction order;
short or incomplete batches and Q6_K retain the single-column kernels.
The focused CUDA fixture passed all three packed formats, partial
batches and subsequent decode. The [retained receipt](D:/Compact_Evidence/candle/runs/qwen4-prefill-profile-7f27ab44-20261219-01/receipt.json)
binds the source and binaries, exact test, three alternating code
comparisons and independent suite grade.

| 5,048-token prefill | Control | Tiled candidate |
| --- | ---: | ---: |
| Pair 1 | 21.510 s | 20.047 s |
| Pair 2 | 21.572 s | 19.540 s |
| Pair 3 | 20.743 s | 19.826 s |
| Median | 21.510 s | 19.826 s |

All three clean pairs won (7.8% median reduction), with exact parity
and reset. Candidate decode reached 30.61â€“31.19 tokens/s. All 12 suite
requests reproduced the 91 CPU hashes, answers, citations and resets.
The suite peaked at 15.79 GiB Job memory and released its owned Job.
New Chrome and GenEye GPU processes invalidated suite timing; observed
prefill median 19.476 s, decode range 23.26â€“36.08 tokens/s and six
cases reaching 30 tokens/s are descriptive only. The ten-second target
and every-case decode target remain open.

Prioritize the duplicated routed/shared input upload and result readback
in the GPU-routed prefill path for the next transfer experiment.
The 120-second pre-launch quiet window also prevented a retry despite
109 consecutive clean seconds. A 15-second preflight subsequently
admitted three clean pairs with the same in-run sampling, reserve,
exactness and release requirements. Keep the in-run timing guard.

### Joined routed and shared experts

Local tree `d3cf10c990298fe57943badfb1a8d892b96d66a1` extends the dense-tile candidate.
For fully resident GPU routing with batched IQ, the shared Q8 gate/up
borrows the routed CUDA input. The shared result reads the CPU-computed
scale per token, multiplies and adds to the routed result with separate
F32 operations, and reads the combined output back once. The focused
CUDA fixture checked exact separate and joined outputs at 8, 7 and 1 rows.

The 5,048-token code case and its reset each removed 800 shared
input uploads, 1,658,233,760 upload bytes and 1,659,043,840 download bytes
(3.32 GB total logical payload per pass). The [retained proof](D:/Compact_Evidence/candle/runs/qwen4-joined-experts-7f27ab44-20261219-01/receipt.json) binds exact trees,
binaries, the fixture, the transfer comparison and the verified Job exits.
The clean control prefill was 19.727 s; the 19.470 s candidate measurement
was rejected for concurrent GPU activity. Repeatable speedup is unproven.
A separate concurrent Qwen4 launch breached the 2 GiB reserve; the owned
suite process was stopped and its Job released before retry.

All 12 requests, 91 CPU decision hashes, source coverage, citations and exact resets passed.
Peak Job memory was 15.80 GiB, with at least 8,353 MiB free VRAM. The Job and owned GPU process exited.
The timing guard rejected the suite (concurrent GPU process). Observed median prefill was 21.043 s, decode 28.82 tokens/s
(2/12 reached 30). The ten-second and every-case decode goals remain open.
Keep the joined experiment within the existing opt-in flags.

### Residual workspace handoff and compact PLE samples

Local tree `046ba1db31dd77b1cf3baa32329baafcb698e9dd` extends the joined expert candidate.
The fused FFN mixer lends its active CUDA workspace to device routing.
Sparse host-expf corrections scatter into that same allocation, which
returns to the pair workspace after the shared projection. The compact
PLE convolution accepts the already rounded BF16 input bits, including
history, while retaining the original F32 product and ordered F64 sum.

The 5,048-token code case reused 200 resident mixer batches per pass.
It avoided 1,654,128,640 activation upload bytes, added
48,738,192 repair bytes, and saved 85,901,312 PLE
sample bytes, yielding 1,691,291,760 fewer logical upload bytes
with unchanged download volume on both comparisons.
Four CUDA fixtures cover midpoint and overflow repair, active workspace
reuse, exact routed and shared results, and BF16 convolution. The [retained receipt](D:/Compact_Evidence/candle/runs/qwen4-residual-waits-7f27ab44-20261220-01/receipt.json)
binds the source, binaries, timings and independent numerical checks.

The older dense-versus-joined retest admitted no clean pair due to Chrome
GPU process churn. The new comparison produced 1 clean pair(s)
(control/candidate 18.250/17.833 s). Concurrent GPU activity prevented a
complete clean alternating series. Keep speed promotion pending.

All 91 CPU decisions, answers, citations and 12 exact resets passed.
The suite timing guard rejected concurrent GPU process. Observed median prefill 18.121 s,
decode 29.94 tokens/s (6/12 reached 30),
peak Job 15.72 GiB and minimum free VRAM
7,767 MiB. Both Job and child exited zero. The under-ten-second
and every-case decode targets remain open.

### GDN and QSA input workspace reuse

Local tree `944e6983901a569c2422fb19d413c8cb070ddbc3` extends the residual and PLE candidate.
GDN's QKV and controls consume the same exact device mix.
QSA shares that mix among index, query/gate, key and value projections.
For a short host-only mixed chunk, QSA stages once and reuses the active
allocation across all four projections. The CPU controls, recurrent state,
KV updates and ordering remain on their existing qualified paths.

The 5,048-token code screen accounted for 1,240,596,480 GDN
and 1,659,043,840 QSA projection-local upload bytes avoided.
Subtract 1,228,800 bytes of shared QSA staging and
50,682,304 additional repair bytes to obtain
2,847,729,216 bytes of net additional upload savings.
Download volume matched. Four CUDA fixtures and the exact scoped build
are bound by the [retained receipt](D:/Compact_Evidence/candle/runs/qwen4-attention-reuse-7f27ab44-20261220-01/receipt.json).

GPU process churn rejected the first pair. The
[reversed retry](D:/Compact_Evidence/candle/runs/qwen4-attention-reuse-7f27ab44-20261220-01/retry-receipt.json) passed the timing guard.
Control/candidate prefill was 18.036/17.912 s and warm replay
17.219/17.245 s. Decode was 32.54/32.97 tokens/s.
One clean pair confirms the transfer savings again, and repeatable speedup
remains unproven.
All 91 CPU decision hashes and 12 exact resets passed, including answers and citations.
The suite timing guard rejected concurrent GPU process. Observed median prefill 17.549 s,
median decode 31.99 tokens/s (10/12 reached 30),
peak Job 15.62 GiB and minimum free VRAM
8,244 MiB. Both Job and child exited zero.
Keep the experimental flags opt-in and qualify clean repeated performance
before advancing the ten-second and every-case decode claims.

### Grouped QSA readback and host RMS normalization

The [diagnostic trace](D:/Compact_Evidence/candle/runs/qwen4-host-waits-7f27ab44-20261220-01/attribution.json) uses a disposable
instrumented derivative of `944e6983`. The recovered Nsight process streams
have 16 exact CPU decision hashes and exact reset. No profiling code is
included in the production candidate. First-prefill CPU grouped RMS took
1.442 s, residual sparse repair 0.849 s, residual normalization 0.802 s,
and residual combine 0.735 s. CUDA D2H API time was 6.122 s including
queued GPU work, versus 1.721 s of device copy time. The QSA context
readback alone took 1.318 s including waits. These spans overlap and
profiler overhead excludes them from clean timing promotion.

Production tree `7137e4e2e3cb653d583780a387a390002f26d19a` groups QSA index, query/gate,
key and value projections into disjoint device ranges. It reuses packed
Q8_K activations and reads the four results together. The opt-in CUDA
attention and PLE callers use direct grouped F32 normalization, preserving
the existing ordered F64 square mean, F32 inverse and scale rounding.
The CPU and unfused routes preserve their existing normalization behavior.

Both code arms preserved the same logical payload, with
800 projection-local readbacks reduced to
200 grouped readbacks (600 calls avoided)
per first pass. Four focused fixtures cover exact GDN/QSA projections,
grouped RMS across 32/128/256/2,048 widths and strided inputs, and the
previous mixer repair and overflow controls. The [retained receipt](D:/Compact_Evidence/candle/runs/qwen4-host-waits-7f27ab44-20261220-01/receipt.json) binds the
diagnostic and production source, binaries and replay evidence.

The first paired timing was rejected because of concurrent GPU activity.
The [reversed comparison](D:/Compact_Evidence/candle/runs/qwen4-host-waits-7f27ab44-20261220-01/retry-receipt.json) passed the timing guard. Control and candidate
prefill took 17.997 and 16.974 s (5.7% lower), with warm replay
16.809 and 16.034 s and decode 33.56 and 34.09 tokens/s. Both arms
matched all 16 decision hashes, reset exactly and released their GPU jobs.
One clean pair remains insufficient to establish repeatable speedup.
All 91 decision hashes, answers, citations and 12 exact resets matched CPU.
The suite timing guard passed. Observed median prefill 16.337 s,
median decode 32.60 tokens/s (10/12 reached 30),
peak Job 15.69 GiB and minimum free VRAM
8,326 MiB. Both child and Job exited zero.
Keep speed promotion pending until the alternating and suite timing goals pass.

### Parallel sparse repair and overlapped QSA gates

Local production tree `ee37fe423bbdcfa79b6d49b994242021c5fe9a0d` replays
independent sparse residual columns in parallel from 512 records onward.
Each column keeps the ordered host expf and F32 multiply/add arithmetic.
The record buffer holds corrected results before serial host and device
patches. QSA submits selected attention kernels before computing the exact
host sigmoid, using parallel independent elements for large gates. Raw
context and gated trace values remain available, and logical payload is
unchanged. The five focused fixtures cover threshold, invalid index,
midpoint and overflow, strided sigmoid, and attention page edges.

The [verification receipt](D:/Compact_Evidence/candle/runs/qwen4-sparse-attention-7f27ab44-20261220-01/receipt.json)
binds the locked CPU/CUDA checks and the 12-case replay. The first clean
code pair measured 18.358 to 16.833 s prefill (8.3%), 16.828 to 15.716 s
warm replay, and 32.12 to 33.19 tokens/s. The candidate evaluated 12,427,562
repair records in parallel and overlapped 200 QSA gates per code pass.
Two subsequent pairs were rejected by the timing guard due to concurrent
GPU activity. All 91 decisions, citations, and 12 resets matched CPU.
The suite guard also rejected timing due to a concurrent GPU process.
Observed median prefill 15.923 s, warm replay 15.788 s, and decode 30.56
tokens/s (7/12 reached 30). Peak Job 15.69 GiB, minimum free VRAM 7,874 MiB.
Clean repeatable speedup and the target remain open. The owner Job exited
zero and released its GPU allocations.

### Device-resident gated QSA output projection

Local tree `04aab5231d79ca79478fdbdf75adbf7126dce7f4` submits selected
attention, evaluates the exact host sigmoid, applies the F32 product on
CUDA and encodes the result for the packed output projection on the same
stream. A separate device status word accompanies the projected rows in
the final readback. Nonfinite raw context or gated output causes refusal
before the tentative KV and index state commit. The traced path still
returns raw context and gated values. Untraced generation alone selects
the resident packed path.

The [verification receipt](D:/Compact_Evidence/candle/runs/qwen4-context-resident-7f27ab44-20261220-01/receipt.json)
binds the targeted CUDA fixture for F32, F16 and Q8_0 pages, full and split
chunks, cached decode, nonfinite refusal and recovery, the 256K page-edge
fixture, the CPU accounting control and the 12-case live replay.
The code pair preserved exact 16 decision hashes and reset. It executed
200 direct projections, eliminated 829,521,120 net readback bytes and kept
upload and sparse repair counts unchanged. All 91 decisions, citations
and 12 resets matched CPU. The 12 first passes executed 1,420 direct
projections and avoided 9,512,872,400 net readback bytes. Both timing
arms and the suite were rejected by the guard due to concurrent GPU
activity. Observed median prefill 17.430 s, warm replay 16.312 s, decode
29.63 tokens/s (5/12 reached 30). Peak Job 15.75 GiB, minimum free VRAM
7,686 MiB. Child and runner exited zero with no remaining Job processes.
The board-wide release timing criterion was also rejected. Keep the
speed claim and targets pending a clean comparison.

### Device-resident GDN scan and gated output projection

Local production tree `9d0e3b7bc9ba62e1841326656ee2b57eda7026d9` carries
recurrent scan output directly through the ordered F32-square/F64-mean
RMS, applying the existing host sigmoid and packed output projection on
CUDA. The ShortConv status travels in the final projection status word,
so neither it nor the raw scan requires a separate readback. Nonfinite
context, gate or convolution status refuses the forward before its new
recurrent state commits. The observed path retains its CPU gate and raw
scan output. The small norm vector uploads once per recurrent chunk.

The [verification receipt](D:/Compact_Evidence/candle/runs/qwen4-gdn-resident-7f27ab44-20261220-01/receipt.json)
binds raw gate bits at widths 32, 64, 96 and 128, exact full and split
projected output and recurrent states, nonfinite and merged-status
refusal/recovery, neighboring QSA dispatch and width-32/33 CPU fixtures.
The clean candidate code arm returned 16 exact decisions, with 16.651 s
prefill, 14.667 s warm replay and 32.82 tokens/s decode. Its comparison
baseline was rejected for a concurrent GenEye MCP process. The verified
payload reduction was 2,488,565,760 net readback bytes per code pass,
600 resident projections and 600 merged status checks. Norm traffic
increased by 307,200 bytes. All 91 decisions, citations and 12 resets
matched CPU. The 12 first passes avoided 28,538,634,240 net readback bytes
across 4,260 resident projections. Concurrent Chrome processes invalidated
the suite timing. Observed medians were 15.316 s prefill, 14.376 s warm
replay and 31.83 tokens/s decode (9/12 reached 30). Peak Job was 15.90 GiB
with 7,469 MiB minimum free VRAM. Both Job and child exited zero and left
no remaining processes. Repeatable speedup and the targets remain open.

The publication candidate adds one per-token width guard before the GDN
normalization launch. A focused CUDA regression rejects three 256-wide
rows with a 96-wide head, which otherwise spans adjacent token rows. All
valid fixture widths, full and split states and refusal controls passed on
runtime tree `be530e79b87ff6a2e018d23d37802786a77a4f64`.
The pinned 4096-wide input and 128-wide head satisfy the new guard. The
12-case model receipt above remains bound to its earlier executed tree.
[Focused proof](D:/Compact_Evidence/candle/runs/qwen4-resident-publish-7f27ab44-20261220-01/resident_gdn_gate_projection_matches_ordered_reference.json).

The publication candidate adds one per-token width guard before the GDN
normalization launch. A focused CUDA regression rejects three 256-wide
rows with a 96-wide head, which otherwise spans adjacent token rows. All
valid fixture widths, full and split states and refusal controls passed on
runtime tree `be530e79b87ff6a2e018d23d37802786a77a4f64`.
The pinned 4096-wide input and 128-wide head satisfy the new guard. The
12-case model receipt above remains bound to its earlier executed tree.
[Focused proof](D:/Compact_Evidence/candle/runs/qwen4-resident-publish-7f27ab44-20261220-01/resident_gdn_gate_projection_matches_ordered_reference.json).

### Synchronized direct readback

The [candidate receipt](D:/Compact_Evidence/candle/runs/qwen4-prefill-bf2e00b0-01/readback-verdict.json)
binds tree `abfa3a96` and the local patch against the expanded fixture
tree `c49d9ba6`. In single-stream mode cudarc 0.19.10 can skip recording
the host slice event. Exact-size pinned storage alone still returned
stale bytes. Synchronize the copy stream before reading and use ordinary
readback for shorter tails. Exercise 64, 7, 64 and 1 rows in sequence.

On the 4090, three 64-row control runs measured about 96 microseconds
between projection events. Host wait overlapped that work. Ordinary
readback after the wait took 272 microseconds versus 300 for pinned
storage copied into a vector (medians of run medians). These are fixture
diagnostics. The candidate consumes synchronized storage directly.

All nine GPU fixtures passed. The candidate matched 91 decisions across
12 prompts with exact resets. Job and child exited zero. VRAM free went
from 23,239 to 23,206 MiB. Browser GPU activity invalidated both full
and short timing comparisons. No speedup or longer context qualification
is claimed. The patch remains outside the default runtime.

The [alternating replay](D:/Compact_Evidence/candle/runs/qwen4-prefill-bf2e00b0-01/alternating-verdict.json)
accepted six runs on the 5,048-token code prompt. Baseline versus direct
prefill in milliseconds was 32054/30410, 42017/32742 and 39375/34144,
reversing order in pair two. All 16 decisions and resets matched each
time. Direct cold first tokens took 57.94â€“63.16 seconds including load,
with 26.74â€“29.13 tokens/s decode. Neither target passed on code.
The subsequent 12-case replay matched all 91 decisions and resets.
Chrome GPU activity and 20.76 GiB free at cleanup invalidated timing.
The model exited zero and the runner returned 125. No retry was admitted.
Keep direct readback deferred until a later profile justifies it; any
selected adoption needs clean full-suite timing on its own binary.

### Timing admission for fresh prompts

Use [resident_experts.py](../../tools/qwen4/resident_experts.py) from the Windows
Job driver. Keep the numerical CLI independent. Supply reviewed baseline and
candidate Git trees separately from trusted build receipts. Each receipt needs
`base` (the same reviewed commit), `tree`, `exe`, `exe_sha256` and
`settings_sha256` covering the same toolchain, features and build options.
Keep binaries at distinct immutable paths. A prior executable hash alone
cannot establish source equivalence.

Call `windows_run(base, trees, builds, role, uuid, desktop_pids, runner,
directory, cpu_run, inputs, vocab, weights, code_only=True)` for the code
screen. Omit the keyword for all 12 cases. Key both maps by `baseline`
and `candidate`. Supply a fresh directory per launch and the pinned Job
runner and assets below. The driver writes launch, timing and numerical
JSON separately and only emits performance after both checks pass.
Use Python 3.11+, psutil and
nvidia-smi. Admit only reviewed desktop PIDs. The guard samples at roughly
one-second intervals and rejects gaps over five seconds. Sampling cannot
exclude shorter interference. A newly observed packaged Codex desktop
helper caused a prelaunch refusal in the GDN fixture batch. The
[identity review](D:/Compact_Evidence/candle/runs/qwen4-gdn-resident-7f27ab44-20261220-01/desktop-review.json)
verified PID, creation time, executable hash, and owning ChatGPT process
before admitting that exact helper. Numerical fixtures then passed. A
process appearing during a timing run, including GenEye or a new Chrome
PID, remains a timing rejection.

Retain the returned records. Grade the captures independently first.
Call `prefill_win(control, trial, control_row, trial_row)` for each cold
pair. An exception invalidates the comparison. A false result stops the
screen. Neither outcome invalidates separately established numerical parity.
The [model-free controls](../../tools/qwen4/test_resident_experts.py)
exercise admission, contamination, Job release and capture substitution.

### Residual buffer trial at d723c82c

The [host buffer trial](D:/Compact_Evidence/candle/runs/qwen4-prefill-d723c82c-01/summary.json)
kept the CPU sigmoid and reused normalized inputs and Q8 gate readbacks.
The first dev-blocks timings were 129.18 and 33.14 s. The control
executable came from a build at 9fbc2995 without proven equivalence
to d723c82c. This pair cannot establish a regression or a speedup.
The reset replays took 30.05 and 34.29 s. The first-pass outlier remains
unexplained. The patch stays outside the runtime.

The separate 12-case replay preserved all 91 decisions and exact reset.
Median first token was 33.05 s and 79 decode steps took 5.18 s. Another
GPU workload started after admission. The Windows Job closed cleanly but
device-wide free memory did not recover to the starting level. Exclude
this run from speed comparisons. The six-second Nsight sample is diagnostic
only. Its Job forced cleanup of two remaining processes and exited 125.

### Final F32 controls on this build

On `e48d4b620818` the [12 complete questions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1default/independent.json)
kept all 91 CPU decisions, including three `UNKNOWN` answers.
The twelve distinct documents used one authenticated load without prefix
reuse. Median prefill was 31.13 s. Median time to the first token was
31.79 s including the first request's setup cost. Short answers averaged
31.21 decode steps/s.

Use `dev-blocks` as the prefill control. Its 5,048 prompt tokens took
32.196 s to prefill. The 15 decode steps averaged 30.80 steps/s.
Prefill and decode together transferred 48.78 GiB of logical payload,
including 0.43% KV uploads. These are first-pass counter differences,
excluding placement and reset. Separate GPU wait time from copies before
choosing a change. See the [replay checks](#reproduce-the-comparison).

The [13 integer cases](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1ordinary/comparison-kv.json)
kept 57 decisions. All 210 [Rust and code decisions](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1speed/comparison-kv.json)
matched the earlier F32 run, including its formatting mistakes.
Decode measured 39.32 and 39.57 tokens/s on Rust and 31.19 on code.
The [32K check](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/stream1original32/comparison-kv.json) kept all eight decisions and
returned `32 [S87]` after 224.86 s of prefill.
These runs checked cold reset. The earlier 64K measurements belong
to their original binary.

### Short-answer controls

On [14 short prompts](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2numbers/numbers-canonical.json),
all greedy IDs matched pinned ggml with five-token reference batches.
317 of 321 decision digests matched. A [layer-17 tie](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tie-witness.json)
changed the addition order for experts 46 and 205. Candle keeps the lower
ID first. With [64-token ggml batches](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2numbers/numbers.json),
nine of 14 token sequences matched. A [projection test](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tileprobe1/grade.json)
isolated a different reduction in ggml's wider tiled kernel. These
differences are separate from the exact CPU-to-CUDA comparisons.

The [format comparison](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2style/style.json)
supports keeping the original prompt. Asking for digits improved exact format
from seven to eight of 12 fresh questions but reduced correct final
integers from twelve to ten. The XOR and remainder answers regressed.
Checking the last integer is diagnostic only. It does not make a verbose
response a valid strict answer.

### Single-value document answers

A [separate question-format trial](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/tilecuda2questions/question_style.json)
fixed the earlier missing-constant case. The trial excluded that case
from its score. Each of 12 fresh questions used both suffixes, regardless
of whether the value was present. Four questions used the same code
collection and eight used two new synthetic excerpts. Answers required
the exact integer and citation or `UNKNOWN`, followed by EOS. Results
include a cold replay of each request. Neither suffix changes the CLI
default.

| Question suffix | Cited | Absent | Total |
| --- | ---: | ---: | ---: |
| Give the integer and its source ID. If absent, reply UNKNOWN. | 0/6 | 1/6 | 1/12 |
| Return just the integer and its source ID, like 7 [S12]. If it is not stated, return only UNKNOWN. | 6/6 | 6/6 | 12/12 |

The score measures exact format and content together. Some control
answers contained the right number with extra prose. The result supports
the opt-in mode for single integers. General accuracy was not measured.

### Native option verification

The [earlier 64K CLI receipt](D:/Compact_Evidence/candle/runs/qwen4-adaptive-9fbc2995-20261215-01/local/summary.json)
binds Windows executable `fb5aa874a0e8` to the same CUDA kernels
and inference code as the earlier speed comparison. That comparison changed only the example, its tests and documentation.
The [later streamed run](#streaming-packed-experts) has its own binary.

With `--document-integer`, the 12 fresh questions plus the development
case matched all manually formatted prompt IDs, 57 decision digests,
answers and stop tokens on the RTX 4090. Both explicit and default
32-token budgets passed exact reset. The CPU file path matched all seven
decisions for the seat question. A 32-token budget leaves room for the
citation. The six cited answers each needed six or seven generated tokens.

With the option off, that executable matched all 91 CPU decisions
and exact reset in the original 12-case suite. A separate 30-request
session reproduced 442 decisions including prior misses. The two 64K
requests matched all 23 decisions from the reset-checked run. The
first took 496.32 s to prefill. The second reused 65,408 tokens and took
0.736 s to prefill. This replay used ordinary operation without the extra
verification pass.

## Transfer reduction on the RTX 4090

The following sections retain the earlier 6,144-position experiments at
their original executable and input identities.

The [baseline timing probe](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xfertrace.json)
split upload, kernel submission, explicit stream wait and readback on
`dev-blocks`. For the two residual projections these costs were 0.91,
0.32, 2.14 and 2.19 seconds respectively. Synchronizing before readback
changes scheduling. The wait includes outstanding GPU work. The speed
comparison below used uninstrumented executables.

The GDN input projections share one upload. QKV and the rolling convolution
history stay on device. The CPU receives the gate and decay controls together.
The Q8 residual pair keeps its low-rank SiLU activation on device and returns
the gates and injection weights together. The shared expert now transfers
only its input and final output. Host sigmoid rounding stays unchanged.

In [three alternating pairs](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xferab01-pairs.json)
the candidate won every prefill on the 5,048-token code case. Median time
fell from 46.84 to 44.03 seconds, a 6.0% reduction. The first pair was
slower for both executables. All six runs count.

The [twelve-case comparison](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xferfull01-grade.json)
used the same requests, full documents, 32-token answer budget and exact
reset. Both builds matched all 91 CPU decision digests, nine cited answers
and three `UNKNOWN` controls. The runs occurred at different host loads.

| Measurement | Original `4f0970c3` | Updated `5b36e595` |
| --- | ---: | ---: |
| Mean logical transfers per request, both directions | 58.65 GiB | 46.62 GiB |
| Median prefill | 46.41 s | 40.49 s |
| Median completion, one load across 12 requests | 47.42 s | 41.39 s |
| Prompt tokens/s | 102.4 | 119.3 |
| Decode steps/s | 15.41 | 17.01 |
| Peak Windows Job memory | 15.52 GiB | 16.83 GiB |
| Peak sampled board memory increase | 15,171 MiB | 16,889 MiB |

The new run had at least 5,515 MiB free. It exited with no remaining
compute process and 142 MiB more free than at launch. Whole-board samples
including reset rose from 33.29 to 36.12 Wh. The measurements include
other applications. Transfer counters measure logical bytes. The new
profile saves time and traffic while requiring more peak memory in this run.

The [updated launcher](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/xferclient01/proof.json)
replayed the five short questions below with identical decisions and exact
reset. The two longer Rust answers reached 21.41 decode steps/s together,
up from 19.47. Both still added explanations. See the [current F32 controls](#final-f32-controls-on-this-build)
for the later Rust and code rates. Use the [original launcher](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/Ask-Qwen4.ps1)
to return to the earlier executable.

## Windows measurements

On the RTX 4090 with CUDA 13.3, the [timed build](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/cuda07/scope.json)
at local tree `3d51dd49` matched the [CPU captures](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01)
at `eef6cf88` on all four development and eight holdout cases. Both use
64-token chunks and F32 KV. The CPU used a 512 MiB expert cache. All
57,983 prompt IDs, 79 generated tokens, 12 EOS decisions and 91 logit
digests matched. The nine answers included the required citations. All
three unanswerable questions returned `UNKNOWN`. Every exact replay
passed. This set measures short answers about supplied documents and code.

| Run | Median prefill | Median completion | Prompt tokens/s | Decode steps/s |
| --- | ---: | ---: | ---: | ---: |
| CPU, 12 fresh launches | 608.87 s | 637.75 s | 7.90 | 3.28 |
| CUDA, 12 fresh launches | 49.85 s | 83.50 s | 95.69 | 14.71 |
| CUDA, 12 requests in one process | 45.31 s | 46.54 s | 101.79 | 14.87 |
| CUDA, just the 11 after load | 45.66 s | 45.75 s | 101.27 | 14.81 |

The table uses internal time through the final decision. Rates divide
total tokens or steps by total phase time. The first request includes
metadata, placement and authentication. Verification replays are timed
separately. Median prefill improved 13.44 times across the twelve requests.
Including process launch and exit, median time fell from 638.07 s on
CPU to 83.97 s on the 4090, a 7.60-fold speedup. Median cold shard
authentication and placement took 33.27 s. The [per-case Job results](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final07-cold-metrics.json)
include both attempts for the release exception below.

The [independent grade](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/grade07.json)
and [process samples](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final07-metrics.json)
cover 37,159,680 routed selections including reset replays, with zero
expert reads after placement. Across the batch and replays the board
averaged about 120 W and 25% GPU utilization. Sampled energy was about
41.4 Wh for the entire GPU, including concurrent desktop activity. This
excludes host energy. Replay times ranged up to 99 seconds under variable
host load. The transfer counters recorded 761,496,165,552 bytes uploaded
after placement and 750,018,781,184 downloaded. That averages 58.65 GiB
in both directions combined per pass. These are logical payload sizes.
Profiling must separate synchronization, host work and actual bus time.

In this first comparison, peak Windows Job memory was 15.74 GiB. The
largest sampled increase in board use across accepted runs was
15,307 MiB, with at least 7,009 MiB free. The two memory measures overlap.
Each accepted run exited with an empty Job and board
free memory within 384 MiB of the starting level or higher.

One [first attempt](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/cold07-hold-shape-late-sample.json)
on `hold-shape` matched CPU and exited cleanly. Board free memory was
858 MiB below baseline at 20 seconds and 252 MiB below at 69 seconds.
The [single retry](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/retry07-hold-shape/proof.json)
passed the same 20-second release test. Counting the first attempt instead
gives a median process time of 87.565 s.

The [short profile](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/profile07/log.txt)
separately checks the pinned ggml logits and ordered expert IDs and weights
on 5+1, 3+2+1 and 30 positions. The 480+32 trace matched CPU digest
`58c970e3`, including rollback and exact reset. That proof covers route
identity. The twelve-case check compares the decision logits and dispatch
counts.

The [second twelve-case run](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final08-metrics.json)
on tree `65bcd756` matched every CPU decision and reset. A loaded model
took a median 54.18 seconds for the 11 requests after startup. One
5,196-token request took 123.09 seconds. Windows and GPU utilization
include other applications. This measurement does not isolate their cost.

The [final build](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/grade09.json)
at tree `4f0970c3` matched all 91 decisions and 12 resets with the same
32-token limit. [Median prefill](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/final09-metrics.json)
was 46.41 seconds, 13.12 times faster than CPU. Across the 12 first passes
it processed 102.4 prompt tokens/s and 15.4 decode steps/s. Median time
through the last decision was 47.42 seconds, or 47.22 seconds for the 11
questions after loading. Peak Windows Job memory was 15.52 GiB. Board use
rose by at most 15,171 MiB, with 7,457 MiB free at the lowest sample.
The Job exited with no active processes. Board free memory ended 56 MiB
above its starting level. [All three runs](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/load-final09.json)
recorded the same logical transfer volume per pass.

A [separate llama.cpp trial](D:/Compact_Evidence/candle/runs/qwen4-fast-9fbc2995/grade.json)
returned 12 correct answers with a median 7.87-second process time.
Only nine input token sequences matched. It remains faster for this
workload. Its results cannot establish numerical parity for Candle.

## Short questions and longer answers

In the [interactive test](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/console08/proof.json)
the CLI answered `42` and repeated the same logits after two unrelated
questions. Interactive timing starts when the first record arrives,
excluding keyboard wait. The long-input measurements used prewritten
requests throughout.

Two Rust prompts for `(3u32 << 4) + 5` hit the 32-token limit. With an
[explicit 256-token allowance](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/longer09-verify.json)
on tree `4f0970c3`, both preserved all 32 earlier decisions and produced
the correct value `53`. They reached EOS after 85 and 107 tokens in
4.73 and 5.99 seconds. Both added explanations despite the request for
only the number. The five-question check scored 3/5 on exact format,
including the repeated question. The two short warm factual responses
took 0.37 and 0.43 seconds. These results are separate from the 12-case
document and code benchmark.

The [PowerShell console check](D:/Compact_Evidence/candle/runs/qwen4-gpu-experts-9fbc2995-20261215-01/text09/proof.json)
reproduced all five answers exactly in the launcher's default text view.
Submitting a blank line ended the session and released the model.

## Worker copy timing on the 4090

The one-shot model-free control
used the same injected CUPTI collector as the retained Qwen4 diagnostic.
Use the timed plan
only as a format reference. It adds the adapter, Windows observer and
NVML pins to the [weight-free control](STATUS.md#reproduce-the-windows-check).
Each reply binds plan, worker PID and birth, request, size, sequence and
direction. Match the driver callback, API record and device activity
by correlation ID. Check all bytes after each round trip. CUDA events
bound each copy on the same stream. Their elapsed time also includes
waiting and must never substitute for the device interval.

| Request | Copies | Bytes | CUPTI device time | CUDA event total |
|---|---:|---:|---:|---:|
| Single round trip | 2 | 16,777,224 | 0.632 ms | 1.079 ms |
| 4,096 round trips | 8,192 | 2,147,516,416 | 88.512 ms | 215.413 ms |

All 8,194 copies on stream 13, channel 8 were inside their markers.
The collector drained with zero dropped records. Windows saw 24,624
closed worker copy packets, zero scheduler entries and no increase on
any of the six worker copy nodes. Other processes used copy nodes.
The retained worker replay
likewise found no independent Windows match for the 6,961 copy-engine
operations on warm `dev-blocks`. Their 6.004 s includes both generation
and reset. It cannot be subtracted from first-token latency.

The control worker left the Job and NVML process list. The Job closed
in 152 ms and board memory recovered within 154 ms. The strict monitor
still saw other clients at exit, so the clean timing check failed.
The passive admission
started no sampler child and recorded zero device opens or closes.
Its first sample had 23,240 MiB free and 1% GPU utilization. The NVML
process list included two clients missing from the CLI comparison.
`WUDFHost.exe` and `dwm.exe` and their parents had stable creation times
and valid Windows signatures. Neither client was on the frozen list.
The short observation through drain also saw desktop graphics and copy
work. No model ran and the 15-second admission did not complete.

## Windows copy queue control

The paired control
alternated two processes on the same RTX 4090 and copy node 4.
The parent recorded [Direct3D 12 timestamps](https://learn.microsoft.com/en-us/windows/win32/direct3d12/timing)
around each copy in its own queue. All 4,097 round trips passed byte
checks. Its 8,194 queue intervals summed to 80.817 ms. Windows scheduler
intervals on that context enclosed the first 6,850 transfers on the
device clock. The last 1,344 lacked matches, and host clock uncertainty
precludes precise per-packet timing.

The CUDA child used a different context and queue. CUPTI timed 8,194
copies inside CUDA markers (96.645 ms). Windows saw 24,624 closed
packets, zero copy execution intervals for that context and zero
increases across its six copy counters. Matching by node alone would
misattribute the parent's work. The two workloads had different sizes.
Their times cannot establish a speedup.

The worker exited 0 and the Job closed empty in 101 ms. Other GPU
clients remained active. The test wrapper failed writing its summary
after the trace drained. The [receipt digests](STATUS.md#retained-evidence)
identify the original checks. No timing credit.

The passive check
pinned the signed System32 pairs `WUDFHost.exe` with `services.exe`
and `dwm.exe` with `winlogon.exe`. Formal NVML plans listing either
client must pin both images and supply the exact client and parent
PIDs, creation times and parent path in the desktop entry's `identity`.
Recheck lifetimes around each sample through release. Another driver
host stays excluded. Module inspection was denied, so the hosted
driver remains unidentified.

The first sample saw no unknown clients, 23,163 MiB free and 26%
utilization. Admission stopped above 15%. Through drain, Windows
showed graphics activity for the compositor and no engine time for
the reviewed driver host. Several processes were active. Recognizing
an image never excuses competing work. No Qwen4 process started.

### Checking a Windows trace offline

For the RTX 4090 on driver 621.47 and WDDM 3.2 with hardware scheduling,
keep raw Windows events, process lifetimes, engine counters, clock
calibrations and CUPTI records from **one capture** through worker exit
and observer drain.

* Follow NVIDIA's [CUPTI samples](https://docs.nvidia.com/cupti/13.3.0/main/main.html#samples)
  `activity_trace_async` and `cupti_correlation`. Join driver calls to
  [device activities](https://docs.nvidia.com/cupti/13.3.0/api/structCUpti__ActivityMemcpy6.html)
  by correlation ID. Check the channel type to identify the async copy
  engine. The API can return before the GPU starts.
* Use the [DxgKrnl queue mapping](https://docs.nvidia.com/nsight-systems/AnalysisGuide/#dxgkrnl-events)
  to resolve the parent hardware queue to its context. Match the device
  lifetime containing context creation, then check the worker PID, birth,
  adapter and node. Never join Windows fences to CUDA correlation IDs.
  Nsight Systems collects hardware packet events 450/451 but omits them
  from its export. Retain the raw events.
* Require [GPU timestamps](https://learn.microsoft.com/en-us/windows-hardware/drivers/ddi/d3dkmddi/ns-d3dkmddi-_dxgk_scheduling_log_entry)
  for entry into and exit from the running state on the worker's OS
  context. Calibrate them to the request clock before matching unique
  packets. Require positive worker copy counters.

In the retained `dev-layout` and `dev-blocks` capture, all 41,913 CUDA
copies had device timestamps. Of these, 13,548 ran on the async copy
engine. Windows delivered 8,192 copy state entries after launch.
Calibration placed 4,210 before launch. The other 3,982 mapped to
different PIDs. All six worker copy counters stayed at zero. **0 of
13,548 copies** had independent execution coverage. Keep [LTS admission](TODO.md)
on hold until a trace proves that link.

## Windows single-worker LTS check

Use the [qualification launcher](../../tools/qwen4/qualify_lts.py) only on
an admitted 4090. It uses the [Windows Job primitives](HYBRID.md#run)
directly so the native process can read stdin. The named slot is local to
the Windows session and GPU UUID. Each launch admits one process, a 20 GiB
Job and a 3,600-second ceiling. It requires at least 22 GiB of available
physical memory and 21 GiB of free VRAM at admission. Check for 15 seconds
of GPU utilization at or below 15% with only reviewed desktop executables.
Record their current PIDs and creation times again for each launch. A new
GPU process or a sampling gap over five seconds invalidates timing.
Keep at least 2 GiB of VRAM free throughout.

Pin the absolute system `nvml.dll` path in `wddm.nvml` and its SHA-256
in `pins` for every new phase. The launcher uses NVML in process from
admission through cleanup, sharing the Windows recorder's device handle
when present. Check the loaded image, UUID, driver and sampler PID and
creation time in `admission.json`, `smi.json` and the recorder header.
Retained CLI traces keep their original bindings. New formal suites
also require matching positive worker activity on compute/3D and copy
nodes. A silent copy counter, missing scheduler interval, open queue
or ambiguous join excludes timing.

Timed suites require the [Windows engine observation](STATUS.md#windows-timing-evidence)
and a pinned `wddm` plan. An active engine, missing coverage or unverified
release excludes timing even when the original GPU monitor passes.
A failed admission ends the attempt. Never search for a quieter window.
The separate [shared desktop diagnostic](STATUS.md#reproduce-the-windows-check)
records utilization without applying the clean timing threshold. Only the
v3 shared diagnostic admits at 20 GiB (20,480 MiB) free. Formal launches
and v2 replay keep 21 GiB. Both shared versions retain process and clock
checks, the 22 GiB host floor, the running reserve and cleanup limits.
Neither can count as a suite.

Use the pinned GSQ-RCO weights, F32 KV, resident CUDA experts and
`combined1024` flags from the [comparison](#reproduce-the-comparison).
The 6,144-position context includes up to 32 decisions. Keep prefix reuse
off. For the [native event stream](../../candle-examples/examples/qwen4/requests.rs),
add `--requests-jsonl - --verify-reset --trace-request-context --trace-request-events`.
This opt-in is for greedy text. Ordinary JSONL output is unchanged.

* Each stderr acknowledgement binds the PID, request index, SHA-256 of
  the exact input line including its terminator, little-endian u32 prompt
  ID digest, zero cache position and disabled prefix reuse. It follows
  validation and placement and precedes the first forward pass.
* Decision events report the selected token after greedy argmax, including
  EOS, with a zero-based index and elapsed microseconds since acknowledgement.
  They are provisional. Only a complete stdout response can pass. The native
  reset replay must reproduce tokens, logits, counters and stop state.
* The [host](../../tools/qwen4/lts_worker.py) sends one line at a time.
  It checks each response against the CPU reference before sending the
  next. A separate launch must reuse neither the old process nor the old
  request ticket. Check the final EOF, empty Job, closed handles and VRAM
  recovery before accepting a launch. There is no inference retry.
* To test cancellation, reject a competing submission after acknowledgement,
  observe the first CPU-matching token and invalidate the ticket before closing
  stdin. Allow one second for exit, then terminate only that Job if still
  active. Withhold every later event and reject delivery under the cancelled
  ticket. Recover the same request from a fresh process. Normal EOF must
  succeed without forced exit. Require release within 15 seconds in both cases.

Use Python 3.11 or newer with psutil. Supply a fresh local directory with
the [exact request packet](#reproduce-the-comparison) named `requests.jsonl`
and an independently reviewed `plan.json`. Pin the build inputs and launcher
files in `pins` by absolute path and SHA-256, the binary in `exe` and
`exe_sha256`, the GPU UUID in `gpu`, driver version in `driver`, and the
reviewed `desktop` list by `path` and `sha`. Bind `runner`, `vocab`, `config`,
`weights` and `cpu` to their local paths. The `assets` map records file
`size`, `modified_ns` and `sha256` after full verification. Native admission
rechecks both complete GGUF files at every launch.

```powershell
# Set $run and $planSha to the reviewed directory and manifest digest.
foreach ($phase in 'cancel','recovery','suite1','suite2','suite3') {
    python -X utf8 -B tools/qwen4/qualify_lts.py $run $planSha $phase
    if ($LASTEXITCODE) {
        python -X utf8 -B tools/qwen4/lts_failure.py (Join-Path $run $phase) $planSha
        throw "Qualification stopped at $phase"
    }
}
```

The [offline diagnostic](../../tools/qwen4/lts_failure.py) reads a failed
phase without changing it or launching a worker. For a truncated pipe,
check the exit code and last running sample. Postflight lows cannot
explain a running stop. Exit 1 reports an incomplete phase. Exit 2 flags
missing, inconsistent or inapplicable evidence. Neither permits a retry.

Every new phase requires the pinned `wddm` adapter. Verify
[worker memory release](STATUS.md#worker-memory-release) separately
from device recovery and timing.

Each phase requires the previous phase's bound evidence and an unused output
directory. Check all three `result.json` files for exactness, valid timing and
target attainment. Warm TTFT measures submission to receipt of the first
token event for requests 2–12. Report cold time from process launch separately.
Use the median of the 12 native decode rates for the frozen 30 tokens/s
criterion and report the event-to-event rate including instrumentation
separately. The warm median ceiling is 20 seconds for each launch.

## Reproduce the comparison

Use the [original CPU captures](D:/Compact_Evidence/candle/runs/qwen4-gsq-long-eee5ec7e-20261213-01)
and a fresh output directory. The packet and all twelve CPU logs are
digest-pinned. The [Windows Job runner](HYBRID.md#run) reserves stdin for
launch, so use a JSONL file for this check. Verify its digest and GPU
availability before launch.

```powershell
# Use the 6,144-position automatic options above with all 40 layers resident.
$residentOptions = $opts
$cpu = "$root/qwen4-gsq-long-eee5ec7e-20261213-01"
$out = New-Item -ItemType Directory "$root/qwen4-resident-$([Guid]::NewGuid().ToString('N'))"
python -X utf8 -B tools/qwen4/resident_experts.py --cpu-run $cpu --write-requests "$out/requests.jsonl"
if ($LASTEXITCODE) { throw 'Input pin failed' }
$runner = "$root/qwen38-27b-text-preflight-20261127/artifacts/windows_job_runner.py"
if ((Get-FileHash -LiteralPath $runner).Hash -ne '6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9') {
  throw 'Windows Job runner changed'
}
$free = nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits
if ($LASTEXITCODE -or [int]$free -lt 21504) { throw 'Need 21 GiB of free VRAM' }
$job = @('--bounded','--timeout-seconds','3600','--job-memory-bytes','21474836480',
  '--minimum-available-memory-bytes','23622320128','--active-process-limit','8',
  '--report',"$out/answers.job.json",'--')
python -X utf8 -B $runner @job $exe @residentOptions --requests-jsonl "$out/requests.jsonl" --verify-reset > "$out/answers.jsonl"
if ($LASTEXITCODE) { throw 'Resident run failed' }
python -X utf8 -B tools/qwen4/resident_experts.py --cpu-run $cpu --verify "$out/answers.jsonl"
if ($LASTEXITCODE) { throw 'CPU comparison failed' }
```

For the combined F32 experiment use `--verify "$out/answers.jsonl"
--experiment combined1024` on the checker. For a separate Q8_0 run
use `--verify-q8 "$out/answers.jsonl"` in place of `--verify`. This
grades answers, citations and EOS and reports logit differences.

Both checks require exactly 12 fresh prompts, one model load, full
residency and no prefix reuse. Both the first pass and the cold reset
must have zero streamed batches and bytes. F32 verification checks CPU token IDs,
source coverage, citations, EOS, logit digests, dispatch and transfer
counts. It derives the first-token times and rates from the reported
milliseconds. A merged log may end with the Windows Job report path.

For the earlier forced placement, replace `--device auto` with
`--device cuda --gguf-resident-experts`. Only the eight pinned historical
reports from before streaming can omit those counters. A partial placement
or a prefix hit needs its own comparison. Check hardware admission, memory,
process cleanup and VRAM release in the separate runtime records.

---
AI-edited: 2026-12-17T09:47:35-05:00 | agent=Codex/root | task=work | change=bind IQ buffer reuse and separate cold load timing
AI-edited: 2026-12-19T14:42:26-05:00 | agent=Codex/root | task=cleanup | change=record separate diagnostic and matched isolation evidence
AI-edited: 2026-12-19T17:29:41-05:00 | agent=Codex/root | task=resident-prefill-closeout | change=record exact six paired wins and 12-case boundary
AI-edited: 2026-12-19T18:42:29-05:00 | agent=Codex/root | task=cuda-dense-prefill | change=record profile, three timing wins and separate suite numerical proof
AI-edited: 2026-12-19T19:25:25-05:00 | agent=Codex/root | task=qwen4-joined-experts | change=record scoped transfer and parity proof
AI-edited: 2026-12-19T20:02:58-05:00 | agent=Codex/root | task=qwen4-residual-waits | change=record workspace reuse, packed PLE and exact replay
AI-edited: 2026-12-19T20:27:59-05:00 | agent=Codex/root | task=qwen4-attention-reuse | change=record exact GPU GDN/QSA input handoff and replay proof
AI-edited: 2026-12-19T21:18:25-05:00 | agent=Codex/root | task=qwen4-host-waits | change=retain Nsight attribution, grouped readback and exact RMS proof
AI-edited: 2026-12-20T01:18:41-05:00 | agent=Codex/root | task=resident-cuda-publication | change=scope verified CUDA progress, tighten GDN geometry and trim outstanding work
AI-edited: 2026-12-20T01:18:56-05:00 | agent=Codex/root | task=resident-cuda-publication | change=scope verified CUDA progress, tighten GDN geometry and trim outstanding work
AI-edited: 2026-12-20T18:16:49Z | agent=Codex/root | task=manim-decision-live | change=record verified one-shot positive holdout and remaining gates
AI-edited: 2026-12-20T18:53:25Z | agent=Codex/root | task=steel-browser-hold-live | change=retain original citation failure and verify zero tool dispatch/reset
AI-edited: 2026-12-26T19:02:48-05:00 | agent=Codex/root | task=docs | change=distinguish diagnostic admission from clean LTS timing

---
AI-edited: 2026-12-27T00:27:13-05:00 | agent=Codex/root | task=docs | change=separate v3 diagnostic memory gate from LTS

---
AI-edited: 2026-12-27T08:00:05-05:00 | agent=Codex/root | task=docs | change=link worker and device release checks

---
AI-edited: 2026-12-28T11:13:19-05:00 | agent=Codex/root | task=docs | change=bind CUDA copies to Windows device lifetimes
