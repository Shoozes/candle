# LFM3 offline packed text fixture

The Windows CPU fixture exercises the standalone LFM3 model with PTQ1_0
feed-forward weights. It uses three layers with convolution, sliding
attention, and full attention. The embedding and output share one F32
table. The fixture policy is `fixture-ffn-v1`.

## Reproduce

Use the checkout's pinned native Rust/MSVC environment, the prepared offline
Cargo cache, Python 3.13, and PowerShell 7. Run from the repository root.

```powershell
cargo build --locked --offline -j 2 -p candle-examples --example lfm3-text
$target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'target' }
$exe = Join-Path $target 'debug/examples/lfm3-text.exe'
$sha = (Get-FileHash -LiteralPath $exe -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -m tools.lfm3.ternary fixture 'D:/Compact_Evidence/candle/runs/lfm3-fixture-replay' --candle-exe $exe --candle-sha256 $sha
```

The output directory must be new. The run writes the tensor state, a GGUF
bundle, and a terminal comparison. The owned Windows Job records the
probe's exit, process cleanup, peak host memory and immutable log. The test
compares all 64 output columns after chunked prefill and cached decode. It
also fills and overflows the cache, verifies that refusal preserves state,
clears the cache, and replays the original sequence.

## Reproduce the mixed w3 bundle

Use the same binary and hash from the native CPU build.

```powershell
python -B -m tools.lfm3.ternary fixture '<new-run>' --policy fixture-w3-v1 --candle-exe $exe --candle-sha256 $sha
python -B -m tools.lfm3.ternary verify '<new-run>/bundle'
python -B -m tools.lfm3.ternary export '<new-run>/state' '<new-bundle>' --policy fixture-w3-v1
```

`fixture-w3-v1` uses the existing bundle schema and the same 128/384-wide
synthetic architecture. In each of the three FFNs, `w1` and `w2` remain F32
and `w3` uses raw PTQ1_0 with the frozen 128-wide signed Hadamard rotation.
The manifest binds the config and GGUF by length and SHA-256. The reader
checks every tensor's role, shape, dtype and extent, including overlap
between dense tensors. The tied embedding
table counts once toward dense weight residency. Stage receipts also bind
the selected policy and current producer.

The [Windows CPU fixture](STATUS.md#mixed-w3-bundle-on-windows-cpu) records
the comparison and weight residency. The default `fixture-ffn-v1` bundle
remains available. Inference uses the same `infer` command for both policies.

## Verify or replay a fixture

The individual operations use the same checks.

```powershell
python -B -m tools.lfm3.ternary export '<run>/state' '<new-bundle>'
python -B -m tools.lfm3.ternary verify '<new-bundle>'
python -B -m tools.lfm3.ternary infer '<new-bundle>' '<new-result>' --candle-exe $exe --candle-sha256 $sha
python -B -m tools.lfm3.ternary regrade '<frozen-cases.json>' '<raw-outputs.json>'
```

Stage receipts bind the producer, environment, and actual file bytes. A
changed producer or missing completion receipt requires a fresh run.
Identical frozen inputs should reproduce the three bundle files exactly.
Timing and Job records include run-specific measurements.

Use independently labeled cases for regrading. A minimal case and a saved
complete output look like this.

```json
{"cases":[{"id":"extract-1","family":"extraction","expected":{"count":2}}]}
```

```json
{"outputs":[{"id":"extract-1","status":"complete","value":{"count":2}}]}
```

The grader preserves missing, truncated, malformed, runtime-error, and
wrong outcomes. The receipt binds both input files. This fixture scorer
checks typed expected values without starting a model.

## Prepare a production pilot

```powershell
python -B -m tools.lfm3.ternary inspect '<local-model-directory>' > inventory.json
python -B -m tools.lfm3.ternary plan inventory.json --policy compact-v1
```

For split local inputs, pass `inspect <weights-directory> --config <config-file>`.
The inventory binds the config at its actual path and verifies the tied table
and all declared FFN triplets before calculating a precision policy.

Inspection parses bounded local safetensors headers and hashes the same
open shard streams. Planning reinspects the recorded sources to catch
replacement before it uses the inventory. The rechecked compact policy estimates
714,796,544 weight bytes. The mixed fixture verifies the synthetic path.
The compact policy remains an estimate. The single-w3 export below uses a
separate, pinned precision layout.

The promoted CPU teacher probe uses `tools.lfm3.reference_probe` with
explicit local model code, Transformers source, config, checkpoint, case,
and a `candle.lfm3.reference-inputs.v1` file manifest. That manifest lists
the selected interpreter, environment files, model code, and consumed
assets with lengths and SHA-256s. Run with `--verify-only` to check inputs
without initializing Torch. Use `tools.lfm3.extract_bounded_report` to
extract the case-bound JSON from the Job receipt. The original qualified
production receipt retains its recorded script, model, and binary identities.
For the synthetic teacher smoke, use a dedicated interpreter and the
existing launcher with a 4 GiB Job cap. The packed Candle fixture uses the
default 2 GiB cap.

## Admit the pinned single-w3 checkpoint

Run `scripts/lfm2-vl/preflight.ps1 -OutputPath <run>/host.json`, then run
`python -B -m tools.lfm3.ternary admit --help` for the local input flags.
The retained [admission command](D:/Compact_Evidence/candle/runs/lfm3-real-admission-20261129/admission-command.json)
lists the exact input paths. Use a fresh host receipt and a fresh output
path inside an existing run directory when repeating it.

The command pins the full shard, checks every tensor span against the
audited header and hashes the original `w3` slice during the same scan.
It binds the retained PTQ1_0 sidecar and its 512-wide rotation, the tied
table and the tokenizer assets. Exit 0 confirms model-free verification.
The receipt reports parity as unmeasured by the admission command and
distinguishes packed and dense weight bytes from sampled memory and disk.

## Run the frozen single-w3 CPU parity packet

The original verify-only command expects the source hashes in the frozen
packet. Its retained `source` directory preserves those bytes. On a newer
checkout, use the offline CPU evidence handoff below to verify the accepted
trace, or reseal the exact source for a new CPU run.

```powershell
$run = 'D:/Compact_Evidence/candle/runs/lfm3-cpu-proof-reseal-20261129'
pwsh -NoProfile -File "$run/run-cpu-parity.ps1" -PacketSha256 cb5fe2ae9cbfb626aac696f70e667c1049fccb7756a2805c6903a756e505380d
```

For the selected Windows CPU run, add `-Execute -OutputDir <fresh-directory>`.
The packet runs the independent packed teacher and the retained Candle
executable serially. It performs fresh resource admission before each stage
and records the Job, output digest, cleanup, cache checks and comparison.
When an operator requests lower caps, bind them to a separate run record and
size them from the prior same-workload Job commit peaks. The active cap still
needs 2 GiB of physical and commit headroom. See [F-0050](../lfm2-vl/FAILURE_LOG.md#f-0050-python-work-must-participate-in-quiet-host-admission)
for the worker admission check and the transient refusal.
The candidate loads the original safetensors shard and packed sidecar in
place. The held-out lock is outside the packet. The previous CPU result
remains bound to the original executable and oracle.
[Successor packet](D:/Compact_Evidence/candle/runs/lfm3-cpu-proof-reseal-20261129/cpu-parity-packet.json),
[original packet](D:/Compact_Evidence/candle/runs/lfm3-real-loader-oracle-20261129/cpu-parity-packet.json).

### Verify the CPU baseline for the next device comparison

The offline handoff rechecks the CPU Jobs and logs, reset and packed
residency, the five-position comparison, and the local checkpoint, config,
and sidecar hashes. Use the verified Candle CPU report as the baseline for a
future device comparison.

```powershell
$packet = 'D:/Compact_Evidence/candle/runs/lfm3-cpu-proof-reseal-20261129/cpu-parity-packet.json'
$cpu = 'D:/Compact_Evidence/candle/runs/lfm3-cb5fe2ae-cpu-20g8g-20261130'
python -B -m tools.lfm3.verify_cpu_handoff --packet $packet `
  --packet-sha256 cb5fe2ae9cbfb626aac696f70e667c1049fccb7756a2805c6903a756e505380d `
  --cpu-closeout "$cpu/closeout.json" --cpu-closeout-sha256 fb0ed89f183c653ee5e6092fd20ad57413fe14540feffe022cf4cabcde3bffff `
  --cpu-result-dir "$cpu/result-02" --output .\cpu-handoff.json
```

[Verified CPU handoff](D:/Compact_Evidence/candle/runs/lfm3-single-w3-cuda-handoff-20261130/cpu-handoff.json).

The real loader defaults to CPU. A build with the `cuda` feature accepts
an explicit CUDA ordinal in real packed mode and loads the dense F32
tensors and the retained PTQ1_0 sidecar on that device. The report's
`packed_device` identifies the checked packed placement. Packed weight
bytes describe storage, while peak VRAM needs a separate device sample.
The retained Hadamard rotation still stages activations through the host.
Packed CUDA execution and parity require a separately selected run.

### Export the pinned single-w3 Windows CPU bundle

```powershell
python -B -m tools.lfm3.ternary export-real --admission '<verified-admission.json>' --bundle '<new-bundle>'
```

The producer rehashes the source as it streams the retained BF16 bytes in
original extent order, skipping only the original layer-0 `w3`. The bundle
contains that `dense.bf16` stream, the original `w3.ptq1` sidecar, the pinned
config and prompt assets, and a path-independent admission record. `dense.bf16`
uses the extents in that admission with the removed span closed up. The
export prints the byte count and hash of every member and leaves an existing
destination in place.

For native Windows CPU inference, pass `--real-bundle <bundle>` to `lfm3-text`
and keep the frozen `--tokens`, `--probes`, `--context`, `--chunk`, and
`--check-cache` arguments. The bundle loader verifies the pinned dense hash
and the packaged assets before allocating model tensors. It loads the BF16
weights into F32 and shares one embedding/output table, using the same packed
projection and runtime as the source-plus-sidecar path. The bounded launch
requires fresh host admission. Compare its retained report with the Candle
CPU handoff.

### Verify the independent CPU bundle trace

Use `python -B -m tools.lfm3.verify_bundle_run bind --help` to verify the
retained plan, executable, source receipt, bundle members, and saved Candle
CPU trace. The binding requires the bundle-only command and writes an
offline receipt. Host admission remains a separate owner decision.

After an admitted Job, use `python -B -m tools.lfm3.verify_bundle_run verify --help`.
Supply the same plan and handoff, the Job receipt and hashed combined log,
and the preflight record with the approved maximum age in seconds. The
verifier checks the command, host headroom, Job limits, cleanup, reset, the
shared table, one 3,440,640-byte PTQ1_0 tensor, and 285 dense F32 tensors.
The Job cap must be a positive integer byte count. The host reserve,
available physical memory, and commit headroom must be nonnegative integer
byte counts. The verifier checks these before comparing headroom to the
approved floor. Stock verification requires `review`, quiet-host and
Python-absence flags, and an empty Python census. An approved concurrent
CPU run supplies `--worker-admission`, `--worker-approval`, and
`--worker-approval-sha256`. The verifier binds the approval to the plan,
then matches the classified workers to the saved preflight census.
It compares all five top IDs and 40 finite logits to the saved Candle trace
and reports peak Job memory. Keep the first terminal result for diagnosis.

### Package the unchanged single-w3 weights as GGUF

Run `python -B -m tools.lfm3.ternary export-real-gguf --help` with the
exported bundle, its retained export receipt and pinned receipt SHA-256,
and a fresh destination outside the source bundle. The versioned package
contains GGUF v3 weights, the original path-independent admission, and the
pinned configuration and prompt assets. The weights store 285 BF16 tensors
(type 30) and one PTQ1_0 tensor (type 143) in original extent order with
32-byte alignment.

Run `python -B -m tools.lfm3.ternary verify-real-gguf --help` with the package
and the selected manifest SHA-256. Readback checks exact tensor coverage,
types, shapes, aligned extents, padding, and the pinned dense and packed
payload digests. It requires the source export digest and path-independent
admission and checks the prompt assets against that admission.
The native Windows example admits the package through the same pinned
single-w3 checkpoint contract.

```powershell
lfm3-text.exe verify-real-gguf '<package>' --manifest-sha256 '<selected-sha256>'
```

The command verifies the manifest, pinned sidecars and tensor directory,
then checks the dense BF16 and packed PTQ1_0 bytes through the verified
Windows read handle. The result records the admitted tensor count before
model allocation.

For the frozen CPU trace, use `--real-gguf <package> --gguf-manifest-sha256
<selected-sha256>` with the saved token and probe IDs, context, chunk size,
and `--check-cache`. The GGUF path uses the existing CPU cache and packed
execution. Use the [bound plan](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/runtime-plan.json)
and the [offline verifier](#verify-the-independent-cpu-bundle-trace) after
fresh host admission. The verifier binds the selected GGUF manifest and
checks the same five positions, resident weight counts, and Job cleanup.

### Export and verify a GGUF scale derivative

A derivative is a separate JSON record applied to the verified parent GGUF
when Candle builds the retained `model.layers.0.feed_forward.w3.weight`
projection. Keep the parent package intact. The exporter reads a retuned
raw PTQ1_0 payload of the same length and compares all 26 trit-code bytes of
every 28-byte block against the parent's admitted payload.

```powershell
python -B -m tools.lfm3.ternary export-real-gguf-scale-derivative `
  --package $parent --manifest-sha256 $parentSha --retuned $retunedPtq1 --output $derivative
python -B -m tools.lfm3.ternary verify-real-gguf-scale-derivative `
  --package $parent --manifest-sha256 $parentSha --derivative $derivative --derivative-sha256 $derivativeSha
lfm3-text.exe verify-real-gguf $parent --manifest-sha256 $parentSha `
  --scale-derivative $derivative --scale-derivative-sha256 $derivativeSha
```

Use a fresh output path outside the parent. The exporter returns the SHA-256
for independently selecting that derivative. The record schema is
`candle.lfm3.single-w3-gguf-scale-derivative.v1`. It carries the exact
`parent_manifest_sha256`, the fixed tensor `role`, the resulting raw
`packed_sha256`, and `edits`. Each edit is a pair of the zero-based block
index and new unsigned 16-bit FP16 bit pattern. Block indices follow the
parent's row-major packed order and must be strictly increasing. Each edit
replaces bytes 26 and 27 in little-endian order with a finite, nonnegative
scale that differs from the parent bits. The record limit is 2 MiB.

Candle checks both digests and verifies the parent's payloads, layout, and
sidecars before reconstructing the selected projection in memory. The
parent's trits, shapes, transform, tied table, and prompt assets
carry through to the derivative. It still uses one PTQ1_0 allocation of the
same size. For a separately selected trace, supply the same two derivative
flags with `--real-gguf` and its parent digest. Synthetic CPU tests qualify
the contract. Real-model parity and recovery quality require their own proof.

### Check a recovery checkpoint exchange

Use `--reloaded` with the existing export command to compare separately
written raw PTQ1_0 files before and after checkpoint reload. The exporter
requires identical packed bytes before it writes a derivative and reports
their common digest as `packed_sha256` and `reloaded_packed_sha256`. Carry
the producer's checkpoint and reload receipt alongside the exporter output.

```powershell
python -B -m tools.lfm3.ternary export-real-gguf-scale-derivative `
  --package $parent --manifest-sha256 $parentSha --retuned $beforeReload `
  --reloaded $afterReload --output $derivative
```

The [2×512 synthetic parent](../../tests/fixtures/lfm3_scale_exchange/parent.ptq1)
has eight blocks. For the exchange fixture, fit only scale slot 0 from
`0.25` to `0.5`. The objective uses the first output row of the first probe,
whose first 128 inputs are `127` and whose remaining inputs are zero. The
expected output moves from `1016` to `2032`. The second probe puts `127`
in inputs 128 through 255 and leaves both outputs unchanged. The Python
fixture restores step `1` at scale `0.375`. A rate-`0.5` update must yield
scale `0.4375` and projection `1778` in both branches. Continuing from the
stale initial scale instead yields `0.375` and `1524`. Both valid branches
then finish at `0.5`. The Windows native test consumes the canonical
derivative and the same packed parent.

Use the fixture intake command on the producer's two raw outputs. It checks
the producer's selected synthetic parent digest and derives the v1 record
from the submitted bytes. It writes a result only when the record is
byte-for-byte identical to the derivative in the Windows native replay.
Review the checkpoint and reload receipt alongside that result.

```powershell
python -B -m tools.lfm3.ternary verify-scale-recovery-fixture `
  --parent-manifest-sha256 $producerParentSha --retuned $beforeReload `
  --reloaded $afterReload --output $verifiedFixtureDerivative
```

```powershell
python -B -m unittest tools.lfm3.ternary.test_real_gguf
cargo test --locked --offline -j 2 -p candle-transformers --lib scale_derivative_replays_the_python_recovery_exchange
```

### Run the frozen raw and GGUF CPU traces

The [7 GiB raw runner](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/run-raw-7g-approved-workers.ps1)
used the approved GenAce worker exception and sealed its first terminal result.
The [7 GiB GGUF runner](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/run-gguf-7g-approved-workers.ps1)
uses `-Lane Gguf` with its own approval and a 2 GiB host reserve. It rehashes
the raw terminal evidence and the [direct raw reference](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cpu-trace-20261130/raw-to-gguf-cpu-handoff-7g.json),
then verifies the live GenAce worker identities against its own preflight
census. Admission refusal leaves the attempt available.

### Verify an owned packed CUDA run offline

Use the [checkout CUDA runner](../../scripts/lfm3/run-gguf-cuda.ps1) from
PowerShell 7.4 or later. Supply the exact local plan and digest, the CUDA
runtime DLL selected by the plan, and an existing evidence directory. The
original [plan and runner](D:/Compact_Evidence/candle/runs/lfm3-single-w3-gguf-cuda-20261130)
remain bound to their historical attempt. Use a new evidence directory for a
separately approved replay. The frozen profile uses a 7 GiB Job cap, 2 GiB
host reserve, and a 16 GiB sampled device-wide VRAM stop threshold.

The [warmed allocation control](D:/Compact_Evidence/candle/runs/lfm3-gguf-cuda-initialized-allocation-20261130/measured-runtime/closeout.json)
uses the checked GGUF allocation order and zero-filled buffers. Its
[inventory review](D:/Compact_Evidence/candle/runs/lfm3-gguf-cuda-initialized-allocation-20261130/measured-runtime/allocation-inventory-review.json)
derives dense F32 sizes from the header and places the packed projection
last, matching the loader. Use the
retained `build-control.cmd` for the pinned MSVC producer. Run
`python -B verify-control.py` in that evidence directory to verify the result.
Bind the loaded DLL paths and SHA-256 values and read the runtime API version
from the selected DLL. That exact `cudart` reports `13040`, while the installed
13.3 headers define `13030`. For a new control, bind its Job cap in both the
plan and the diagnostic's check of the active Windows Job. Use a fresh
evidence directory and admission.

The [8 GiB control](D:/Compact_Evidence/candle/runs/lfm3-gguf-cuda-capacity-8g-prep-20261130/closeout.json)
passed preparation and held the complete warmed set through `invoke-control.ps1`.
Use `verify-control.py --plan-sha256` with the receipt's plan digest in the
evidence directory to recheck the consumed result. The model parity plan
selects its own Job cap and records the actual inference peak.

```powershell
pwsh -NoProfile -File scripts/lfm3/run-gguf-cuda.ps1 `
  -Plan $plan -PlanSha256 $selectedSha -CudaRuntime $cudart `
  -RunDirectory $runDirectory -PrepareOnly
```

`-PrepareOnly` validates the source, executable, supplied runtime DLL, CPU
receipt chain, manifest, command, and limits without claiming an attempt or
taking host or GPU samples. It requires the unchanged-GGUF CPU trace command
from the frozen case and checks the recorded CPU Job command for equality.
Derivative traces use their own proof. A launch separately needs current
authorization and fresh admission. With worker approval, also supply `-WorkerApprovalSha256`
and `-WorkerClassifier`. Put the approval at `$runDirectory/worker-approval.json`.
It uses schema `candle.lfm3.cpu-worker-approval.v1`, scope
`verified-genace-python-only`, and the exact `plan_sha256` and
`classifier_sha256`. Supply the owner-reviewed classifier that implements
`Get-GenAceAdmission` and matches that digest. The runner checks the proof
against the preflight census and rechecks the live workers before launch.

Use `python -B -m tools.lfm3.verify_device_run case --help` to derive a
comparison case from the sealed CPU handoff. Supply the selected CUDA ordinal.
The command preserves the CPU Candle trace, including five positions, eight
probe columns, chunk size four, and the `0.001` tolerance. It changes the
candidate device label to `cuda:<ordinal>`.

Before an approved launch, freeze and hash a `candle.lfm3.device-run-plan.v1`
object with these fields.

| Field | Required record |
| --- | --- |
| `cpu_handoff` | Path and SHA-256 of the verified handoff |
| `gguf_cpu_run` | Bound `plan`, `parity`, `job`, and `log` file records from the same successful GGUF CPU Job |
| `source_receipt`, `executable` | Absolute paths, byte counts, and SHA-256s for the build source receipt and the selected executable |
| `launcher`, `verifier` | The same file record shape for the checkout's bounded launcher and offline device verifier |
| `cuda_runtime_sha256` | Digest of the explicit CUDA runtime DLL |
| `working_directory` | Absolute directory recorded by the bounded launcher |
| `arguments` | The verified GGUF CPU Job arguments followed by `--cuda`, `0` |
| `device` | `ordinal`, `name`, `uuid`, `driver_version`, and `runtime_version`. The runner exposes only the selected UUID at ordinal 0 |
| `limits` | `timeout_seconds`, `max_job_memory_bytes`, `host_reserve_bytes`, `min_gpu_free_bytes`, `max_gpu_used_bytes`, and `max_preflight_age_seconds` for the selected run |

Each GGUF CPU file record contains `path`, `bytes`, and `sha256`. The CPU
command includes `--real-gguf`, `--gguf-manifest-sha256`, and `--check-cache`.
Use positive integer limits in the selected plan.

The runner claims `$runDirectory/inference` only after admission. It saves
`runner.json`, `preflight.json`, `job.json`, `job.log`, `postflight.json`, and
`gpu-samples.json`. If a sample crosses the ceiling, the runner signals the
owned Job and also saves `vram-stop.json` with the triggering sample. The
samples describe total device usage at the recorded times. Packed placement
and byte counts come from the program's report.

For a successful child, `observations.json` uses
`candle.lfm3.device-run-observations.v1` with `plan_sha256`, `job_sha256`,
`pid`, `device`, and `device_memory_samples` containing only in-Job
`observed_at_utc` and `used_bytes` records. For GGUF, its `preflight` also
binds the adjacent `preflight.json` with `host_report_sha256`. It contains
`observed_at_utc`, `available_physical_bytes`, `commit_headroom_bytes`,
`gpu_free_bytes`, and `gpu_sampled_at_utc`. The host report precedes the GPU
sample, and both must fall within the approved age at Job start. A worker
exception adds `worker-admission.json` beside the observations and
`worker_admission_sha256` and `worker_approval_sha256` to the observations.
The verifier reads the approval one directory above the observations.

Run `python -B -m tools.lfm3.verify_device_run verify --help` for the plan,
Job, log, observations, and output arguments. For GGUF it checks the
retained CPU command, the CUDA plan arguments, and the actual CUDA Job
command against the same frozen trace. It extracts the candidate report
from the hashed Job log, checks reset, placement, storage, tied allocation,
and cleanup, then compares it against the CPU report. Keep the first
terminal evidence even when a check fails.

Exercise the model-free acceptance and refusal cases with
`python -B -m unittest tools.lfm3.test_device_run`. Under PowerShell 7, run
`scripts/lfm3/test-monitored-job.ps1 -EvidenceDirectory $freshFixtureDirectory`
for harmless-child completion, child error, VRAM stop, and sampler failure.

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
model, normalized config, tokenizer, frozen cases, runtime, probe and its
local input-verification helpers. Run the CPU fit from the repository root
in a bounded Windows Job. Once the Job exits and its cleanup receipt is
available, seal the CPU fit in a fresh output file.

```powershell
python -B -m tools.lfm3.ffn_sensitivity seal-cpu-run --packed .\cpu-run\out\packed --job .\cpu-run\job.json --output .\cpu-run\cpu-completion.json
```

Supply both that `--packed` directory and `--cpu-completion` file to a
replay. Before loading the teacher, replay checks the CPU terminal, the
report in its log, the bound producer and inputs, and all nine packed files.
It also checks that both runs bind the same model-code and Transformers
files by relative path and digest. Byte-identical copies can live at different
absolute paths.
The [retained CPU/CUDA driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-sensitivity-20261129/run-reference-v4.ps1)
records the historical commands and limits. Its evidence remains tied to
the original source. A new generic replay needs a CPU fit and completion
record that match the current producer. The single-w3 parity packet has its
own admission and uses its existing sidecar.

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
both baselines, and calculate the paired regressions. `compare` takes the
pinned `--tokenizer` and an explicit `--candidate-manifest`. The
[retained development driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-quality-20261129/run-chat-quality.ps1)
and [held-out driver](D:/Compact_Evidence/candle/runs/lfm3-ffn-quality-20261129/run-chat-held-out.ps1)
record the exact assets and Windows Job limits. The
[chat quality status](STATUS.md#lfm3-layer-0-w3-chat-quality) records the
precision decision.

### Bind a new comparison to its launches

Use manifest schema `candle.lfm3.ffn-comparison-inputs.v2`. Record the
`input_lock`, intended `candidate_payload`, and `q4_server` as SHA-256 and
byte-count objects. Set `bindings_sha256.reference` and `bindings_sha256.q4`
to the SHA-256 of each lane's `files` object serialized with
`tools.lfm3.ternary.contract.canonical`. Include the interpreter, evaluator,
transform source, model file, tokenizer, lock, and Q4 server where applicable
in the bound inputs. Use the same frozen bindings for both launches of a lane.

Before launching, record the approved `launch_limits.reference` and
`launch_limits.q4` profiles with positive integer `timeout_seconds` and
`max_job_memory_bytes`. Record the full Python `arguments` array and absolute
`working_directory` for each of `launches.reference`, `launches.reference_repeat`,
`launches.q4`, and `launches.q4_repeat`. Run and verify from the same Candle
checkout. Use `-B -X faulthandler -m
tools.lfm3.ffn_chat_quality reference` or `q4`, with `--split held_out` and
separate option and value arguments. For a retuned reference use
`-B -X faulthandler -m tools.lfm3.ffn_w3_recovery` with the held-out options
and the bound development report and Job terminal.

After the runs, add `terminal` and `bindings` paths relative to the manifest
and the `terminal_identity` and `report` SHA-256 and byte-count objects. The
verifier checks each receipt against the preapproved limits, argument array,
and working directory. It also checks the bound evaluator source digests
against that checkout. Each receipt must record a separate successful Job,
its output path, the combined log digest, and the report digest in that log.
The regrader decodes the tokens, checks their stopping boundary, applies the
frozen answer contract, and recomputes choice loss from the retained margin.
Earlier v1 decisions retain their original evidence and verifier. A new
precision decision requires v2.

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
lock order, the recalculated decision, the `--development-terminal`, and the
payload digest and FP16 scales before loading the model. Report, payload, and
server log destinations must share the same existing run directory and must
be absent before dispatch. The runner stages outputs there and publishes the
report only after the other outputs are complete.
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
Provide `--cases`, `--template`, and `--tokenizer-config` alongside the pinned
tokenizer to both inference commands. They reconstruct both complete prompt
arms and validate the rendered text and token IDs before dispatch.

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
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-packed-fixture | change=document offline conversion and CPU fixture evidence
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-ffn-sensitivity | change=record the production-weight pilot and the independent GGUF comparator
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-ffn-chat-quality | change=record the frozen chat evaluation and comparison commands
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-w3-recovery | change=record parsing-only calibration and the CPU admission gate
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-admission | change=document how to replay the model-free admission command
AI-edited: 2026-11-29 | agent=Codex/root | task=lfm3-real-loader | change=show how to verify and execute the frozen CPU parity packet
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-proof-reseal | change=point verify-only to the corrected frozen CPU packet
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-evaluator-launch-bindings | change=document the approved v2 comparison manifest and runnable evaluator commands
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-sensitivity-replay-admission | change=document sealing and checking the completed CPU sensitivity fit
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-review-source-bindings | change=document exact evaluator and reference-tree bindings
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-cap-admission | change=link the verified process and memory cap pitfall
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-handoff | change=document the offline handoff verifier and exact CPU source
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-device-loader | change=document selected device placement and the frozen CPU source boundary
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-export | change=document the independent pinned CPU bundle
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-bundle-run-proof | change=document the bound Windows CPU inference proof
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-real-gguf-baseline | change=document unchanged payload conversion and offline readback
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-package-review | change=record destination isolation and required manifest provenance
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-native-gguf-admission | change=document the native model-free GGUF check
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cpu-trace | change=document the pinned GGUF CPU trace entry point
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-host-counter-verification | change=document integer-only resource receipt validation
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-frozen-trace-order | change=document ordered launch and retry after admission refusal
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cpu-admission-recheck | change=align launch and offline verification with stock admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-acceptance | change=document the offline CUDA acceptance inputs and evidence contract
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-device-preflight-freshness | change=document the approved preflight window
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-raw-7g | change=point the ordered CPU trace at the resealed raw plan
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-verified-workers | change=document the verified-worker receipt and the separate GGUF launch
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-raw-parity | change=document the GGUF plan bound to the raw Job report
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-cuda | change=document the bounded 4090 runner and GGUF CPU reference
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-recheck | change=route launches through the typed host-counter verifier
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-cuda-stop-evidence | change=document the retained VRAM ceiling sample
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-reproduction | change=document checkout runner inputs, GGUF observation files, and model-free controls
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-scale-derivative | change=document the parent-bound scale record and offline admission
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-gguf-review-cleanup | change=document the frozen CPU command check at CUDA preparation
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange | change=document paired checkpoint exports and the shared synthetic replay
AI-edited: 2026-11-30 | agent=Codex/root | task=lfm3-scale-exchange-intake | change=document verification of separately supplied synthetic producer outputs
