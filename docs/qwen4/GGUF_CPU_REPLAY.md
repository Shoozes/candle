# Qwen4 GGUF CPU replay

The full GGUF CPU implementation is published at Candle `501c574c`
(tree `a03bff3aa53816375221d75daa550a9febdc7566`). Run it from the
original checkout with that runtime source and its pinned `Cargo.lock`.
Use native Windows PowerShell 7, Rust/Cargo 1.97.1 x64 MSVC, MSVC
14.44.35207 and SDK 10.0.26100.0.
[Exact Windows CPU replay](D:/Compact_Evidence/candle/runs/qwen4-published-reference-replay-retry-20261206/verification.json)
· [Historical full trace](D:/Compact_Evidence/candle/runs/qwen4-gguf-contract-20261205/verification.json)
· [Published runtime source binding](D:/Compact_Evidence/candle/runs/qwen4-scoped-cpu-publish-20261206/publication-closeout.json).

## Inputs

- The authenticated three-part Q4_K_M split at ggml-org Qwen4-35B-A3B-GGUF
  `06c1bf24df22f0045948928730f4ac8169a81f30`. The full loader checks the
  three file hashes before reading weights.
- The bit-exact ggml reference packet in
  `D:/Compact_Evidence/candle/runs/qwen4-gguf-integrate-20261205`, including
  `reference-control` and `reference-decision`. Each instance has the prompt
  IDs, F32 vocabulary rows, layer-major U32 expert IDs and F32 expert weights.
  The packet was produced by pinned llama.cpp `59b716523f1ba73be12a9f0f51eb4c072b7fa523`,
  with its aligned Windows AVX2 CPU backend.
  [Original reference and asset receipt](D:/Compact_Evidence/candle/runs/qwen4-gguf-integrate-20261205/verification.json).
- The [layer 4–7 reference packet](D:/Compact_Evidence/candle/runs/qwen4-gguf-layers4-7-20261205/verification.json)
  for the existing prefix regression.
- The retained Windows Job runner with SHA-256 below.

## Commands

From the original repository root, use the pinned toolchain and its locked
offline cache. Set `QWEN4_Q4KM_SPLIT` to the directory containing the three
verified model parts.

```powershell
$env:QWEN4_GGUF_PARITY_REFERENCE = 'D:/Compact_Evidence/candle/runs/qwen4-gguf-integrate-20261205'
$env:QWEN4_GGUF_SECOND_QSA_REFERENCE = 'D:/Compact_Evidence/candle/runs/qwen4-gguf-layers4-7-20261205'
$env:QWEN4_GGUF_QSA_REFERENCE = 'D:/Compact_Evidence/candle/runs/qwen4-gguf-qsa-20261205/text-reference'
$env:QWEN4_GGUF_PART_PINS = 'D:/Compact_Evidence/candle/runs/qwen4-gguf-decoder-20261205/part-pins.json'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:HF_HUB_OFFLINE = '1'
$env:RAYON_NUM_THREADS = '4'
$runner = 'D:/Compact_Evidence/candle/runs/qwen38-27b-text-preflight-20261127/artifacts/windows_job_runner.py'
if ((Get-FileHash -LiteralPath $runner).Hash -ne '6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9') {
    throw 'Pinned Job runner changed'
}
$built = cargo test --release --locked --offline -j 2 -p candle-transformers --lib --no-run --message-format=json
if ($LASTEXITCODE) { throw 'CPU test build failed' }
$bins = @($built | ForEach-Object {
    $item = $_ | ConvertFrom-Json
    if ($item.executable -and $item.target.name -eq 'candle_transformers' -and $item.profile.test) {
        $item.executable
    }
})
if ($bins.Count -ne 1) { throw 'Expected one candle-transformers test binary' }
$cases = @(
    'models::qwen4::gguf_text::tests::released_gguf_text_matches_pinned_rows_and_routing_after_reset'
    'models::qwen4::gguf_prefix::tests::released_gguf_decoder_rolls_back_final_block'
    'models::qwen4::gguf_prefix::tests::released_gguf_prefix_runs_through_second_qsa'
)
$output = Join-Path (Get-Location) ('artifacts/qwen4-gguf-replay-' + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $output -Force | Out-Null
foreach ($case in $cases) {
    $report = Join-Path $output ($case.Split(':')[-1] + '.job.json')
    & python -B $runner --bounded --timeout-seconds 180 --job-memory-bytes 5368709120 --minimum-available-memory-bytes 7516192768 --active-process-limit 8 --report $report -- $bins[0] --exact $case --ignored --nocapture --test-threads=1
    if ($LASTEXITCODE) { throw "Replay failed for $case" }
}
```

The 6- and 30-token cases use five-token chunks, including the final singleton
for the control. Every 248,320-wide logit row, each layer's ordered expert IDs
and routing weights, and the final cache snapshot after reset must match
bit-for-bit. The terminal refusal occurs after finite vocabulary logits are
available. It and the late expert-budget refusal preserve the live state and
the valid continuation. Early admission failures leave the read-attempt counts
unchanged. The layers 4–7 test also preserves exact output and reset across its
three schedules within the archived fixture's cache tolerance.
