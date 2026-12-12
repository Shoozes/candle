"""Check paired fresh Qwen4 Windows captures independently of historical grades."""

import argparse
import base64
import json
from pathlib import Path

from eval_packet import METADATA_BYTES, VOCAB, json_value, read_capture
from intake import read_bounded, require, sha256


DOC = Path(__file__).resolve().parents[2] / "docs/qwen4"
CAP = 5 * 1024**3
CHUNK = 5


def vocabulary(vocab, config):
    def pinned(path, pin):
        raw = read_bounded(path, pin["bytes"])
        require(sha256(raw) == pin["sha256"], f"tokenizer pin differs for {path}")
        return raw

    ranks = json_value((DOC / "tokenizer.lock.json").read_bytes())["vocabulary"]
    files = json_value((DOC / "sources.lock.json").read_bytes())["artifacts"]
    special = json_value(pinned(config, files["checkpoint/tokenizer_config.json"]))["added_tokens_decoder"]
    result = {}
    for line in pinned(vocab, ranks).splitlines():
        body, rank = line.split()
        result[int(rank)] = base64.b64decode(body, validate=True)
    for i in range(len(result), VOCAB):
        entry = special.get(str(i))
        result[i] = (entry["content"] if entry else f"<|reserved_token_{i}|>").encode()
    return result


def text_geometry():
    fixture = DOC.parents[1] / "tests/fixtures/qwen4/checkpoint-config.json"
    return json_value(fixture.read_bytes())["text_config"]


def expected_dispatch(profile, rows, chunks, *, decisions=None, shared_gate_up=False):
    """Count decoder work independently from head work and one-time weight upload."""
    cfg = text_geometry()
    layers, hidden = cfg["num_hidden_layers"], cfg["hidden_size"]
    vocab, shared = cfg["vocab_size"], cfg["shared_expert_intermediate_size"]
    channels = hidden * cfg["hc_count"]
    order, taps = cfg["ngram_size"], cfg["ple_conv_kernel_size"]
    ple_heads = (order - 1) * cfg["heads_per_ngram"]
    q4 = profile == "q4"
    packed = 3 * layers * shared * hidden // 32 * 34
    packed += vocab * hidden // 32 * 34 if q4 else vocab * hidden // 256 * 210

    # Archived captures predate the projection report and ran a head per chunk.
    head_calls, projected = (chunks, rows) if decisions is None else (decisions, decisions)
    up = 4 * (rows * layers * (2 * hidden + shared) + projected * hidden)
    down = 4 * (rows * layers * (2 * shared + hidden) + projected * vocab)
    # PLE transfers include the convolution history, taps and hash constants.
    up += 4 * channels * (rows + chunks * ((taps - 1) * order + taps))
    up += 4 * (rows + chunks * (order - 1)) + 8 * chunks * (order + 2 * ple_heads)
    down += 4 * (rows * channels + chunks * (order - 1)) + 8 * rows * ple_heads
    result = dict(hashes=chunks, convolutions=chunks, shared_projections=3 * layers * chunks,
                  q8_heads=head_calls if q4 else 0, q6_heads=0 if q4 else head_calls,
                  resident_packed_bytes=packed, upload_bytes=packed + up, download_bytes=down)
    if shared_gate_up:
        result["shared_gate_up_uploads"] = layers * chunks
        result["upload_bytes"] -= 4 * rows * layers * hidden
    return result


def nonnegative(value):
    return type(value) is int and value >= 0


def check_counts(observed, expected, label):
    require(isinstance(observed, dict), f"missing {label} counters")
    for key, count in expected.items():
        value = observed.get(key)
        require(type(value) is int and value == count,
                f"unexpected {label} {key}: expected {count}, found {value}")


def check_measurements(capture, device):
    profile = capture.get("gguf_profile")
    require(isinstance(profile, dict), f"{device} missing GGUF profile")
    replay = profile.get("warm_replay")
    require(capture.get("reset_verified") is True and isinstance(replay, dict)
            and nonnegative(replay.get("reset_ms")), f"{device} missing reset replay")
    decisions = capture.get("logits_sha256")
    require(isinstance(decisions, list) and decisions, f"{device} missing decision rows")
    # Prefill produces the first decision. Each later row costs one cached forward,
    # including a terminal EOS decision even though it isn't returned as text.
    steps = len(decisions) - 1
    for phase, run in (("first", capture), ("reset", replay)):
        times = run.get("decode_step_ms")
        require(nonnegative(run.get("prefill_ms")) and isinstance(times, list)
                and len(times) == steps and all(map(nonnegative, times)),
                f"{device} invalid {phase} timing evidence for {steps} decode steps")
    reads = profile.get("packed_expert_reads")
    require(isinstance(reads, dict) and nonnegative(reads.get("prefill_bytes"))
            and reads["prefill_bytes"] > 0 and nonnegative(reads.get("decode_bytes"))
            and (steps > 0 or reads["decode_bytes"] == 0),
            f"{device} invalid packed expert reads for {steps} decode steps")
    if "expert_cache" not in profile:
        require(not steps or reads["decode_bytes"] > 0, f"{device} missing packed decode reads")
        return
    require(device == "cpu" and capture.get("gguf_q4_k_m") is True, "expert cache requires Q4_K_M CPU")
    check_cache(profile["expert_cache"], reads, len(capture["prompt_token_ids"]), steps)


def check_cache(cache, reads, prompt, steps):
    # A cached decode may hit every expert. Reconcile reads with actual misses.
    require(isinstance(cache, dict)
            and all(nonnegative(cache.get(k)) for k in ("hits", "misses", "evictions", "resident_bytes")),
            "invalid Q4_K_M CPU expert cache")
    cfg = text_geometry()
    # Three Q4_K matrices, each with 144 bytes per 256 weights.
    unit = 3 * cfg["hidden_size"] * cfg["moe_intermediate_size"] // 256 * 144
    resident, remainder = divmod(cache["resident_bytes"], unit)
    require(0 < cache["resident_bytes"] <= 1 << 30 and not remainder
            and resident + cache["evictions"] <= cache["misses"]
            and reads["prefill_bytes"] % unit == 0
            and reads["prefill_bytes"] + reads["decode_bytes"] == cache["misses"] * unit,
            "inconsistent expert cache residency or misses")
    check_counts(cache, {"hit_bytes": cache["hits"] * unit}, "expert cache")
    per_row = cfg["num_hidden_layers"] * cfg["num_experts_per_tok"]
    decode_hits = per_row * steps - reads["decode_bytes"] // unit
    prefill_hits = cache["hits"] - decode_hits
    prefill_requests = reads["prefill_bytes"] // unit + prefill_hits
    require(reads["prefill_bytes"] >= per_row * unit
            and decode_hits >= 0 and 0 <= prefill_hits <= per_row * max(0, prompt - CHUNK)
            and per_row * ((prompt + CHUNK - 1) // CHUNK) <= prefill_requests <= per_row * prompt,
            "inconsistent expert cache requests")


def check_backend(capture, device, profile, tokens, *, require_shared_gate_up=False):
    require(device in ("cpu", "cuda") and capture["device"] == device, "wrong backend")
    prompt = capture.get("prompt_token_ids")
    require(isinstance(prompt, list) and prompt and all(type(i) is int and 0 <= i < VOCAB for i in prompt),
            "bad prompt IDs")
    check_measurements(capture, device)
    require(profile in ("q4", "gsq") and capture["gguf_q4_k_m"] is (profile == "q4")
            and capture.get("gguf_gsq_rco", False) is (profile == "gsq")
            and "gguf_ptq1_expert" not in capture, "unexpected GGUF profile")
    ids = capture["generated_token_ids"]
    require(all(type(i) is int and i in tokens for i in ids), "bad generated ID")
    decoded = b"".join(tokens[i] for i in ids).decode("utf-8", errors="replace")
    require(decoded == capture["text"], "generated text differs from the pinned vocabulary")
    decisions = len(capture["logits_sha256"])
    chunks = (len(prompt) + CHUNK - 1) // CHUNK + decisions - 1
    rows = len(prompt) + decisions - 1
    measurements = capture["gguf_profile"]
    decision_only = "output_projection" in measurements
    if decision_only:
        cfg = text_geometry()
        check_counts(measurements["output_projection"], dict(
            calls=decisions, rows=decisions, input_bytes=4 * decisions * cfg["hidden_size"],
            output_bytes=4 * decisions * cfg["vocab_size"]), f"{device} output projection")
    if device == "cpu":
        require("cuda" not in capture, "unexpected GPU activity")
        return
    dispatch = capture.get("cuda")
    require(isinstance(dispatch, dict), "missing CUDA dispatch")
    first, total = dispatch.get("first"), dispatch.get("total")
    require(isinstance(first, dict) and isinstance(total, dict), "incomplete CUDA dispatch")
    shared_gate_up = "shared_gate_up_uploads" in first
    require(shared_gate_up == ("shared_gate_up_uploads" in total), "incomplete shared gate/up counters")
    require(shared_gate_up or not require_shared_gate_up, "missing shared gate/up upload count")
    for phase, runs in (("first", 1), ("total", 2)):
        expected = expected_dispatch(profile, rows * runs, chunks * runs,
                                     decisions=decisions * runs if decision_only else None,
                                     shared_gate_up=shared_gate_up)
        check_counts(dispatch[phase], expected, phase)


def check_pair(cpu, cuda, profile, context, budget, tokens, *,
               require_output_projection=False, require_shared_gate_up=False):
    require(1 <= budget <= 32 and 1 <= context <= 512, "invalid practical range")
    expected_ids = None
    reports = []
    for stem, device in [(cpu, "cpu"), (cuda, "cuda")]:
        log = read_bounded(stem.with_suffix(".log"), METADATA_BYTES)
        capture, = [json_value(line) for line in log.splitlines() if line.startswith(b"{")]
        check_backend(capture, device, profile, tokens, require_shared_gate_up=require_shared_gate_up)
        measurements = capture["gguf_profile"]
        require("expert_cache" not in measurements, "paired comparison requires the CPU expert cache off")
        require(not require_output_projection or "output_projection" in measurements,
                f"{device} missing output projection")
        if expected_ids is None:
            expected_ids = capture["prompt_token_ids"]
        job = read_bounded(stem.with_suffix(".job.json"), METADATA_BYTES)
        raw = read_bounded(stem.with_suffix(".f32"), VOCAB * 4 * budget)
        # Reuse the finite-row, greedy, EOS, Job and file checks. The two
        # captures are independently read here, without issuing a quality grade.
        identity = {"format": "gsq_rco" if profile == "gsq" else "q4_k_m",
                    "prefill_chunk_tokens": CHUNK, "executable_name": device + ".exe"}
        files = {"log_sha256": sha256(log), "job_sha256": sha256(job), "logits_sha256": sha256(raw)}
        case = {"id": stem.name, "max_new_tokens": budget, "expected": "", "rule": "literal"}
        evidence, rows = read_capture(stem.parent, case, expected_ids, context, CAP, teacher=False,
                                      runner={"identity": identity, "cases": {stem.name: files}})
        del rows
        reports.append((evidence, capture))
    (left, a), (right, b) = reports
    require(("output_projection" in a["gguf_profile"]) == ("output_projection" in b["gguf_profile"]),
            "incomplete pair of output projection reports")
    require(left["logits_sha256"] == right["logits_sha256"], "decision logits differ")
    # Both backends use the same CPU loader for routed experts.
    for stage in ("prefill_bytes", "decode_bytes"):
        require(a["gguf_profile"]["packed_expert_reads"][stage]
                == b["gguf_profile"]["packed_expert_reads"][stage],
                f"CPU and CUDA packed expert reads differ for {stage}")
    for key in ("generated_token_ids", "text", "stop_token", "stop_reason", "forwarded_positions"):
        require(a[key] == b[key], f"CPU and CUDA differ for {key}")
    if context == 512:
        require(len(expected_ids) == 480 and len(a["generated_token_ids"]) == 32, "incomplete long case")
    result = {"profile": profile, "context": context, "prompt": len(expected_ids),
              "generated": len(a["generated_token_ids"]), "stop": a["stop_reason"],
              "logits_sha256": left["logits_sha256"], "cuda": b["cuda"]["first"],
              "peak_job_bytes": [left["peak_job_memory_bytes"], right["peak_job_memory_bytes"]]}
    if "output_projection" in a["gguf_profile"]:
        result["output_projection"] = {c["device"]: c["gguf_profile"]["output_projection"] for c in (a, b)}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cpu", "cuda", "vocab", "config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile", choices=("q4", "gsq"), required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--require-output-projection", action="store_true",
                        help="Require projection counters on both captures for current builds")
    parser.add_argument("--require-shared-gate-up", action="store_true",
                        help="Require the shared CUDA input upload counters")
    args = parser.parse_args()
    print(json.dumps(check_pair(args.cpu, args.cuda, args.profile, args.context, args.budget,
                                vocabulary(args.vocab, args.config),
                                require_output_projection=args.require_output_projection,
                                require_shared_gate_up=args.require_shared_gate_up), sort_keys=True))
