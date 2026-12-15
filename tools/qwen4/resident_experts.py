"""Replay or verify Qwen4's frozen full-input document and code comparison.

This checks the production JSONL stream against the pinned CPU captures.
Hardware ownership, Job limits, wall time and VRAM release require the
independent process receipts. CPU logs already include a 512 MiB expert cache.
"""

import argparse
import json
import struct
from pathlib import Path
from statistics import median

from eval_packet import json_value
from intake import publish_bytes, read_bounded, require, sha256
from verify_hybrid import check_counts, nonnegative


PACKET = "9dec97f4eecc0c1b3358c462b250ca14e8f86c42d545cc85488ccdcd09a5a215"
CPU_LOGS = "aa226526928f61233d072bff39ed5bfea0856dabb581f419e7a84acbedb5fc81"
MIB = 1024 ** 2
RESIDENT = dict(resident_packed_bytes=13_805_625_344, resident_scalar_bytes=163_840_000,
                resident_routed_bytes=12_108_955_648, resident_grid_bytes=33_792,
                resident_dense_bytes=946_405_376)
# These eight complete 12-request reports predate the streaming counters.
# Pin the decoded rows so a missing field in a new run cannot downgrade its checks.
PRE_STREAM_REPORTS = {
    "77f65885a243d7c701b8ca22b7ed6337bd9e897d8607146414d842da76863e12",  # final07
    "930d91ca00a83f445b57230e383600607e07c6cfc7cf482f57804fab15547956",  # final08
    "b41e2265c9a6cd72eecc479674d4d42cb731ac1543365b7f95b46fa5227426da",  # final09
    "2df1b44bdeeceb52c46f0a6350d3d2cea027366573f20fc8d0200ac868028f3c",  # xferfull01
    "2d6b49fa78b0d6a3e425bbd8cf4a88f650516badd662d87cb4b30b3df1d1b96e",  # lens1dozen
    "211080421f655f3a258a8752df26e1092697cdc84c412e65cee95c5759da894c",  # tilecuda2dozen
    "c76634843ec7ecfb8eaaf0498a9925f57cea063379d28c3560b3dd4c4042fc46",  # cited3suite
    "3c52a1981280a863e3636b1c7fe2500be8ec84c9b7687828e71f466fa524e2fa",  # wide1suite
}


def captures(raw):
    lines = raw.splitlines()
    # Only a merged Job log has this trailer. Never skip malformed or extra requests.
    trailer = b"[edge] bounded job report: "
    if lines and lines[-1].startswith(trailer):
        path = lines.pop()[len(trailer):]
        require(path.endswith(b".json") and path[:-5].strip(), "invalid Job report trailer")
    rows = []
    for index, line in enumerate(lines, 1):
        try:
            row = json_value(line.decode("utf8"))
        except ValueError as exc:
            raise ValueError(f"invalid capture on line {index}: {exc}") from exc
        require(isinstance(row, dict), f"expected a JSON object on line {index}")
        rows.append(row)
    require(rows, "empty capture")
    return rows


def reference(folder):
    packet = read_bounded(folder / "quality-frozen.json", MIB)
    require(sha256(packet) == PACKET, "wrong quality packet")
    cases = json_value(packet)["cases"]
    logs = [read_bounded(folder / f"cli-exact-{name}" / "log.txt", MIB) for name in cases]
    require(sha256(b"".join(bytes.fromhex(sha256(log)) for log in logs)) == CPU_LOGS,
            "exact CPU captures changed")
    for (name, case), log in zip(cases.items(), logs):
        cpu, = captures(log)
        doc = read_bounded(folder / f"{name}.txt", MIB)
        require(sha256(doc) == case["doc"], f"{name} document differs")
        yield name, case, cpu, {"prompt": case["question"], "document": doc.decode("utf8")}


def requests(rows):
    return b"".join(json.dumps(row[3], ensure_ascii=False, separators=(",", ":")).encode("utf8") + b"\n"
                    for row in rows)


def work(prompt, generated):
    """The last prefill row and each non-EOS continuation make one decision."""
    chunks = (prompt + 63) // 64 + generated
    rows = prompt + generated
    # A partial last page is replaced on append. Completed pages survive.
    mirrored = prompt + sum(i % 64 + 1 for i in range(prompt, rows))
    return {
        "hashes": chunks, "convolutions": chunks, "q6_heads": generated + 1, "q8_heads": 0,
        "routed_batches": 40 * chunks, "routed_selections": 320 * rows,
        "shared_projections": 120 * chunks, "shared_gate_up_uploads": 40 * chunks,
        "qsa_batches": 10 * chunks, "recurrent_scans": 30 * chunks,
        "gdn_convolutions": 30 * chunks, "residual_projections": 160 * chunks,
        "kv_upload_bytes": 10 * mirrored * 512 * 2 * 4, "dense_projections": 180 * chunks,
    }


def check_dispatch(row, previous, expected, *, historical=False):
    if "device_request" in row or "placement" in row:
        require(row.get("device_request") == "auto", "unexpected placement mode")
        plan = dict(routed_layers=40, total_routed_layers=40,
                    routed_bytes=RESIDENT["resident_routed_bytes"] + RESIDENT["resident_grid_bytes"])
        if not historical:
            plan.update(streamed_layers=0, stream_bytes=0)
        check_counts(row.get("placement"), plan, "full placement")
    stats = row["cuda"]
    initial = stats["before"]
    if previous is None:
        placed = sum(RESIDENT[k] for k in ("resident_packed_bytes", "resident_scalar_bytes", "resident_grid_bytes"))
        check_counts(initial, dict.fromkeys(expected, 0) | {"upload_bytes": placed, "download_bytes": 0}, "initial")
    else:
        require(initial == previous, "non-contiguous CUDA snapshots")
    for phase, runs in (("before", 0), ("first", 1), ("total", 2)):
        counts = {k: initial[k] + runs * n for k, n in expected.items()}
        counts.update(RESIDENT)
        if not historical:
            counts.update(streamed_batches=0, streamed_weight_bytes=0)
        check_counts(stats[phase], counts, phase)
    # Both passes compute the full prompt. Exclude placement and cumulative work
    # on earlier requests without pinning the byte count of a future optimization.
    for field in ("upload_bytes", "download_bytes"):
        before, first, total = (stats[phase].get(field) for phase in ("before", "first", "total"))
        require(all(map(nonnegative, (before, first, total))) and 0 < first - before == total - first,
                f"inconsistent cold replay {field}")
        if field == "upload_bytes":
            require(first - before >= expected["kv_upload_bytes"], "KV upload exceeds total upload")
    return stats["total"]


def check_request(case, cpu, row):
    require(row["device"] == "cuda" and row["gguf_gsq_rco"] is True
            and row["gguf_q4_k_m"] is False and "gguf_ptq1_expert" not in row,
            "expected the base GSQ-RCO CUDA path")
    n = case["n"]
    ids = row["prompt_token_ids"]
    require(len(ids) == n and all(type(i) is int for i in ids)
            and sha256(struct.pack(f"<{n}I", *ids)) == case["ids"], "prompt differs")
    for field in ("prompt_token_ids", "generated_token_ids", "forwarded_positions", "stop_token",
                  "stop_reason", "context_limit", "max_new_tokens", "text", "logits_sha256"):
        require(row[field] == cpu[field], f"CPU mismatch in {field}")
    generated = len(row["generated_token_ids"])
    require(row["text"].strip() == case["expected"] and row["stop_reason"] == "eos"
            and len(row["logits_sha256"]) == generated + 1, "answer or decision count differs")
    document = row["document"]
    require("requested_format" not in document and document["retrieved"] is False
            and document["full_prompt_tokens"] == n
            and document["sources"] == case["sources"]
            and document["included_source_ids"] == list(range(1, case["sources"] + 1))
            and document["cited_source_ids"] == cpu["document"]["cited_source_ids"]
            and not document["citations_outside_prompt"] and not document.get("skipped_for_budget"),
            "source coverage or citation differs")
    profile = row["gguf_profile"]
    replay = profile.get("warm_replay")
    require(row["reset_verified"] is True and isinstance(replay, dict) and nonnegative(replay.get("reset_ms")),
            "missing exact reset replay")
    for name, run in (("first", row), ("reset", replay)):
        steps = run.get("decode_step_ms")
        require(nonnegative(run.get("prefill_ms")) and run["prefill_ms"] > 0
                and isinstance(steps, list) and len(steps) == generated and all(map(nonnegative, steps)),
                f"invalid {name} timing")
    require("prompt_cache" not in row and "expert_cache" not in profile
            and profile["startup_read_bytes"] == cpu["gguf_profile"]["startup_read_bytes"]
            and profile["memory_plan"]["max_chunk_tokens"] == 64
            and row["long_context"]["kv_storage"] == "f32"
            and row["long_context"]["payload_limit_bytes"] == 8 * 1024 ** 3,
            "wrong chunk, KV, authentication or cache mode")
    timing = row["long_context"]
    check_counts(timing, {"prompt_tokens": n, "time_to_first_token_ms": first_token_ms(row)}, "fresh prompt")
    decode_ms = sum(row["decode_step_ms"])
    require(timing.get("prefill_tokens_per_second") == n * 1000 / row["prefill_ms"]
            and decode_ms > 0 and timing.get("decode_tokens_per_second") == generated * 1000 / decode_ms,
            "throughput differs from measured steps")
    check_counts(profile["packed_expert_reads"], {"prefill_bytes": 0, "decode_bytes": 0}, "expert reads")
    check_counts(profile["output_projection"], {"rows": generated + 1, "calls": generated + 1}, "head")
    return work(n, generated)


def first_token_ms(row):
    timings = [row["metadata_ms"], row["shard_authentication_ms"], row["prefill_ms"]]
    require(all(map(nonnegative, timings)), "invalid first-token timing")
    return sum(timings)


def time_ms(row):
    return first_token_ms(row) + sum(row["decode_step_ms"])


def grade(references, rows):
    require(len(references) == len(rows) == 12, "expected exactly twelve requests")
    historical = "streamed_batches" not in rows[0]["cuda"]["before"]
    if historical:
        encoded = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
        require(sha256(encoded.encode("utf8")) in PRE_STREAM_REPORTS,
                "missing expert-streaming counters outside a pinned historical report")
    previous = None
    scores = []
    for i, ((name, case, cpu, _), row) in enumerate(zip(references, rows)):
        expected = check_request(case, cpu, row)
        check_counts(row, {"request_index": i}, "request")
        require((row["shard_authentication_ms"] > 0) == (i == 0)
                and row.get("placement") == rows[0].get("placement"),
                "unexpected model reload or placement change")
        previous = check_dispatch(row, previous, expected, historical=historical)
        scores.append({"case": name, "split": case["split"], "tokens": case["n"],
                       "answer": row["text"], "decisions": len(row["logits_sha256"]),
                       "cpu_ms": time_ms(cpu), "native_ms": time_ms(row),
                       "cpu_prefill_ms": cpu["prefill_ms"], "native_prefill_ms": row["prefill_ms"]})
    def middle(key):
        return median(s[key] for s in scores)
    return {"cases": scores, "exact": len(scores), "decisions": sum(s["decisions"] for s in scores),
            "prefill_speedup": middle("cpu_prefill_ms") / middle("native_prefill_ms"),
            "median_cpu_cold_ms": middle("cpu_ms"), "median_native_one_load_ms": middle("native_ms")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-run", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-requests", type=Path)
    action.add_argument("--verify", type=Path)
    args = parser.parse_args()
    rows = list(reference(args.cpu_run))
    if args.write_requests:
        publish_bytes(args.write_requests, requests(rows))
    else:
        print(json.dumps(grade(rows, captures(read_bounded(args.verify, 4 * MIB))), indent=2))


if __name__ == "__main__":
    main()
