"""Verify frozen Qwen4 BF16 captures and grade one compression split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys
import unicodedata

from intake import publish_bytes, read_bounded, reject_constant, require, sha256, unique_object


VOCAB = 248320
STOP_IDS = (248044, 248046)
METADATA_BYTES = 256 * 1024
SPLITS = ("calibration", "holdout")
PREFILL_CHUNK = 5
Q8_LAYER_BYTES = 1_114_112
CAPTURE_DIGESTS = ("log_sha256", "logits_sha256", "job_sha256")
SELECTION_SCHEMA = "candle.qwen4.candidate-selection.v1"
CANDIDATE_SCHEMA = "candle.qwen4.candidate-eval.v2"
HOLDOUT_SCHEMA = "candle.qwen4.candidate-eval.v3"
PTQ1_EXPERT_90_SHA = "2bb7268acabfec7a1ae486a3cfdab6540506eaf2f2348dd503381cb47eed099f"
PTQ1_EXPERT_103_LOCK = Path(__file__).resolve().parents[2] / "docs/qwen4/ptq1-expert-103.lock.json"
PTQ1_EXPERT_103 = json.loads(PTQ1_EXPERT_103_LOCK.read_bytes())


def json_value(raw):
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def packet_cases(packet_path, digest, split):
    require(split in SPLITS, f"Unsupported evaluation split: {split}")
    raw = read_bounded(packet_path, METADATA_BYTES)
    require(sha256(raw) == digest, "Frozen evaluation packet digest differs")
    packet = json_value(raw)
    require(packet["schema"] == "candle.qwen4.compression-eval.v1", "Unknown evaluation schema")
    pin = packet["splits"][split]
    require(pin["path"] == f"{split}.json", "Unexpected split filename")
    cases_raw = read_bounded(packet_path.with_name(pin["path"]), METADATA_BYTES)
    require(sha256(cases_raw) == pin["sha256"], f"Frozen {split} split digest differs")
    cases = json_value(cases_raw)
    expected = [case["id"] for case in cases]
    require(expected and expected == pin["ids"] and len(set(expected)) == len(expected),
            f"{split} case membership differs")
    for case_id in expected:
        require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", case_id), f"Invalid case ID: {case_id}")
    other_ids = {case_id for name, item in packet["splits"].items() if name != split
                 for case_id in item["ids"]}
    require(not set(expected) & other_ids, "Evaluation case appears in multiple splits")
    ids_path = packet_path.with_name(f"{split}-prompt-ids.json")
    reference_raw = read_bounded(ids_path, METADATA_BYTES)
    reference = json_value(reference_raw)
    require(reference["packet_sha256"] == digest and reference["split_sha256"] == pin["sha256"],
            "Publisher tokenizer reference is for a different packet")
    require(reference["tokenizer"]["vocabulary_size"] == VOCAB, "Wrong reference vocabulary width")
    require(reference["tokenizer"]["model_revision"] == packet["assets"]["model_revision"]
            and reference["tokenizer"]["vocabulary_sha256"] == packet["assets"]["vocab_sha256"],
            "Publisher tokenizer identity differs")
    require(set(reference["ids"]) == set(expected), "Publisher prompt ID membership differs")
    for case in cases:
        require(sha256(case["prompt"].encode("utf-8")) == case["prompt_utf8_sha256"],
                f"{case['id']}: frozen prompt bytes differ")
        require(len(reference["ids"][case["id"]]) == case["prompt_positions"],
                f"{case['id']}: frozen prompt position count differs")
    return packet, cases, reference["ids"], sha256(reference_raw)


def normalized(text, rule):
    text = unicodedata.normalize("NFC", text).strip()
    if rule == "literal":
        return text
    require(rule == "word", f"Unknown evaluation rule: {rule}")
    return text.casefold().removesuffix(".")


def q8_layers(value):
    return (isinstance(value, dict) and set(value) in ({"39"}, {"38", "39"})
            and all(type(size) is int and size == Q8_LAYER_BYTES for size in value.values()))


def q8_profile(capture, prompt_tokens, decision_count, stem):
    # Earlier single-layer captures reported dispatches without a layer map.
    # Keep those receipts replayable without equating them with an explicit map.
    layer_bytes = None
    if "persisted_q8_layer_bytes" in capture:
        layer_bytes = capture["persisted_q8_layer_bytes"]
        require(q8_layers(layer_bytes), f"{stem}: unsupported persisted Q8 layer byte map")
    layers = 1 if layer_bytes is None else len(layer_bytes)
    forwards = (prompt_tokens + PREFILL_CHUNK - 1) // PREFILL_CHUNK + decision_count - 1
    require(capture["packed_shared_down_matmuls"] == layers * forwards,
            f"{stem}: packed dispatch count differs from the persisted Q8 profile")
    return {"format": "persisted_q8", "layer_bytes": layer_bytes}


def read_capture(directory, case, prompt_ids, context, job_bytes, *, teacher, runner=None,
                 allow_legacy_ptq1=False):
    stem = directory / case["id"]
    log_raw = read_bounded(stem.with_suffix(".log"), METADATA_BYTES)
    reports = [json_value(line) for line in log_raw.decode("utf-8-sig").splitlines()
               if line.startswith("{")]
    require(len(reports) == 1, f"{stem}: expected one complete native capture")
    capture = reports[0]
    require(capture["prompt_token_ids"] == prompt_ids, f"{stem}: prompt token IDs differ")
    budget = case["max_new_tokens"]
    require(0 < budget <= context and capture["max_new_tokens"] == budget
            and len(prompt_ids) + budget <= context and capture["context_limit"] == context,
            f"{stem}: generation budget or bounded context differs")
    persisted = capture["persisted_q8_shared_down"]
    gguf = capture.get("gguf_q4_k_m")
    gsq = capture.get("gguf_gsq_rco", False)
    ptq1 = "gguf_ptq1_expert" in capture
    # The original single-layer Q8 capture predates the GGUF mode flag.
    if ("gguf_q4_k_m" not in capture and persisted is True
            and "persisted_q8_layer_bytes" not in capture):
        gguf = False
    dispatches = capture["packed_shared_down_matmuls"]
    require(type(dispatches) is int and dispatches >= 0, f"{stem}: invalid packed dispatch count")
    require(type(gsq) is bool and (not gsq or (gguf is False and persisted is False)),
            f"{stem}: ambiguous GSQ-RCO capture format")
    require(not ptq1 or (gsq and not teacher), f"{stem}: ambiguous PTQ1_0 capture format")
    if teacher:
        require(persisted is False and gguf is False and not gsq and dispatches == 0,
                f"{stem}: teacher capture is not the BF16 path")
    else:
        require((persisted is False and (gguf is True or gsq) and dispatches == 0)
                or (persisted is True and gguf is False and dispatches > 0),
                f"{stem}: candidate capture is not a qualified packed mode")
        require(not gsq or runner is not None, f"{stem}: GSQ-RCO requires a sealed runner profile")
        mode = "gsq_rco_ptq1" if ptq1 else "gsq_rco" if gsq else "q4_k_m" if gguf else "persisted_q8"
        if runner is not None:
            admitted = runner["identity"]
            require(mode == admitted["format"], f"{stem}: format differs from the runner profile")
            if gguf or gsq:
                require(capture["gguf_profile"]["memory_plan"]["max_chunk_tokens"]
                        == admitted["prefill_chunk_tokens"],
                        f"{stem}: runtime chunk limit differs from the runner profile")
    if persisted is False:
        require("persisted_q8_layer_bytes" not in capture,
                f"{stem}: persisted Q8 layer bytes reported without a packed sidecar")
    generated, eos = capture["generated_token_ids"], capture["stop_token"]
    require(all(type(i) is int and 0 <= i < VOCAB and i not in STOP_IDS for i in generated),
            f"{stem}: generated IDs contain invalid or terminal tokens")
    if eos is None:
        require(capture["stop_reason"] == "max_new_tokens" and len(generated) == budget,
                f"{stem}: invalid generation budget stop")
        decisions = list(generated)
    else:
        require(type(eos) is int and eos in STOP_IDS
                and capture["stop_reason"] == "eos" and len(generated) < budget,
                f"{stem}: invalid EOS stop")
        decisions = [*generated, eos]
    require(capture["forwarded_positions"] == len(prompt_ids) + len(decisions) - 1,
            f"{stem}: forwarded position count differs")

    width = VOCAB * 4
    raw = read_bounded(stem.with_suffix(".f32"), width * budget)
    require(len(raw) == width * len(decisions), f"{stem}: missing or excess full logits rows")
    rows = []
    for pos, (chosen, digest) in enumerate(zip(decisions, capture["logits_sha256"], strict=True)):
        row_bytes = raw[pos * width : (pos + 1) * width]
        require(sha256(row_bytes) == digest, f"{stem}: logits digest differs at decision {pos + 1}")
        row = struct.unpack(f"<{VOCAB}f", row_bytes)
        require(all(map(math.isfinite, row)), f"{stem}: nonfinite logits at decision {pos + 1}")
        require(max(range(VOCAB), key=row.__getitem__) == chosen,
                f"{stem}: greedy argmax differs at decision {pos + 1}")
        rows.append(row)

    job_raw = read_bounded(stem.with_suffix(".job.json"), METADATA_BYTES)
    job = json_value(job_raw)
    require(all(type(job[key]) is int and job[key] == 0 for key in ("child_exit_code", "runner_exit_code"))
            and job["cleanup_verified"] is True and job["timed_out"] is False and job["cleanup_forced"] is False
            and job["job_processes"]["active_after_wait"] == [],
            f"{stem}: missing successful Job and cleanup evidence")
    memory_limit = job["limits"]["job_memory_bytes"]
    peak_memory = job["peak_job_memory_bytes"]
    require(type(memory_limit) is int and memory_limit == job_bytes
            and type(peak_memory) is int and 0 < peak_memory <= job_bytes,
            f"{stem}: Job memory evidence differs from the frozen cap")
    evidence = {
        "text": capture["text"], "decision_ids": decisions, "stop_reason": capture["stop_reason"],
        "correct": normalized(capture["text"], case["rule"]) == normalized(case["expected"], case["rule"]),
        "log_sha256": sha256(log_raw), "logits_sha256": sha256(raw), "job_sha256": sha256(job_raw),
        "peak_job_memory_bytes": peak_memory,
    }
    if ptq1:
        stats = capture["gguf_ptq1_expert"]
        require(isinstance(stats, dict) and stats.get("identity") == admitted.get("ternary_expert")
                and valid_ptq1_expert(stats.get("identity"), historical=allow_legacy_ptq1),
                f"{stem}: PTQ1_0 expert identity differs")
        has_route_rows = not allow_legacy_ptq1 or any(
            f"{phase}_route_rows" in stats for phase in ("prefill", "decode")
        )
        dispatches_by_stage, route_rows = {}, {}
        for phase, limit in (("prefill", len(prompt_ids)), ("decode", len(decisions) - 1)):
            count = stats.get(f"{phase}_dispatches")
            require(type(count) is int and 0 <= count <= limit,
                    f"{stem}: invalid PTQ1_0 {phase} dispatch count")
            dispatches_by_stage[phase] = count
            if has_route_rows:
                selected = stats.get(f"{phase}_route_rows")
                require(type(selected) is int and 0 <= selected <= limit,
                        f"{stem}: invalid PTQ1_0 {phase} route-row count")
                require(count <= selected, f"{stem}: PTQ1_0 {phase} calls exceed routed rows")
                # Reproduce sealed archives under the checks that admitted them.
                if not allow_legacy_ptq1:
                    require(not selected or count > 0,
                            f"{stem}: PTQ1_0 {phase} selected rows have no successful packed calls")
                    if phase == "decode":
                        require(count == selected,
                                f"{stem}: PTQ1_0 decode requires one packed call per routed row")
                route_rows[phase] = selected
        evidence["ptq1_natural_dispatches"] = dispatches_by_stage
        if has_route_rows:
            evidence["ptq1_route_rows"] = route_rows
    if not teacher:
        profile = (q8_profile(capture, len(prompt_ids), len(decisions), stem)
                   if persisted else {"format": mode})
        if ptq1:
            profile["ternary_expert"] = admitted["ternary_expert"]
        if runner is not None:
            require(not persisted or profile["layer_bytes"] == admitted["layer_bytes"],
                    f"{stem}: persisted Q8 layers differ from the runner profile")
            observed = runner["cases"][case["id"]]
            require(job.get("command_executable") == admitted["executable_name"],
                    f"{stem}: Job executable differs from the runner profile")
            require(all(evidence[key] == observed[key] for key in CAPTURE_DIGESTS),
                    f"{stem}: capture bytes differ from the runner receipt")
        evidence["candidate_profile"] = profile
    return evidence, rows


def sealed_json(path, digest, label):
    raw = read_bounded(path, METADATA_BYTES)
    require(sha256(raw) == digest, f"{label} digest differs")
    return json_value(raw)


def candidate_identity_digest(identity):
    return sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())


def selection_receipt(packet_digest, calibration_path, calibration_digest):
    calibration = sealed_json(calibration_path, calibration_digest, "Calibration verdict")
    require(isinstance(calibration, dict)
            and calibration.get("schema") == CANDIDATE_SCHEMA
            and calibration.get("split") == "calibration"
            and calibration.get("packet_sha256") == packet_digest
            and calibration.get("holdout_pass", False) is None,
            "Selection requires a current calibration verdict for this packet")
    identity = calibration.get("candidate_identity")
    require(isinstance(identity, dict) and identity, "Calibration verdict lacks a candidate identity")
    return {
        "schema": SELECTION_SCHEMA,
        "packet_sha256": packet_digest,
        "calibration_verdict_sha256": calibration_digest,
        "candidate_identity_sha256": candidate_identity_digest(identity),
    }


def check_holdout_selection(packet_digest, identity, selection_path, selection_digest, calibration_path):
    require(selection_path is not None and selection_digest is not None and calibration_path is not None,
            "Selection-bound holdout requires a sealed selection and its calibration verdict")
    selection = sealed_json(selection_path, selection_digest, "Selection receipt")
    require(isinstance(selection, dict) and selection.get("schema") == SELECTION_SCHEMA
            and selection.get("packet_sha256") == packet_digest,
            "Selection receipt is malformed or for a different packet")
    expected = selection_receipt(packet_digest, calibration_path, selection.get("calibration_verdict_sha256"))
    require(selection == expected, "Selection receipt differs from the authenticated calibration verdict")
    require(candidate_identity_digest(identity) == expected["candidate_identity_sha256"],
            "Holdout candidate identity differs from the calibration selection")
    return expected


def valid_ptq1_expert(value, *, historical=False):
    if not (isinstance(value, dict) and set(value) == {"layer", "expert", "sha256"}
            and type(value["layer"]) is int and value["layer"] == 39
            and type(value["expert"]) is int and isinstance(value["sha256"], str)):
        return False
    if value["expert"] == 90:
        return (re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) is not None
                if historical else value["sha256"] == PTQ1_EXPERT_90_SHA)
    return (value["expert"] == PTQ1_EXPERT_103["expert"]
            and value["layer"] == PTQ1_EXPERT_103["layer"]
            and value["sha256"] == PTQ1_EXPERT_103["ptq1_sha256"])


def candidate_receipt(path, digest, packet_digest, split, cases, context, bounds, *, historical=False):
    receipt = sealed_json(path, digest, "Candidate runner receipt")
    require(receipt["schema"] == "candle.qwen4.candidate-run.v1"
            and receipt["packet_sha256"] == packet_digest and receipt["split"] == split,
            "Candidate runner receipt is for a different packet or split")
    identity = receipt["identity"]
    mode = identity["format"]
    require(mode in ("q4_k_m", "persisted_q8", "gsq_rco", "gsq_rco_ptq1"), "Unsupported candidate format")
    require(q8_layers(identity.get("layer_bytes")) if mode == "persisted_q8"
            else "layer_bytes" not in identity, "Unsupported candidate layer profile")
    require(valid_ptq1_expert(identity.get("ternary_expert"), historical=historical) if mode == "gsq_rco_ptq1"
            else "ternary_expert" not in identity, "Unsupported PTQ1_0 expert identity")
    require(type(identity["context_limit"]) is int and identity["context_limit"] == context
            and type(identity["prefill_chunk_tokens"]) is int
            and identity["prefill_chunk_tokens"] == min(PREFILL_CHUNK, context)
            and bounds.get("cache_chunk_tokens") == PREFILL_CHUNK,
            "Candidate context or chunk size differs from the frozen packet")
    for key, width in (("source_tree", 40), ("binary_sha256", 64), ("asset_pins_sha256", 64)):
        value = identity[key]
        require(isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{width}}}", value),
                f"Invalid candidate {key}")
    executable = identity["executable_name"]
    require(isinstance(executable, str) and re.fullmatch(r"[A-Za-z0-9_.-]+\.exe", executable),
            "Invalid candidate executable name")
    identity_sha256 = candidate_identity_digest(identity)
    observed = receipt["cases"]
    require(isinstance(observed, dict) and set(observed) == {case["id"] for case in cases},
            "Candidate runner case membership differs")
    for case_id, capture in observed.items():
        require(capture["identity_sha256"] == identity_sha256,
                f"{case_id}: candidate identity differs within {split}")
    return receipt


def common_history(teacher, candidate, teacher_rows, candidate_rows):
    results = []
    for step, (a, b) in enumerate(zip(teacher_rows, candidate_rows)):
        differences = [a_i - b_i for a_i, b_i in zip(a, b, strict=True)]
        first = teacher["decision_ids"][step]
        second = candidate["decision_ids"][step]
        results.append({
            "decision": step + 1, "compared_logits": len(differences),
            "max_abs_error": max(map(abs, differences)),
            "rmse": math.sqrt(math.fsum(d * d for d in differences) / len(differences)),
            "teacher_id": first, "candidate_id": second,
        })
        if first != second:
            break
    return results


def evaluate(packet_path, packet_digest, split, candidate=None, teacher_digest=None, *,
             runner_path=None, runner_digest=None, legacy_path=None, legacy_digest=None,
             selection_path=None, selection_digest=None, calibration_path=None):
    packet, cases, tokens, ids_digest = packet_cases(packet_path, packet_digest, split)
    bounds = packet["teacher"]
    context, job_bytes = bounds["total_context_positions"], bounds["job_bytes"]
    teacher_dir = packet_path.parent / split
    if candidate is not None:
        frozen = read_bounded(packet_path.with_name(f"{split}-teacher.json"), METADATA_BYTES)
        require(sha256(frozen) == teacher_digest,
                f"{split} teacher captures differ from the verified receipt")

    baselines = {}
    for case in cases:
        name = case["id"]
        teacher, _ = read_capture(teacher_dir, case, tokens[name], context, job_bytes, teacher=True)
        baselines[name] = teacher
    teacher_correct = sum(item["correct"] for item in baselines.values())
    receipt = {
        "schema": "candle.qwen4.teacher-eval.v1",
        "packet_sha256": packet_digest, "split": split, "prompt_ids_sha256": ids_digest,
        "correct": teacher_correct, "cases": baselines,
    }
    if candidate is None:
        return receipt
    require(json_value(frozen) == receipt,
            f"{split} teacher captures differ from the verified receipt")

    require(runner_path is not None or legacy_path is not None,
            "Candidate grading requires a frozen runner receipt or an explicit historical replay")
    historical = sealed_json(legacy_path, legacy_digest, "Historical verdict") if legacy_path is not None else None
    selected_holdout = split == "holdout"
    if legacy_path is not None:
        require(isinstance(historical, dict), "Historical replay requires a verdict object")
        selected_holdout = selected_holdout and historical.get("schema") == HOLDOUT_SCHEMA
        expected_schema = CANDIDATE_SCHEMA if runner_path is not None else "candle.qwen4.candidate-eval.v1"
        if selected_holdout and runner_path is not None:
            expected_schema = HOLDOUT_SCHEMA
        require(historical.get("schema") == expected_schema,
                "Historical replay requires a matching verdict schema and runner receipt mode")
    require(selected_holdout or all(arg is None for arg in (selection_path, selection_digest, calibration_path)),
            "A calibration selection applies only to selection-bound holdout")
    runner = (candidate_receipt(runner_path, runner_digest, packet_digest, split, cases, context, bounds,
                                historical=historical is not None)
              if runner_path is not None else None)
    selection = (check_holdout_selection(packet_digest, runner["identity"], selection_path, selection_digest,
                                         calibration_path) if selected_holdout else None)
    comparisons = {}
    candidate_profile = None
    for case in cases:
        name = case["id"]
        # Keep only one case's full rows resident and recheck the teacher on readback.
        teacher, teacher_rows = read_capture(teacher_dir, case, tokens[name], context, job_bytes,
                                             teacher=True)
        require(teacher == baselines[name], f"{name}: teacher capture changed during grading")
        result, rows = read_capture(candidate, case, tokens[name], context, job_bytes,
                                    teacher=False, runner=runner, allow_legacy_ptq1=historical is not None)
        profile = result.pop("candidate_profile")
        if candidate_profile is None:
            candidate_profile = profile
        require(profile == candidate_profile, f"{name}: candidate profile differs within {split}")
        comparisons[name] = {
            **result, "common_history": common_history(teacher, result, teacher_rows, rows),
        }
    candidate_correct = sum(item["correct"] for item in comparisons.values())
    regressions = [name for name, item in baselines.items()
                   if item["correct"] and not comparisons[name]["correct"]]
    verdict = {
        "schema": "candle.qwen4.candidate-eval.v1",
        "packet_sha256": packet_digest, "split": split, "teacher_receipt_sha256": teacher_digest,
        "candidate_profile": candidate_profile,
        "teacher_correct": teacher_correct, "candidate_correct": candidate_correct,
        "regressions": regressions,
        "holdout_pass": teacher_correct >= 2 and not regressions and candidate_correct >= teacher_correct
                        if split == "holdout" else None,
        "cases": comparisons,
    }
    if runner is not None:
        verdict["schema"] = CANDIDATE_SCHEMA
        verdict["candidate_receipt_sha256"] = runner_digest
        verdict["candidate_identity"] = runner["identity"]
    if selection is not None:
        verdict["schema"] = HOLDOUT_SCHEMA
        verdict["selection_receipt_sha256"] = selection_digest
        verdict["calibration_verdict_sha256"] = selection["calibration_verdict_sha256"]
    # Older archives predate the dispatch gate and are only reproduced as history.
    if (candidate_profile["format"] == "gsq_rco_ptq1"
            and not any(count for case in comparisons.values() for count in case["ptq1_natural_dispatches"].values())
            and (historical is None or "ptq1_usage" in historical)):
        verdict["ptq1_usage"] = "unexercised"
        if split == "holdout":
            verdict["holdout_pass"] = False
    if historical is None:
        return verdict
    # Early v1 verdicts predate the candidate profile field.
    if "candidate_profile" not in historical:
        verdict.pop("candidate_profile")
    require(historical == verdict, "Historical verdict does not match the retained captures")
    return {"schema": "candle.qwen4.historical-replay.v1", "legacy_verdict_sha256": legacy_digest,
            "reproduced": True, "historical_verdict": historical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, required=True)
    parser.add_argument("--packet-sha256", required=True)
    parser.add_argument("--split", choices=SPLITS, default="calibration")
    parser.add_argument("--candidate", type=Path, help="Directory of captures for the selected split")
    parser.add_argument("--teacher-receipt-sha256", help="Required when grading a candidate")
    parser.add_argument("--candidate-receipt", type=Path, help="Frozen runner receipt for new grading")
    parser.add_argument("--candidate-receipt-sha256")
    parser.add_argument("--legacy-verdict", type=Path, help="Replay a sealed verdict without grading anew")
    parser.add_argument("--legacy-verdict-sha256")
    parser.add_argument("--seal-selection", action="store_true", help="Seal a candidate from a v2 calibration verdict")
    parser.add_argument("--calibration-verdict", type=Path, help="Selected candidate's sealed calibration verdict")
    parser.add_argument("--calibration-verdict-sha256", help="Required when sealing a selection")
    parser.add_argument("--selection", type=Path, help="Sealed calibration selection for v3 holdout grading or replay")
    parser.add_argument("--selection-sha256")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.candidate) != bool(args.teacher_receipt_sha256):
        parser.error("--candidate and --teacher-receipt-sha256 must be used together")
    if (bool(args.candidate_receipt) != bool(args.candidate_receipt_sha256)
            or bool(args.legacy_verdict) != bool(args.legacy_verdict_sha256)):
        parser.error("Runner receipts and legacy verdicts require their respective SHA-256")
    if bool(args.candidate_receipt or args.legacy_verdict) != bool(args.candidate):
        parser.error("Use a candidate runner receipt or explicit historical verdict with --candidate")
    if args.seal_selection:
        if (args.split != "calibration" or args.candidate or args.selection or args.selection_sha256
                or not args.calibration_verdict or not args.calibration_verdict_sha256):
            parser.error("Seal a selection with the calibration verdict and SHA-256, without grading a candidate")
    elif args.calibration_verdict_sha256:
        parser.error("--calibration-verdict-sha256 applies only to --seal-selection")
    elif any((args.selection, args.selection_sha256, args.calibration_verdict)) and (
            args.split != "holdout" or not args.candidate):
        parser.error("Selection and calibration verdict arguments require candidate holdout")
    try:
        if args.seal_selection:
            packet_cases(args.packet, args.packet_sha256, "calibration")
            report = selection_receipt(args.packet_sha256, args.calibration_verdict, args.calibration_verdict_sha256)
        else:
            report = evaluate(args.packet, args.packet_sha256, args.split, args.candidate,
                              args.teacher_receipt_sha256, runner_path=args.candidate_receipt,
                              runner_digest=args.candidate_receipt_sha256, legacy_path=args.legacy_verdict,
                              legacy_digest=args.legacy_verdict_sha256, selection_path=args.selection,
                              selection_digest=args.selection_sha256, calibration_path=args.calibration_verdict)
        result = (json.dumps(report, ensure_ascii=True, indent=2) + "\n").encode("utf-8")
        if args.output is not None:
            publish_bytes(args.output, result)
        else:
            sys.stdout.write(result.decode("utf-8"))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Qwen4 evaluation: {error}\n")
    return 1 if report.get("holdout_pass") is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
