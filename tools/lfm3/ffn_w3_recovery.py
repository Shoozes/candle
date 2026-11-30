"""Fit and gate one answer-calibrated LFM3 layer 0 w3 PTQ1 projection."""

import argparse
import math
import os
from pathlib import Path
import struct
import sys

from .compare_probes import read_object
from .ffn_chat_quality import (
    CONTEXT, LAYER, LOCK_SCHEMA, PACKED, REPORT_SCHEMA, argument_path, checked_lock, checked_terminal,
    compact, load_tokenizer, measure_reference, require_sha, validate_rows,
)
from .ffn_sensitivity import CONFIG_SHA, WEIGHTS, load_model, projection_artifact, rotate, signs
from .reference_probe import verify_inputs
from .ternary.contract import identity, output_run, write_json

POLICY = "parsing-answer-positions-v1"
DEVELOPMENT_SCHEMA = "candle.lfm3.ffn-w3-development.v1"


def answer_positions(case):
    ids = case["ids"]
    answer = case.get("answer_ids")
    if answer is None:
        raise ValueError(f"refreeze the chat cases to pin the authored answer tokens: {case['id']}")
    prefix = case["prefix"] + [case["choice_ids"][0]]
    if not ids or answer[:len(prefix)] != prefix or len(ids) + len(answer) > CONTEXT:
        raise ValueError(f"invalid parsing calibration token boundary: {case['id']}")
    # The last prompt position predicts the first answer token.
    return ids + answer[:-1], slice(len(ids) - 1, len(ids) + len(answer) - 1)


def parsing_positions(development):
    parsing = [(case["id"], *answer_positions(case)) for case in development if case["family"] == "parsing"]
    if not parsing:
        raise ValueError("no development parsing cases for calibration")
    return parsing


def observe_parsing(torch, model, module, parsing):
    width = module.in_features
    row_signs = signs(torch, width, "cpu")
    state = {"energy": torch.zeros(width), "tokens": 0}
    for _, ids, positions in parsing:
        def capture(_module, args):
            hidden = args[0][0, positions]
            if hidden.shape != (positions.stop - positions.start, width):
                raise ValueError("layer 0 w3 did not see the bound answer positions")
            state.setdefault("probe", hidden[0].clone())
            state["energy"] += rotate(torch, hidden, row_signs).square().sum(0)
            state["tokens"] += len(hidden)

        with module.register_forward_pre_hook(capture):
            model(input_ids=torch.tensor([ids]), use_cache=False, logits_to_keep=1)
    return state


def admission(cases, previous, candidate, tokenizer):
    validate_rows(cases, previous, "previous development", tokenizer)
    validate_rows(cases, candidate, "candidate development", tokenizer)
    pairs = list(zip(previous, candidate, strict=True))
    parsing = [(a, b) for a, b in pairs if a["family"] == "parsing"]
    if not parsing:
        raise ValueError("no parsing cases for development admission")
    old_loss = sum(a["choice_nll"] for a, _ in parsing) / len(parsing)
    new_loss = sum(b["choice_nll"] for _, b in parsing) / len(parsing)
    losses = [b["id"] for a, b in pairs if a["outcome"] == "exact" and b["outcome"] != "exact"]
    return {"admitted": new_loss < old_loss and not losses, "exact_losses": losses,
            "old_exact": sum(a["outcome"] == "exact" for a, _ in pairs),
            "new_exact": sum(b["outcome"] == "exact" for _, b in pairs),
            "old_parsing_nll": old_loss, "new_parsing_nll": new_loss}


def validate_ptq1_scales(path):
    raw = path.read_bytes()
    if len(raw) != PACKED["bytes"] or any(not math.isfinite(scale) or scale < 0
                                           for (scale,) in struct.iter_unpack("<26xe", raw)):
        raise ValueError(f"invalid retained PTQ1 payload: {path}")


def check_development(args, tokenizer):
    if args.development is None or args.retuned is None or args.development_terminal is None:
        raise ValueError("held-out evaluation requires the admitted development report, terminal and payload")
    report, _ = read_object(args.development)
    lock, lock_sha = read_object(args.lock)
    payload = identity(args.retuned)
    if (report["schema"] != DEVELOPMENT_SCHEMA or report["policy"] != POLICY
            or lock["schema"] != LOCK_SCHEMA or report["input_lock"] != identity(args.lock)
            or report["input_lock"]["sha256"] != lock_sha
            or report["payload"] != payload or payload["bytes"] != PACKED["bytes"]
            or report["original_payload"] != PACKED or report["weights"] != WEIGHTS):
        raise ValueError("held-out evaluation does not match the development result")
    result = admission(lock["development"], report["previous"], report["candidate"], tokenizer)
    if result != report["admission"] or not result["admitted"]:
        raise ValueError("the development comparison refused held-out evaluation")
    terminal = checked_terminal(args.development_terminal, args.development)
    if (argument_path(terminal, "--lock") != args.lock.resolve()
            or "--split" not in terminal["arguments"]
            or terminal["arguments"][terminal["arguments"].index("--split") + 1] != "development"):
        raise ValueError("development terminal belongs to different evaluation inputs")
    validate_ptq1_scales(args.retuned)


def run(args):
    required = [args.lock, args.config, args.weights, args.tokenizer, args.packed, Path(sys.executable),
                Path(__file__), Path(__file__).with_name("ffn_chat_quality.py"),
                Path(__file__).with_name("ffn_sensitivity.py"),
                args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    lock = checked_lock(args)
    tokenizer = load_tokenizer(args.tokenizer)
    if args.split == "held_out":
        check_development(args, tokenizer)
        required.extend((args.development, args.retuned, args.development_terminal))
    elif any(path is not None for path in (args.development, args.retuned, args.development_terminal)):
        raise ValueError("development must fit a fresh payload from the pinned teacher")
    cases = lock[args.split]
    parsing = parsing_positions(cases) if args.split == "development" else []
    verify_inputs(args.bindings, required)
    require_sha(args.config, CONFIG_SHA)
    if identity(args.weights) != WEIGHTS or identity(args.packed) != PACKED:
        raise ValueError("teacher checkpoint or original w3 payload differs")
    import numpy as np
    import torch
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        model = load_model(torch, args, torch.device("cpu"))
        module = model.get_submodule(LAYER)
        if tuple(module.weight.shape) != (7680, 2048):
            raise ValueError("retained projection shape differs")

        def measure(label):
            print(f"Scoring {args.split} {label}", file=sys.stderr, flush=True)
            return [measure_reference(torch, model, case, tokenizer) for case in cases]

        if args.split == "held_out":
            teacher = measure("BF16 teacher")
            projection_artifact(torch, np, module, None, args.retuned, compress=False)
            return {"schema": REPORT_SCHEMA, "split": args.split, "input_lock": identity(args.lock),
                    "weights": WEIGHTS, "candidate_payload": identity(args.retuned),
                    "teacher": teacher, "candidate": measure("parsing-calibrated w3")}

        state = observe_parsing(torch, model, module, parsing)
        original = module.weight.clone()
        projection_artifact(torch, np, module, None, args.packed, compress=False)
        previous = measure("retained w3")
        module.weight.copy_(original)
        del original
        payload = args.output.parent / "w3.ptq1"
        stats = projection_artifact(torch, np, module, state, payload, compress=True)
        packed = identity(payload)
        if packed["bytes"] != PACKED["bytes"]:
            raise ValueError("the calibration changed the w3 payload length")
        candidate = measure("parsing-calibrated w3")
    return {"schema": DEVELOPMENT_SCHEMA, "policy": POLICY, "input_lock": identity(args.lock),
            "weights": WEIGHTS, "original_payload": PACKED, "payload": packed, "projection": stats,
            "calibration_ids": [name for name, _, _ in parsing], "calibration_positions": state["tokens"],
            "previous": previous, "candidate": candidate, "admission": admission(cases, previous, candidate, tokenizer)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "bindings", "packed", "weights", "config", "tokenizer", "model-code", "transformers-src", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--development-terminal", type=Path)
    parser.add_argument("--retuned", type=Path)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        output = args.output
        destinations = (output.parent / "w3.ptq1", output) if args.split == "development" else (output,)
        with output_run(*destinations) as staged:
            args.output = staged[output]
            result = run(args)
            write_json(staged[output], result)
        print(compact({"report": identity(output), "admission": result.get("admission")}))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
