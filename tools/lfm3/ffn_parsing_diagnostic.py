"""Compare two frozen LFM3 development cases across answer key orders on CPU."""

import argparse
from itertools import takewhile
import json
import math
from pathlib import Path
import subprocess
import sys

from . import ffn_chat_quality as chat
from .compare_probes import read_object
from .ffn_sensitivity import CONFIG_SHA, WEIGHTS, load_model, projection_artifact
from .reference_probe import verify_inputs
from .ternary.contract import identity, write_json

CASE_IDS = ("dev-parsing-debit-code", "dev-parsing-enum-unit")
DIAGNOSTIC_SCHEMA = "candle.lfm3.ffn-parsing-diagnostic.v1"
RETAINED_REPORT_SHA = "3883ad3f25425ed8ade4a0f04bca7ee0acb7499b605d30ed4639e7b0ed42db02"
RETAINED_JOB_SHA = "175557126a1c765d020f9aa7a1c0f7f3e8f1520ac96bae71a62749ae25baa017"


def ordered_choice(tokenizer, case, expected, alternative, *, sort_keys):
    base = case["ids"]
    branches = [tokenizer.encode(case["rendered"] + json.dumps(value, sort_keys=sort_keys, ensure_ascii=False,
                                                              separators=(",", ":"), allow_nan=False),
                                 add_special_tokens=False).ids for value in (expected, alternative)]
    if any(tokens[:len(base)] != base for tokens in branches):
        raise ValueError(f"answer order changes the chat boundary: {case['id']}")
    split = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(*branches)))
    if not len(base) <= split < min(map(len, branches)) or split >= chat.CONTEXT:
        raise ValueError(f"invalid first differing token: {case['id']}")
    return {"prefix": branches[0][len(base):split], "choice_ids": [tokens[split] for tokens in branches]}


def freeze(args):
    from tokenizers import Tokenizer

    parent = chat.checked_lock(args)
    source, _ = read_object(args.cases)
    if parent["cases"] != identity(args.cases):
        raise ValueError("case source differs from the parent chat lock")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    frozen = {case["id"]: case for case in parent["development"] if case["family"] == "parsing"}
    raw = {case["id"]: case for case in source["development"] if case["family"] == "parsing"}
    if set(frozen) != set(raw) or set(raw) != set(CASE_IDS):
        raise ValueError("the selected development parsing cases differ")
    cases = []
    for name in CASE_IDS:
        case = frozen[name]
        expected, alternative = raw[name]["expected"], raw[name]["alternative"]
        if case["expected"] != expected:
            raise ValueError(f"frozen expected answer differs: {name}")
        authored = ordered_choice(tokenizer, case, expected, alternative, sort_keys=False)
        if authored != {field: case[field] for field in ("prefix", "choice_ids")}:
            raise ValueError(f"authored choice differs from prior quality gate: {name}")
        sorted_order = ordered_choice(tokenizer, case, expected, alternative, sort_keys=True)
        cases.append(case | {"orders": {"authored": authored, "sorted": sorted_order}})
    return {"schema": DIAGNOSTIC_SCHEMA, "parent": identity(args.lock), "tokenizer": identity(args.tokenizer),
            "cases": cases}


def inputs(args):
    frozen, _ = read_object(args.diagnostic)
    parent = chat.checked_lock(args)
    if (frozen["schema"] != DIAGNOSTIC_SCHEMA or frozen["parent"] != identity(args.lock)
            or frozen["tokenizer"] != identity(args.tokenizer)
            or tuple(case["id"] for case in frozen["cases"]) != CASE_IDS):
        raise ValueError("wrong paired parsing input lock")
    original = {case["id"]: case for case in parent["development"]}
    for case in frozen["cases"]:
        if {key: value for key, value in case.items() if key != "orders"} != original[case["id"]]:
            raise ValueError(f"paired case changed the retained generation subject: {case['id']}")
    return frozen["cases"]


def score(case, generation, choice):
    orders = {}
    for name, order in case["orders"].items():
        prompt = case["ids"] + order["prefix"]
        expected, alternative = choice(prompt, order["choice_ids"])
        margin = expected - alternative
        if not math.isfinite(margin):
            raise ValueError(f"nonfinite {name} choice margin: {case['id']}")
        orders[name] = order | {"scores": [expected, alternative], "margin": margin}
    return {"id": case["id"], "family": case["family"], "generation": generation, "orders": orders}


def reference(args):
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    cases = inputs(args)
    paths = [args.lock, args.diagnostic, args.config, args.weights, args.tokenizer, args.packed,
             args.retained, args.retained_job, args.retained_lock, Path(__file__), Path(sys.executable),
             Path(__file__).with_name("ffn_chat_quality.py"), args.transformers_src / "transformers/__init__.py"]
    paths.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    verify_inputs(args.bindings, paths)
    chat.require_sha(args.config, CONFIG_SHA)
    if identity(args.weights) != WEIGHTS or identity(args.packed) != chat.PACKED:
        raise ValueError("BF16 teacher or retained w3 payload differs")
    retained, digest = read_object(args.retained)
    job, job_digest = read_object(args.retained_job)
    if (digest != RETAINED_REPORT_SHA or retained["weights"] != WEIGHTS or retained["original_payload"] != chat.PACKED
            or job_digest != RETAINED_JOB_SHA or job["child_exit_code"] != 0 or not job["pid_absent_after_cleanup"]):
        raise ValueError("retained PTQ1 generation lacks the original terminal")
    prior = {row["id"]: row for row in retained["previous"]}
    old_lock, _ = read_object(args.retained_lock)
    if retained["input_lock"] != identity(args.retained_lock):
        raise ValueError("retained report is linked to a different case lock")
    earlier_cases = {row["id"]: row for row in old_lock["development"]}
    for case in cases:
        earlier = earlier_cases[case["id"]]
        if any(case[key] != earlier[key] for key in ("id", "family", "ids", "expected", "prefix", "choice_ids")):
            raise ValueError(f"retained generation inputs differ: {case['id']}")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        model = load_model(torch, args, torch.device("cpu"))

        def choice(ids, tokens):
            response = model(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=1)
            return response.logits[0, -1, tokens].tolist()

        teacher = [score(case, chat.measure_reference(torch, model, case, tokenizer), choice) for case in cases]
        module = model.get_submodule(chat.LAYER)
        if tuple(module.weight.shape) != (7680, 2048):
            raise ValueError("retained projection shape differs")
        projection_artifact(torch, np, module, None, args.packed, compress=False)
        ptq1 = [score(case, prior[case["id"]], choice) for case in cases]
        for row in ptq1:
            if abs(row["orders"]["authored"]["margin"] - row["generation"]["margin"]) > 1e-5:
                raise ValueError(f"retained PTQ1 authored margin did not reproduce: {row['id']}")
    return {"schema": DIAGNOSTIC_SCHEMA, "input": identity(args.diagnostic), "teacher": teacher, "ptq1": ptq1,
            "weights": WEIGHTS, "payload": chat.PACKED, "retained_report": identity(args.retained)}


def q4(args):
    cases = inputs(args)
    args.split = "development"

    def measure(case, completion, tokenizer):
        tokens, stopped = chat.q4_generation(completion, case["ids"], case, tokenizer)
        decoded = tokenizer.decode(tokens, skip_special_tokens=False)
        generation = {"tokens": tokens, "text": decoded, "ended_on_eos": stopped,
                      "outcome": chat.outcome(case, decoded, stopped)}
        return score(case, generation, lambda ids, choices: chat.q4_choices(completion, ids, choices,
                                                                           tokenizer.get_vocab_size()))

    result = chat.q4(args, cases=cases, measure_case=measure)
    return result | {"schema": DIAGNOSTIC_SCHEMA, "input": identity(args.diagnostic)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="lane", required=True)
    for run, fields in (
        (freeze, ("cases",)),
        (reference, ("diagnostic", "weights", "packed", "retained", "retained-job", "retained-lock", "config", "bindings",
                     "model-code", "transformers-src")),
        (q4, ("diagnostic", "server", "model", "server-log")),
    ):
        branch = commands.add_parser(run.__name__)
        for field in ("lock", "tokenizer", "output", *fields):
            branch.add_argument("--" + field, type=Path, required=True)
        branch.set_defaults(run=run)
    args = parser.parse_args()
    try:
        write_json(args.output, args.run(args))
        print(chat.compact({"lane": args.lane, "report": identity(args.output)}))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
