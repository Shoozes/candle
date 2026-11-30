"""Compare matched development prompts with and without an explicit required-key list."""

import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from . import ffn_chat_quality as chat
from .compare_probes import read_object, reject_constant, unique_object
from .ffn_sensitivity import CONFIG_SHA, WEIGHTS, load_model, projection_artifact
from .reference_probe import verify_inputs
from .ternary.contract import identity, output_run, write_json

CASE_SCHEMA = "candle.lfm3.ffn-prompt-breadth-cases.v1"
PROFILE = "candle.lfm3.ffn-prompt-breadth.v1"
ARMS = ("ordinary", "required")
JSON_ONLY = "Return one JSON object only"
REQUIRED_KEYS = ", with exactly these required keys: "


def paired_prompts(case):
    expected, types = case["expected"], case["key_types"]
    if not isinstance(expected, dict) or not isinstance(types, dict) or not expected or set(types) != set(expected):
        raise ValueError(f"required key list must cover exactly the expected keys: {case['id']}")
    if any(not isinstance(kind, str) or not kind.strip() for kind in types.values()):
        raise ValueError(f"missing value type in required key list: {case['id']}")
    common = case["facts"] + "\n" + case["task"] + "\n"
    keys = ", ".join(f"{chat.compact(key)} ({kind})" for key, kind in types.items())
    return {"ordinary": f"{common}{JSON_ONLY}.", "required": f"{common}{JSON_ONLY}{REQUIRED_KEYS}{keys}."}


def freeze(args):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template

    chat.require_sha(args.tokenizer, chat.TOKENIZER_SHA)
    chat.require_sha(args.template, chat.TEMPLATE_SHA)
    chat.require_sha(args.tokenizer_config, chat.TOKENIZER_CONFIG_SHA)
    template = args.template.read_text(encoding="utf-8")
    config, _ = read_object(args.tokenizer_config)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.token_to_id(config["eos_token"]) != chat.EOS:
        raise ValueError("chat stop token differs")
    source, _ = read_object(args.cases)
    if source["schema"] != CASE_SCHEMA or "held_out" in source:
        raise ValueError("expected a development-only breadth manifest")
    cases = source["development"]
    if Counter(case["family"] for case in cases) != {name: 2 for name in chat.FAMILIES}:
        raise ValueError("breadth requires two cases per development family")
    if len({case["id"] for case in cases}) != len(cases) or len({case["facts"] for case in cases}) != len(cases):
        raise ValueError("development scenarios must be distinct")
    seen_families = set()
    locked = []
    for case in cases:
        prompts = paired_prompts(case)
        first = case["family"] not in seen_families
        seen_families.add(case["family"])
        for arm in ARMS if first else reversed(ARMS):
            rendered, _ = render_jinja_template(
                conversations=[[{"role": "user", "content": prompts[arm]}]], chat_template=template,
                bos_token=config["bos_token"], eos_token=config["eos_token"],
                add_generation_prompt=True, enable_thinking=False,
            )
            text = rendered[0]
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            if not ids or len(ids) + chat.LIMIT > chat.CONTEXT:
                raise ValueError(f"development prompt exceeds context: {case['id']} {arm}")
            locked.append({"id": f"{case['id']}.{arm}", "pair": case["id"], "arm": arm,
                           "family": case["family"], "expected": case["expected"], "prompt": prompts[arm],
                           "rendered": text, "ids": ids})
    return {"schema": chat.LOCK_SCHEMA, "profile": PROFILE, "cases": identity(args.cases),
            "tokenizer": identity(args.tokenizer), "template": identity(args.template),
            "tokenizer_config": identity(args.tokenizer_config), "development": locked}


def validate_lineage(lock, authored):
    if lock != authored:
        raise ValueError("prompt lock differs from its case manifest, template, tokenizer configuration, or rendered token lineage")


def locked_cases(args):
    lock = chat.checked_lock(args)
    authored = freeze(args)
    validate_lineage(lock, authored)
    cases = lock["development"]
    if (lock["profile"] != PROFILE or "held_out" in lock
            or Counter((case["family"], case["arm"]) for case in cases)
            != {(family, arm): 2 for family in chat.FAMILIES for arm in ARMS}):
        raise ValueError("expected exactly eight matched development prompt pairs")
    seen_pairs, seen_families = set(), set()
    for first, second in zip(cases[::2], cases[1::2], strict=True):
        pair, family = first["pair"], first["family"]
        order = ARMS if family not in seen_families else ARMS[::-1]
        if (pair in seen_pairs or second["pair"] != pair or second["family"] != family
                or (first["arm"], second["arm"]) != order
                or any(row["id"] != f"{pair}.{row['arm']}" for row in (first, second))):
            raise ValueError(f"unmatched or out-of-order development pair: {pair}")
        ordinary, required = (first, second) if first["arm"] == "ordinary" else (second, first)
        prompt = ordinary["prompt"]
        if (chat.compact(ordinary["expected"]) != chat.compact(required["expected"])
                or not prompt.endswith(f"{JSON_ONLY}.")
                or not required["prompt"].startswith(prompt[:-1] + REQUIRED_KEYS)):
            raise ValueError(f"development pair differs beyond the required-key instruction: {pair}")
        seen_pairs.add(pair)
        seen_families.add(family)
    return cases


def field_paths(value, prefix=""):
    for key, item in value.items():
        path = prefix + "/" + key.replace("~", "~0").replace("/", "~1")
        yield path
        if isinstance(item, dict):
            yield from field_paths(item, path)


def grade(case, text, tokens, stopped):
    # Diagnostics can recover fields from an object wrapped in prose. Strict grading still uses the whole answer.
    body = text.strip()
    value = None
    start = body.find("{")
    extra_text = bool(body and start != 0)
    if start >= 0:
        try:
            decoder = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=reject_constant)
            value, end = decoder.raw_decode(body, start)
            extra_text |= bool(body[end:].strip())
        except ValueError:
            pass
    expected = set(field_paths(case["expected"]))
    found = set(field_paths(value)) if isinstance(value, dict) else None
    return {"id": case["id"], "family": case["family"], "pair": case["pair"], "arm": case["arm"],
            "tokens": tokens, "text": text, "ended_on_eos": stopped, "outcome": chat.outcome(case, text, stopped),
            "missing_fields": None if found is None else sorted(expected - found),
            "extra_fields": None if found is None else sorted(found - expected), "extra_text": extra_text}


def reference(args):
    cases = locked_cases(args)
    required = [args.lock, args.weights, args.config, args.packed, args.tokenizer, Path(__file__), Path(sys.executable),
                Path(__file__).with_name("ffn_chat_quality.py"), Path(__file__).with_name("ffn_sensitivity.py"),
                args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    verify_inputs(args.bindings, required)
    chat.require_sha(args.config, CONFIG_SHA)
    if identity(args.weights) != WEIGHTS or identity(args.packed) != chat.PACKED:
        raise ValueError("BF16 teacher or retained w3 payload differs")

    import numpy as np
    import torch
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        model = load_model(torch, args, torch.device("cpu"))

        def measure(label):
            rows = []
            for case in cases:
                print(f"{label}: {case['id']}", file=sys.stderr, flush=True)
                tokens, stopped = chat.generate_reference(torch, model, case["ids"])
                rows.append(grade(case, tokenizer.decode(tokens, skip_special_tokens=False), tokens, stopped))
            return rows

        teacher = measure("BF16")
        module = model.get_submodule(chat.LAYER)
        if tuple(module.weight.shape) != (7680, 2048):
            raise ValueError("retained projection shape differs")
        projection_artifact(torch, np, module, None, args.packed, compress=False)
        ptq1 = measure("PTQ1")
    return {"schema": PROFILE, "input": identity(args.lock), "weights": WEIGHTS, "payload": chat.PACKED,
            "teacher": teacher, "ptq1": ptq1}


def q4(args):
    cases = locked_cases(args)
    args.split = "development"

    def measure(case, completion, tokenizer):
        tokens, stopped = chat.q4_generation(completion, case["ids"], case, tokenizer)
        return grade(case, tokenizer.decode(tokens, skip_special_tokens=False), tokens, stopped)

    return chat.q4(args, cases=cases, measure_case=measure) | {"schema": PROFILE, "input": identity(args.lock)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="lane", required=True)
    for run, fields in (
        (freeze, ("cases", "template", "tokenizer-config")),
        (reference, ("lock", "cases", "template", "tokenizer-config", "weights", "config",
                    "packed", "bindings", "model-code", "transformers-src")),
        (q4, ("lock", "cases", "template", "tokenizer-config", "server", "model", "server-log")),
    ):
        branch = commands.add_parser(run.__name__)
        for field in ("tokenizer", "output", *fields):
            branch.add_argument("--" + field, type=Path, required=True)
        branch.set_defaults(run=run)
    args = parser.parse_args()
    try:
        output = args.output
        destinations = (args.server_log, output) if args.lane == "q4" else (output,)
        with output_run(*destinations) as staged:
            if args.lane == "q4":
                args.server_log = staged[args.server_log]
            write_json(staged[output], args.run(args))
        print(chat.compact({"lane": args.lane, "report": identity(output)}))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
