"""Run one required-key prompt intervention on the two LFM3 development cases."""

import argparse
from pathlib import Path
import subprocess
import sys

from . import ffn_chat_quality as chat
from . import ffn_parsing_diagnostic as diagnostic
from .compare_probes import read_object
from .ffn_sensitivity import CONFIG_SHA, WEIGHTS, load_model, projection_artifact
from .reference_probe import verify_inputs
from .ternary.contract import identity, write_json

PROFILE = "candle.lfm3.ffn-required-keys.v1"


def apply_instruction(prompt, variant):
    before, after = variant["replace"], variant["with"]
    if not before or not after or before == after or prompt.count(before) != 1:
        raise ValueError(f"required-key instruction does not uniquely replace the original: {variant['id']}")
    return prompt.replace(before, after, 1)


def freeze(args):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template

    original = chat.checked_lock(args)
    source, _ = read_object(args.cases)
    variants, _ = read_object(args.variants)
    if (original["cases"] != identity(args.cases) or original["template"] != identity(args.template)
            or original["tokenizer_config"] != identity(args.tokenizer_config)
            or variants["schema"] != PROFILE or tuple(case["id"] for case in variants["variants"]) != diagnostic.CASE_IDS):
        raise ValueError("prompt-control recipe or parent chat inputs differ")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    config, _ = read_object(args.tokenizer_config)
    template = args.template.read_text(encoding="utf-8")
    raw = {row["id"]: row for row in source["development"] if row["family"] == "parsing"}
    locked = {row["id"]: row for row in original["development"] if row["family"] == "parsing"}

    def render(prompt):
        rendered, _ = render_jinja_template(
            conversations=[[{"role": "user", "content": prompt}]], chat_template=template,
            bos_token=config["bos_token"], eos_token=config["eos_token"],
            add_generation_prompt=True, enable_thinking=False,
        )
        return rendered[0]

    cases = []
    for variant in variants["variants"]:
        base, prior = raw[variant["id"]], locked[variant["id"]]
        if render(base["prompt"]) != prior["rendered"] or base["expected"] != prior["expected"]:
            raise ValueError(f"could not reproduce the original prompt and answer: {variant['id']}")
        prompt = apply_instruction(base["prompt"], variant)
        rendered = render(prompt)
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        if len(ids) + chat.LIMIT > chat.CONTEXT or ids == prior["ids"]:
            raise ValueError(f"prompt-control variant is unchanged or too long: {variant['id']}")
        case = {"id": prior["id"], "family": prior["family"], "expected": prior["expected"],
                "prompt": prompt, "rendered": rendered, "ids": ids}
        orders = {
            name: diagnostic.ordered_choice(tokenizer, case, base["expected"], base["alternative"], sort_keys=sorted_keys)
            for name, sorted_keys in (("authored", False), ("sorted", True))
        }
        cases.append(case | orders["authored"] | {"orders": orders})
    return {"schema": chat.LOCK_SCHEMA, "profile": PROFILE, "parent": identity(args.lock),
            "variants": identity(args.variants), "tokenizer": identity(args.tokenizer),
            "template": identity(args.template), "development": cases}


def locked_cases(args):
    lock = chat.checked_lock(args)
    cases = lock["development"]
    if lock["profile"] != PROFILE or "held_out" in lock or tuple(case["id"] for case in cases) != diagnostic.CASE_IDS:
        raise ValueError("expected exactly the two development prompt variants")
    return cases


def reference(args):
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    cases = locked_cases(args)
    paths = [args.lock, args.config, args.weights, args.tokenizer, args.packed, Path(__file__), Path(sys.executable),
             Path(__file__).with_name("ffn_chat_quality.py"), Path(__file__).with_name("ffn_parsing_diagnostic.py"),
             args.transformers_src / "transformers/__init__.py"]
    paths.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    verify_inputs(args.bindings, paths)
    chat.require_sha(args.config, CONFIG_SHA)
    if identity(args.weights) != WEIGHTS or identity(args.packed) != chat.PACKED:
        raise ValueError("BF16 teacher or retained w3 bytes differ from the control")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        model = load_model(torch, args, torch.device("cpu"))

        def choice(ids, tokens):
            response = model(input_ids=torch.tensor([ids]), use_cache=True, logits_to_keep=1)
            return response.logits[0, -1, tokens].tolist()

        def measure():
            return [diagnostic.score(case, chat.measure_reference(torch, model, case, tokenizer), choice) for case in cases]

        teacher = measure()
        module = model.get_submodule(chat.LAYER)
        if tuple(module.weight.shape) != (7680, 2048):
            raise ValueError("retained projection shape differs")
        projection_artifact(torch, np, module, None, args.packed, compress=False)
        ptq1 = measure()
    return {"schema": PROFILE, "input": identity(args.lock), "weights": WEIGHTS, "payload": chat.PACKED,
            "teacher": teacher, "ptq1": ptq1}


def q4(args):
    cases = locked_cases(args)
    args.split = "development"

    def measure(case, completion, tokenizer):
        tokens, stopped = chat.q4_generation(completion, case["ids"], case, tokenizer)
        decoded = tokenizer.decode(tokens, skip_special_tokens=False)
        generation = {"tokens": tokens, "text": decoded, "ended_on_eos": stopped,
                      "outcome": chat.outcome(case, decoded, stopped)}
        return diagnostic.score(case, generation, lambda ids, choices: chat.q4_choices(
            completion, ids, choices, tokenizer.get_vocab_size()))

    result = chat.q4(args, cases=cases, measure_case=measure)
    return result | {"schema": PROFILE, "input": identity(args.lock)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="lane", required=True)
    for run, fields in (
        (freeze, ("cases", "variants", "template", "tokenizer-config")),
        (reference, ("weights", "packed", "config", "bindings", "model-code", "transformers-src")),
        (q4, ("server", "model", "server-log")),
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
