"""Freeze, reference and compare the 230M layer-0 PTQ1 CPU token experiment."""

import argparse
from hashlib import sha256
import inspect
import json
import math
from pathlib import Path
import sys

from .compression import checked_job, decode_study_response, grade, make_study, paired_outcomes, tokenizer
from .preservation import MAX_ABS, admit_dense_files, expected_case, identity, read, reference, require, write
from .w3 import PACKED_BYTES, ROWS, WIDTH

PACKED_SHA = "04f1f3ec2b0d109b01b79624337c5f6c5631feb26bdd372798229988c2b425d2"
REFERENCE_VERSIONS = {"transformers": "5.5.4", "torch": "2.10.0.dev20250910+cu130", "numpy": "2.3.3"}
REFERENCE_SOURCE_SHA = "06d45e14f77da557d54085799c908c9dd5b9dd7db8998b91d78296383bcb609f"
CASES = (
    ("select-sum", "arithmetic", "Which equals 9 + 4? 1: 13. 2: 14.", "1"),
    ("select-time", "arithmetic", "Which is later? 1: 08:20. 2: 09:05.", "2"),
    ("select-label", "classification", "Classify 'My parcel never arrived'. 1: shipping. 2: billing.", "1"),
    ("select-tone", "classification", "Classify 'The new lamp works perfectly'. 1: negative. 2: positive.", "2"),
    ("select-room", "extraction", "From 'Room 8 has code Q4', choose the room. 1: 4. 2: 8.", "2"),
    ("select-color", "extraction", "From 'The small crate is green and the large crate is white', choose the small crate's color. 1: green. 2: white.", "1"),
    ("select-rule", "reasoning", "Use rule: if it rains, take the bus. It is raining. 1: bus. 2: walk.", "1"),
    ("select-order", "reasoning", "Ada arrived before Ben. Who arrived after Ada? 1: Ada. 2: Ben.", "2"),
)


def study_for(dense):
    template = (dense / "chat_template.jinja").read_text(encoding="utf-8")
    return make_study(tokenizer(dense), template, [
        (name, task, f"{prompt} Reply with just the number 1 or 2.", gold)
        for name, task, prompt, gold in CASES
    ])


def packed_identity(path):
    packed = identity(path)
    require((packed["bytes"], packed["sha256"]) == (PACKED_BYTES, PACKED_SHA),
            "packed w3 differs from the frozen 230M export")
    return packed


def reference_identity():
    import numpy
    import torch
    import transformers
    from transformers import Lfm2ForCausalLM
    from tools.lfm3.ternary import real_oracle

    versions = {"transformers": transformers.__version__, "torch": str(torch.__version__), "numpy": numpy.__version__}
    source = identity(Path(inspect.getfile(Lfm2ForCausalLM)))
    require(versions == REFERENCE_VERSIONS and source["sha256"] == REFERENCE_SOURCE_SHA,
            "reference differs from the qualified Transformers source or numerical libraries")
    return {**versions, "modeling_source": source, "interpreter": identity(Path(sys.executable)),
            "oracle_source": identity(Path(real_oracle.__file__))}


def prepare(dense, packed, root, candle):
    parent = admit_dense_files(dense)
    payload = packed_identity(packed)
    environment = reference_identity()
    executable = identity(candle)
    write(root / "case.json", expected_case())
    write(root / "study.json", study_for(dense))
    write(root / "freeze.json", {"dense": parent, "packed": payload,
                                "case": identity(root / "case.json"), "study": identity(root / "study.json"),
                                "reference": environment, "candle": executable})


def packed_reference(dense, packed, case, frozen_reference):
    import torch
    from tools.lfm3.ternary.real_oracle import project_w3

    environment = reference_identity()
    require(environment == frozen_reference, "reference environment differs from the frozen CPU packet")
    parent = admit_dense_files(dense)
    payload = packed_identity(packed)
    data = packed.read_bytes()
    require(sha256(data).hexdigest() == PACKED_SHA, "packed w3 changed during reference intake")
    require(case == expected_case(), "local parity trace differs from the pinned preservation case")

    class PackedW3(torch.nn.Module):
        def forward(self, x):
            return torch.from_numpy(project_w3(x.detach().numpy(), data, out_features=ROWS, in_features=WIDTH))

    def install(model):
        mlp = model.model.layers[0].feed_forward
        require(tuple(mlp.w3.weight.shape) == (ROWS, WIDTH), "reference w3 shape differs")
        mlp.w3 = PackedW3()

    result = reference(dense, case, prepare_model=install)
    loaded = result["reference"]
    require(all(loaded[key] == environment[key] for key in ("transformers", "torch", "modeling_source", "interpreter"))
            and reference_identity() == environment,
            "reference environment changed during the trace")
    result.update(mode="transformers-ptq1-w3", dense=parent, packed=payload, reference=environment)
    return result


def score_study(tokens, study, report):
    rows = []
    for (name, task, _, gold), case, result in zip(CASES, study["cases"], report["cases"], strict=True):
        require(name == result["id"] == case["id"] and result["prompt_tokens"] == len(case["prompt_ids"]),
                "study case or prompt count differs")
        losses = result["target_nll"]
        require(len(result["forced_top_ids"]) == len(losses) == len(case["target_ids"])
                and all(math.isfinite(loss) and loss >= 0 for loss in losses), "invalid forced target losses")
        generated = result["generated_ids"]
        response, complete = decode_study_response(tokens, generated, study["max_new_tokens"])
        rows.append({"id": name, "task": task, "gold": gold, "response": response, "completed_at_eos": complete,
                     **grade(response in ("1", "2"), response.strip() == gold, complete),
                     "target_nll": losses, "forced_top_ids": result["forced_top_ids"],
                     "prompt_tokens": result["prompt_tokens"], "decode_steps": len(generated) - 1,
                     "prefill_seconds": result["prefill_seconds"], "decode_seconds": result["decode_seconds"]})
    count = sum(len(row["target_nll"]) for row in rows)
    prompt_tokens = sum(row["prompt_tokens"] for row in rows)
    decode_steps = sum(row["decode_steps"] for row in rows)
    prefill = math.fsum(row["prefill_seconds"] for row in rows)
    decode = math.fsum(row["decode_seconds"] for row in rows)
    return {"cases": rows, "mean_target_nll": math.fsum(x for row in rows for x in row["target_nll"]) / count,
            "target_tokens": count, "load_seconds": report["load_seconds"],
            "prefill_seconds": prefill, "prompt_tokens": prompt_tokens,
            "prefill_tokens_per_second": prompt_tokens / prefill if prefill > 0 else None,
            "decode_seconds": decode, "decode_steps": decode_steps,
            "decode_steps_per_second": decode_steps / decode if decode_steps and decode > 0 else None}


def read_lane(root, freeze, name):
    dense = freeze["dense"]
    payload = freeze["packed"]["path"]
    case, study = freeze["case"]["path"], freeze["study"]["path"]
    dense_args = ["--config", dense["config.json"]["path"], "--weights", dense["model.safetensors"]["path"]]
    packed_args = ["--ptq1-first-w3", payload]
    options = {
        "reference": (["-B", "-m", "tools.lfm2.w3_study", "reference", str(Path(dense_args[1]).parent), payload, case],
                      "transformers-ptq1-w3", freeze["reference"]["interpreter"]),
        "trace": (["--case", case, *dense_args, *packed_args], "safetensors-ptq1-w3", freeze["candle"]),
        "bf16": (["--study", study, *dense_args], "safetensors", freeze["candle"]),
        "ptq1": (["--study", study, *dense_args, *packed_args], "safetensors-ptq1-w3", freeze["candle"]),
    }
    args, mode, executable = options[name]
    report, job = checked_job(root / f"{name}.job.json", args)
    require(report["mode"] == mode and job["executable_sha256"] == executable["sha256"],
            f"{name} used another mode or executable")
    if name == "reference":
        require(report["reference"] == freeze["reference"] and report["dense"] == dense and report["packed"] == freeze["packed"],
                "reference report differs from the frozen CPU packet")
    if name in ("reference", "trace"):
        require(report["reset_exact"] is True and report["case"] == expected_case(), f"{name} case or reset differs")
    return report, job


def retain_comparison(path, comparison):
    if path.exists():
        require(read(path) == comparison, f"previous {path.name} differs from replay")
    else:
        write(path, comparison)


def compare(dense, packed, root, *, trace_only=False):
    freeze = read(root / "freeze.json")
    parent, payload = admit_dense_files(dense), packed_identity(packed)
    case_path, study_path = root / "case.json", root / "study.json"
    require(freeze["dense"] == parent and freeze["packed"] == payload
            and freeze["case"] == identity(case_path) and freeze["study"] == identity(study_path),
            "frozen study inputs differ")
    case, study = read(case_path), read(study_path)
    require(case == expected_case() and study == study_for(dense), "frozen study prompts or targets differ")
    ref, ref_job = read_lane(root, freeze, "reference")
    native, native_job = read_lane(root, freeze, "trace")
    require(len(ref["steps"]) == len(native["steps"]) >= 2, "trace lacks matching cached decode")
    parity = []
    for a, b in zip(ref["steps"], native["steps"], strict=True):
        require(len(a["logits"]) == len(b["logits"]) == 65536, "logit vocabulary width differs")
        errors = [abs(x - y) for x, y in zip(a["logits"], b["logits"], strict=True)]
        require(all(math.isfinite(x) for x in errors), "nonfinite packed trace")
        parity.append({"max_abs": max(errors), "teacher_top_id": a["top_id"], "candle_top_id": b["top_id"]})
    passed = all(p["max_abs"] <= MAX_ABS and p["teacher_top_id"] == p["candle_top_id"] for p in parity)
    jobs, lanes = {"reference": ref_job, "trace": native_job}, {}
    comparison = {"passed": passed, "trace": parity, "max_abs_limit": MAX_ABS,
                  "freeze": identity(root / "freeze.json"), "jobs": jobs}
    if trace_only:
        retain_comparison(root / "trace-comparison.json", comparison)
    require(passed, "packed full-logit trace exceeds the pinned parity gate")
    if trace_only:
        return
    tokens = tokenizer(dense)
    for name in ("bf16", "ptq1"):
        report, jobs[name] = read_lane(root, freeze, name)
        lanes[name] = score_study(tokens, study, report)
    retain_comparison(root / "comparison.json", {**comparison, "lanes": lanes,
                                    "projection_storage": {"bf16_source": ROWS * WIDTH * 2,
                                                           "dense_candle_f32": ROWS * WIDTH * 4, "ptq1": PACKED_BYTES},
                                    "paired_vs_bf16": paired_outcomes(lanes["bf16"]["cases"], lanes["ptq1"]["cases"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "reference", "parity", "compare"):
        entry = commands.add_parser(command)
        entry.add_argument("dense", type=Path)
        entry.add_argument("packed", type=Path)
        entry.add_argument("output_or_case", type=Path)
        if command == "prepare":
            entry.add_argument("--candle", type=Path, required=True)
    lane = commands.add_parser("verify-lane")
    lane.add_argument("root", type=Path)
    lane.add_argument("lane", choices=("reference", "trace", "bf16", "ptq1"))
    args = parser.parse_args()
    if args.command == "verify-lane":
        read_lane(args.root, read(args.root / "freeze.json"), args.lane)
    elif args.command == "reference":
        freeze = read(args.output_or_case.parent / "freeze.json")
        print(json.dumps(packed_reference(args.dense, args.packed, read(args.output_or_case), freeze["reference"]),
                         allow_nan=False))
    elif args.command == "prepare":
        prepare(args.dense, args.packed, args.output_or_case, args.candle)
    else:
        compare(args.dense, args.packed, args.output_or_case, trace_only=args.command == "parity")


if __name__ == "__main__":
    main()
