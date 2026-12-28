"""Freeze and score the Windows CPU LFM2.5-230M compression comparison."""

import argparse
from contextlib import ExitStack
import json
import math
import re
import statistics
from pathlib import Path

from tools.lfm2.preservation import (
    DENSE, DENSE_REPO, admit_dense_files, gguf_parameter_name, identity,
    inspect_gguf_header, owned_report, read, require, write,
)

ARTIFACTS = {
    "q8": ("Q8_0", 246598496, "855be85429300602eda72958547614703541b7d6dd965a8f8f6052b85a7aa935", "Q8_0"),
    "q4": ("Q4_0", 149080928, "430fbec5b1b355e9bb12cd0638c9f2a8f21fedd6eafb4103e42c7e88887daa73", "Q6_K"),
    "qad": ("QAD-Q4_0", 149081056, "e75f83268de11b2a1bcfab5f3b5c5c0c97569ddbbc0990aad88437e45b8ba292", "Q6_K"),
}
HF_REVISION = "03502067c64ce32ac4fe87b0cec0310a1a13d3e9"
HEADS = [0, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0]
Q8_MAX_ABS = 0.5
Q8_RMS = 0.075
Q8_F32_MAX_ABS = 0.002
CONTEXT, EOS, BUDGET = 128, 7, 32
TEXT_FORMATS = {
    "extract-shelf": r"[A-Z][0-9]{2}",
    "extract-ticket": r"[0-9]+",
    "extract-station": r"[A-Z][a-z]+",
    "class-billing": r"billing|technical",
    "class-technical": r"billing|technical",
    "class-shipping": r"shipping|refund",
    "missing-room": r"UNKNOWN|R[0-9]{2}",
    "missing-phone": r"UNKNOWN|\+?[0-9]{7,15}",
    "missing-gate": r"UNKNOWN|[A-Z]?[0-9]{1,3}",
}

# These synthetic tasks have mechanically scored answers. Keep the final split
# fixed once prepared and use a new split if results inform later prompt changes.
CASES = {
    "development": [
        ("extract-shelf", "extract", "Return just the shelf code from this note: The red folder is on shelf D17.", "D17"),
        ("class-billing", "classify", "Classify the message as billing or technical. Reply with one label only. Message: I was charged twice.", "billing"),
        ("tool-clock", "tool", 'Return a JSON object with string keys "tool" and "city". Set "tool" to "time". Request: What time is it in Lima?', {"tool": "time", "city": "Lima"}),
        ("missing-room", "abstain", "Return the room number, or UNKNOWN if missing. Note: The meeting is on Tuesday.", "UNKNOWN"),
    ],
    "final": [
        ("extract-ticket", "extract", "Return only the ticket number. Note: Jamie opened ticket 7142 for a display problem.", "7142"),
        ("extract-station", "extract", "Return just the departure city. Note: The train leaves Riga for Vilnius.", "Riga"),
        ("class-technical", "classify", "Classify the message as billing or technical. Reply with one label only. Message: The app crashes when I sign in.", "technical"),
        ("class-shipping", "classify", "Output one label: shipping or refund. Message: Where is my package?", "shipping"),
        ("tool-weather", "tool", 'Return a JSON object with string keys "tool" and "city". Set "tool" to "weather". Request: Is it raining in Oslo?', {"tool": "weather", "city": "Oslo"}),
        ("tool-search", "tool", 'Return JSON with string keys "tool" and "query". Use "search" for "tool". Request: Find red tulips.', {"tool": "search", "query": "red tulips"}),
        ("missing-phone", "abstain", "Return the phone number, or UNKNOWN if missing. Note: Email Alex at alex@example.invalid.", "UNKNOWN"),
        ("missing-gate", "abstain", "Return the boarding gate, or UNKNOWN if unavailable. Note: Flight 621 leaves at 18:50. The gate is pending.", "UNKNOWN"),
    ],
}


def tokenizer(dense):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(dense, local_files_only=True, trust_remote_code=False)


def check_assets(baseline, artifact_dir, modes=ARTIFACTS):
    teacher = read(baseline)["dense"]
    require((teacher["repo"], teacher["revision"]) == (DENSE_REPO, DENSE), "different teacher revision")
    dense = teacher["files"]
    require(admit_dense_files(Path(dense["config.json"]["path"]).parent) == dense,
            "teacher receipt differs from pinned snapshot")
    config = read(Path(dense["config.json"]["path"]))
    require([config[name] for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "vocab_size")] ==
            [1024, 2560, 14, 65536], "unexpected teacher dimensions")
    admitted = {}
    for mode in modes:
        name, size, sha, dtype = ARTIFACTS[mode]
        path = artifact_dir / f"LFM2.5-230M-{name}.gguf"
        record = identity(path)
        require((record["bytes"], record["sha256"]) == (size, sha), f"{name} bytes differ from the published pin")
        header = inspect_gguf_header(path, full_file=True)
        info = header["gguf"]
        meta = info["metadata"]
        table = info["tensors"]["token_embd.weight"]
        require(header["file"]["matches_declared_file_size"] and info["tensor_count"] == 132,
                f"{name} tensor extents or count differ")
        require(meta["general.architecture"] == "lfm2" and meta["tokenizer.ggml.eos_token_id"] == EOS
                and meta["lfm2.attention.head_count_kv"] == HEADS, f"{name} architecture, EOS or layer schedule differs")
        require(table["shape"] == [65536, 1024] and table["dtype"] == dtype and "output.weight" not in info["tensors"],
                f"{name} tied table differs")
        admitted[mode] = {**record, "lookup_dtype": dtype, "tensor_count": info["tensor_count"], "tied_output": True}
    return dense, admitted


def make_study(tokens, template, cases):
    study = {"context": CONTEXT, "eos_id": EOS, "max_new_tokens": BUDGET, "cases": []}
    for identifier, _, prompt, answer in cases:
        message = [{"role": "user", "content": prompt}]
        prompt_ids = tokens.apply_chat_template(
            message, chat_template=template, tokenize=True, add_generation_prompt=True)["input_ids"]
        completion = answer
        if isinstance(answer, dict):
            ordered = dict(sorted(answer.items(), key=lambda field: (field[0] != "tool", field[0])))
            completion = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
        target = tokens.encode(completion, add_special_tokens=False) + [EOS]
        require(0 < len(prompt_ids) <= CONTEXT - BUDGET and len(target) <= BUDGET,
                f"{identifier} exceeds study bounds")
        study["cases"].append({"id": identifier, "prompt_ids": prompt_ids, "target_ids": target})
    return study


def prepare(baseline, artifacts, output):
    dense, pins = check_assets(baseline, artifacts)
    dense_dir = Path(dense["config.json"]["path"]).parent
    tokens = tokenizer(dense_dir)
    template = (dense_dir / "chat_template.jinja").read_text(encoding="utf-8")
    require(tokens.eos_token_id == EOS, "tokenizer EOS differs")
    frozen = {"baseline": identity(baseline), "revision": HF_REVISION, "artifacts": pins, "splits": {}}
    for split, cases in CASES.items():
        path = output / f"{split}.json"
        write(path, make_study(tokens, template, cases))
        frozen["splits"][split] = {"study": identity(path), "cases": cases}
    frozen["q8_limits"] = {"max_abs": Q8_MAX_ABS, "rms": Q8_RMS}
    write(output / "freeze.json", frozen)


def llama_q8(path, case_path):
    import llama_cpp
    import numpy as np
    from llama_cpp import _internals

    case = read(case_path)
    require(identity(path)["sha256"] == ARTIFACTS["q8"][2], "wrong Q8 reference bytes")
    require(llama_cpp.__version__ == "0.3.20" and not llama_cpp.llama_supports_gpu_offload(),
            "expected the observed CPU-only llama-cpp-python build")
    llama_cpp.llama_backend_init()
    model_config = llama_cpp.llama_model_default_params()
    model_config.n_gpu_layers = 0
    config = llama_cpp.llama_context_default_params()
    config.n_ctx, config.n_batch, config.n_ubatch = case["context"], 32, 32
    config.n_threads = config.n_threads_batch = 2
    config.type_k = config.type_v = llama_cpp.GGML_TYPE_F32
    config.offload_kqv = False
    # Use explicit token IDs through the native decoder. The high-level wrapper
    # compiles the GGUF's chat template even if no chat completion is requested.
    with ExitStack() as stack:
        stack.callback(llama_cpp.llama_backend_free)
        model = _internals.LlamaModel(path_model=str(path), params=model_config, verbose=False)
        stack.callback(model.close)
        require(model.token_eos() == case["eos_id"] and model.n_vocab() == 65536, "llama.cpp vocabulary differs")
        context = _internals.LlamaContext(model=model, params=config, verbose=False)
        stack.callback(context.close)
        batch = _internals.LlamaBatch(n_tokens=32, embd=0, n_seq_max=1, verbose=False)
        stack.callback(batch.close)

        def run():
            context.kv_cache_clear()
            inputs, steps = case["prompt_ids"], []
            pos = 0
            require(0 < len(inputs) <= 32 and len(inputs) + case["max_new_tokens"] <= case["context"],
                    "case exceeds Q8 reference bounds")
            for _ in range(case["max_new_tokens"]):
                batch.set_batch(inputs, pos, logits_all=False)
                context.decode(batch)
                pos += len(inputs)
                logits = np.ctypeslib.as_array(context.get_logits_ith(-1), shape=(65536,))
                selected = int(logits.argmax())
                steps.append({"top_id": selected, "logits": logits.tolist()})
                if selected == case["eos_id"]:
                    break
                inputs = [selected]
            return steps

        steps = run()
        require(run() == steps, "llama.cpp Q8 reset differs")
    binary = Path(llama_cpp.llama_cpp._lib._name).resolve()
    return {"case": case, "steps": steps, "reset_exact": True, "llama_cpp_python": llama_cpp.__version__,
            "libraries": [identity(file) for file in sorted(binary.parent.glob("*.dll"))]}


def metrics(actual, expected):
    require(len(actual) == len(expected) >= 2, "parity requires paired prefill and cached decode")
    errors = []
    for left, right in zip(actual, expected, strict=True):
        require(left["top_id"] == right["top_id"], "same-file greedy token ID differs")
        require(len(left["logits"]) == len(right["logits"]) == 65536, "wrong logit width")
        errors.extend(abs(x-y) for x, y in zip(left["logits"], right["logits"], strict=True))
    require(all(map(math.isfinite, errors)), "nonfinite logit error")
    return {"compared": len(errors), "max_abs": max(errors), "rms": math.sqrt(statistics.fmean(e*e for e in errors))}


def torch_q8(path, dense, case_path):
    """Independent LFM2 F32 forward with the exact dequantized Q8 weights."""
    import numpy as np
    import torch
    import transformers

    require(identity(path)["sha256"] == ARTIFACTS["q8"][2], "wrong Q8 reference bytes")
    case = read(case_path)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = transformers.AutoModelForCausalLM.from_config(
        transformers.AutoConfig.from_pretrained(dense, local_files_only=True, trust_remote_code=False),
        dtype=torch.float32, attn_implementation="eager",
    ).eval()
    require(next(model.parameters()).device.type == "cpu", "Q8 reference did not load on CPU")
    parameters = dict(model.named_parameters())
    header = inspect_gguf_header(path, full_file=True)["gguf"]
    q8_block = np.dtype([("scale", "<f2"), ("codes", "i1", (32,))])
    counts = {"Q8_0": 0, "F32": 0}
    with path.open("rb") as stream, torch.no_grad():
        for name, tensor in header["tensors"].items():
            parameter = gguf_parameter_name(name)
            values = parameters.pop(parameter).flatten()
            require(values.numel() == math.prod(tensor["shape"]), f"wrong extent for {name}")
            stream.seek(header["tensor_data_offset"] + tensor["relative_offset"])
            if tensor["dtype"] == "Q8_0":
                require(values.numel() % 32 == 0, f"invalid Q8 block count for {name}")
                for chunk in values.split(1 << 20):
                    blocks = np.frombuffer(stream.read(chunk.numel() // 32 * 34), dtype=q8_block)
                    chunk.copy_(torch.from_numpy((blocks["codes"] * blocks["scale"].astype(np.float32)[:, None]).reshape(-1)))
            else:
                require(tensor["dtype"] == "F32", f"unexpected dtype for {name}")
                values.copy_(torch.frombuffer(bytearray(stream.read(values.numel() * 4)), dtype=torch.float32))
            counts[tensor["dtype"]] += 1
    require(not parameters and counts == {"Q8_0": 83, "F32": 49}, "Q8 reference tensor inventory differs")

    @torch.inference_mode()
    def trace():
        inputs, cache, steps = case["prompt_ids"], None, []
        for _ in range(case["max_new_tokens"]):
            output = model(input_ids=torch.tensor([inputs]), past_key_values=cache, use_cache=True, logits_to_keep=1)
            logits = output.logits[0, -1]
            selected = int(logits.argmax())
            steps.append({"top_id": selected, "logits": logits.tolist()})
            if selected == case["eos_id"]:
                break
            inputs, cache = [selected], output.past_key_values
        return steps

    steps = trace()
    require(trace() == steps, "Transformers Q8 reset differs")
    return {"case": case, "steps": steps, "reset_exact": True,
            "transformers": transformers.__version__, "torch": torch.__version__, "inventory": counts}


def checked_job(path, args):
    report, job, log = owned_report(path)
    actual = [str(Path(arg).resolve()) if Path(arg).is_absolute() else arg for arg in job["arguments"]]
    require(job["arguments_redacted"] is False and actual == args, f"{path.name} command differs: {actual}")
    return report, {"job": identity(path), "log": log, "peak_bytes": job["peak_job_memory_bytes"],
                    "executable_sha256": job["executable_sha256"]}


def parity(root, case_path, native_q8):
    freeze = read(root / "freeze.json")
    artifact = freeze["artifacts"]["q8"]
    require(identity(Path(artifact["path"]))["sha256"] == ARTIFACTS["q8"][2], "Q8 bytes differ")
    path, case = artifact["path"], str(case_path.resolve())
    ref, ref_job = checked_job(root / "q8-reference-direct.job.json", ["-B", "-m", "tools.lfm2.compression", "llama-q8", path, case])
    args = ["--case", case, "--gguf", path, "--embedding-mode"]
    prefix = "q8-native" if native_q8 else "q8"
    extra = ["--native-q8"] if native_q8 else []
    packed, packed_job = checked_job(root / f"{prefix}-packed.job.json", [*args, "q8-rows", *extra])
    dense, dense_job = checked_job(root / f"{prefix}-dense.job.json", [*args, "dense-f32", *extra])
    require(all(lane["case"] == read(case_path) and lane["reset_exact"] for lane in (ref, packed, dense)), "Q8 reset or case differs")
    require(packed_job["executable_sha256"] == dense_job["executable_sha256"], "Candle Q8 executable differs")
    storage, other = packed["embedding_storage"], dense["embedding_storage"]
    require(storage["shared_with_output"] and storage["table_bytes"] == 71303168 and storage["additional_bytes"] == 0
            and other["additional_bytes"] == 268435456, "Q8 lookup residency differs")
    lookup = metrics(packed["steps"], dense["steps"])
    candle_ids = [step["top_id"] for step in packed["steps"]]
    llama_ids = [step["top_id"] for step in ref["steps"]]
    same_file = metrics(packed["steps"], ref["steps"]) if candle_ids == llama_ids else None
    result = {"passed": same_file is not None and lookup["max_abs"] <= 1e-5
                        and same_file["max_abs"] <= Q8_MAX_ABS and same_file["rms"] <= Q8_RMS,
              "same_file": same_file, "lookup": lookup, "storage": {"q8-rows": storage, "dense-f32": other},
              "reference": ref_job, "reference_libraries": ref["libraries"], "packed": packed_job, "dense": dense_job,
              "native_q8": native_q8}
    if same_file is None:
        result["greedy_mismatch"] = {"candle_ids": candle_ids, "llama_ids": llama_ids}
    write(root / f"{prefix}-parity.json", result)
    return result["passed"]


def q8_torch_parity(root, dense, case_path):
    gate_path = root / "q8-native-parity.json"
    gate = read(gate_path)
    asset = read(root / "freeze.json")["artifacts"]["q8"]["path"]
    case = str(case_path.resolve())
    arguments = ["-B", "-m", "tools.lfm2.compression", "torch-q8", asset, str(dense.resolve()), case]
    ref, ref_job = checked_job(root / "q8-transformers.job.json", arguments)
    args = ["--case", case, "--gguf", asset, "--embedding-mode", "q8-rows", "--native-q8"]
    candle, candle_job = checked_job(root / "q8-native-packed.job.json", args)
    require(candle_job == gate["packed"] and ref["reset_exact"] and candle["case"] == ref["case"] == read(case_path),
            "Q8 reference or Candle case differs")
    result = metrics(candle["steps"], ref["steps"])
    passed = result["max_abs"] <= Q8_F32_MAX_ABS and gate["lookup"]["max_abs"] <= 1e-5
    write(root / "q8-native-qualification.json", {**gate, "passed": passed, "llama_comparison": identity(gate_path),
                                                   "llama_passed": gate["passed"], "torch_same_file": result,
                                                   "torch_max_abs_limit": Q8_F32_MAX_ABS,
                                                   "torch_job": ref_job})
    return passed


def no_duplicate_keys(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "duplicate JSON key")
    return result


def parse_response_object(response):
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", response, re.IGNORECASE | re.DOTALL)
    try:
        parsed = json.loads(fence[1] if fence else response, object_pairs_hook=no_duplicate_keys)
    except ValueError:
        parsed = None
    return parsed, fence is not None


def has_string_fields(payload, keys):
    return isinstance(payload, dict) and payload.keys() == set(keys) and all(isinstance(v, str) for v in payload.values())


def score_task(identifier, response, expected):
    response = response.strip()
    if isinstance(expected, str):
        return bool(re.fullmatch(TEXT_FORMATS[identifier], response)), response == expected
    parsed, fenced = parse_response_object(response)
    schema = has_string_fields(parsed, expected)
    return schema and not fenced and len(response.splitlines()) == 1, schema and parsed == expected


def decode_study_response(tokens, ids, budget):
    require(0 < len(ids) <= budget and EOS not in ids[:-1], "invalid generated sequence")
    complete = ids[-1] == EOS
    require(complete or len(ids) == budget, "generation lacks EOS or a budget stop")
    return tokens.decode(ids[:-1] if complete else ids, skip_special_tokens=False), complete


def grade(format_valid, answer_correct, complete):
    return {"format_valid": format_valid, "answer_correct": answer_correct,
            "strict_pass": complete and format_valid and answer_correct, "truncated": not complete}


def grade_counts(rows):
    return {field: sum(row[field] for row in rows)
            for field in ("format_valid", "answer_correct", "strict_pass", "truncated")}


def paired_outcomes(teacher, candidate):
    """Group matching case IDs by changes in content and strict success."""
    ids = [row["id"] for row in teacher]
    require(ids == [row["id"] for row in candidate] and len(set(ids)) == len(ids),
            "paired grade case IDs differ or repeat")
    labels = {(True, True): "both_pass", (True, False): "teacher_only",
              (False, True): "candidate_only", (False, False): "neither_pass"}
    outcomes = {}
    for field in ("answer_correct", "strict_pass"):
        groups = {label: [] for label in labels.values()}
        for base, result in zip(teacher, candidate, strict=True):
            groups[labels[base[field], result[field]]].append(base["id"])
        outcomes[field] = {label: {"count": len(case_ids), "case_ids": case_ids}
                           for label, case_ids in groups.items()}
    return outcomes


def summarize(root, parity_path, output=None):
    freeze = read(root / "freeze.json")
    q8_parity = read(parity_path)
    baseline_path = Path(freeze["baseline"]["path"])
    require(identity(baseline_path) == freeze["baseline"], "baseline receipt differs")
    dense, admitted = check_assets(baseline_path, Path(freeze["artifacts"]["q8"]["path"]).parent)
    require(admitted == freeze["artifacts"], "quantized receipts differ")
    dense_dir = Path(dense["config.json"]["path"]).parent
    tokens = tokenizer(dense_dir)
    template = (dense_dir / "chat_template.jinja").read_text(encoding="utf-8")
    require(set(freeze["splits"]) == set(CASES), "expected development and final study inputs")
    for split, cases in CASES.items():
        require(freeze["splits"][split]["cases"] == [list(case) for case in cases],
                f"{split} case definitions differ from the canonical study")
    receipt = {"grading": "lfm25-compression-paired-eos.v3", "freeze": identity(root / "freeze.json"), "q8_parity": identity(parity_path),
               "q8_parity_passed": q8_parity["passed"], "splits": {}}
    for split, inputs in freeze["splits"].items():
        study = inputs["study"]
        require(identity(Path(study["path"])) == study, f"frozen {split} inputs differ")
        prepared = read(Path(study["path"]))
        require(make_study(tokens, template, inputs["cases"]) == prepared,
                f"{split} prompts or gold answers differ from frozen study tokens")
        proof, reports = {}, {}
        for lane in ("bf16", "q8", "q4", "qad"):
            args = ["--study", study["path"]]
            if lane == "bf16":
                args += ["--config", dense["config.json"]["path"], "--weights", dense["model.safetensors"]["path"]]
            else:
                args += ["--gguf", admitted[lane]["path"], "--embedding-mode", "q8-rows" if lane == "q8" else "dense-f32"]
                if lane == "q8" and q8_parity["native_q8"]:
                    args.append("--native-q8")
            reports[lane], proof[lane] = checked_job(root / f"{split}-{lane}.job.json", args)
        require({job["executable_sha256"] for job in proof.values()} == {q8_parity["packed"]["executable_sha256"]},
                "matrix binaries differ from Q8 parity")
        teacher = reports["bf16"]["cases"]
        summary = {}
        for lane, report in reports.items():
            require(len(report["cases"]) == len(teacher) == len(inputs["cases"]), "incomplete evaluation")
            require(report["mode"] == ("safetensors" if lane == "bf16" else "gguf"), "unexpected report mode")
            rows = []
            for result, base, case, spec in zip(report["cases"], teacher, prepared["cases"], inputs["cases"], strict=True):
                require(result["id"] == base["id"] == case["id"] == spec[0], "case order differs")
                generated, base_ids = result["generated_ids"], base["generated_ids"]
                response, complete = decode_study_response(tokens, generated, prepared["max_new_tokens"])
                base_response, base_complete = decode_study_response(tokens, base_ids, prepared["max_new_tokens"])
                grades = grade(*score_task(spec[0], response, spec[3]), complete)
                forced = list(zip(result["forced_top_ids"], base["forced_top_ids"], strict=True))
                losses = list(zip(result["target_nll"], base["target_nll"], strict=True))
                require(len(forced) == len(losses) == len(case["target_ids"]) and result["prompt_tokens"] == len(case["prompt_ids"]),
                        "prefix or target count differs")
                divergence = next((i + 1 for i, pair in enumerate(zip(generated, base_ids)) if pair[0] != pair[1]), None)
                if divergence is None and len(generated) != len(base_ids):
                    divergence = min(len(generated), len(base_ids)) + 1
                rows.append({"id": spec[0], "task": spec[1], "response": response, "generated_ids": generated,
                             "response_matches": response == base_response and complete and base_complete,
                             "completed_at_eos": complete, **grades,
                             "first_token_divergence_1based": divergence, "forced_correct": sum(a == b for a, b in forced),
                             "forced_total": len(forced), "nll_delta_sum": math.fsum(a-b for a, b in losses)})
            total_tokens = sum(row["forced_total"] for row in rows)
            matches = sum(row["response_matches"] for row in rows)
            prefills = math.fsum(row["prefill_seconds"] for row in report["cases"])
            decodes = math.fsum(row["decode_seconds"] for row in report["cases"])
            summary[lane] = {
                "cases": rows, "case_count": len(rows), **grade_counts(rows),
                "complete_response_matches": matches,
                "schema_valid": sum(row["format_valid"] for row in rows if row["task"] == "tool"),
                "schema_total": sum(row["task"] == "tool" for row in rows),
                "forced_agreement": [sum(row["forced_correct"] for row in rows), total_tokens],
                "mean_nll_delta": math.fsum(row["nll_delta_sum"] for row in rows) / total_tokens,
                "file_bytes": dense["model.safetensors"]["bytes"] if lane == "bf16" else admitted[lane]["bytes"],
                "load_seconds": report["load_seconds"], "peak_job_bytes": proof[lane]["peak_bytes"],
                "prefill_tokens_per_second": sum(row["prompt_tokens"] for row in report["cases"]) / prefills,
                "decode_tokens_per_second": sum(len(row["generated_ids"]) - 1 for row in rows) / decodes if decodes else None,
                "embedding_storage": report["embedding_storage"], "proof": proof[lane],
            }
        for lane in ("q8", "q4", "qad"):
            summary[lane]["paired_vs_bf16"] = paired_outcomes(summary["bf16"]["cases"], summary[lane]["cases"])
        receipt["splits"][split] = summary
    write(output if output is not None else root / "comparison.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, args in (("prepare", ("baseline", "artifacts", "output")), ("llama-q8", ("artifact", "case")),
                       ("torch-q8", ("artifact", "dense", "case")), ("torch-parity", ("root", "dense", "case")),
                       ("parity", ("root", "case")), ("summarize", ("root", "parity_receipt"))):
        command = sub.add_parser(name)
        for arg in args:
            command.add_argument(arg, type=Path)
        if name == "parity":
            command.add_argument("--native-q8", action="store_true")
        if name == "summarize":
            command.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.baseline, args.artifacts, args.output)
    elif args.command == "llama-q8":
        print(json.dumps(llama_q8(args.artifact, args.case), allow_nan=False, separators=(",", ":")))
    elif args.command == "torch-q8":
        print(json.dumps(torch_q8(args.artifact, args.dense, args.case), allow_nan=False, separators=(",", ":")))
    elif args.command == "torch-parity":
        return 0 if q8_torch_parity(args.root, args.dense, args.case) else 1
    elif args.command == "parity":
        return 0 if parity(args.root, args.case, args.native_q8) else 1
    else:
        summarize(args.root, args.parity_receipt, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
