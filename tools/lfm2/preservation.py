"""Pin, trace, and compare one Windows CPU LFM2.5-230M preservation case."""

import argparse
import hashlib
import inspect
import json
import math
import re
import sys
from pathlib import Path

from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header

DENSE = "40cb2ad3b3044d5a41eee083a6103c8b523afa45"
DENSE_REPO = "LiquidAI/LFM2.5-230M"
DENSE_WEIGHTS_SHA256 = "f630da86651136c9aee893b04b7542007e90fdd718355358e57e7ecc31517cfd"
GGUF = "03502067c64ce32ac4fe87b0cec0310a1a13d3e9"
GGUF_REPO = "LiquidAI/LFM2.5-230M-GGUF"
GGUF_NAME = "LFM2.5-230M-BF16.gguf"
GGUF_SHA256 = "9a47cffa8c86d071e4cdb2adf6861251fecd6191c226c88607a193a0d9cc5a38"
DENSE_METADATA = {
    "config.json": "7889b3e0cc33c91ded72d818112705b075b73ae8",
    "generation_config.json": "323dd874121de0ec6ada96a3282404cfd537b70e",
    "tokenizer.json": "2e27bba0b0505b2b2124fa9225c9b5dda7531474",
    "tokenizer_config.json": "a693291ba42b073cf2d964ef702355004707e92a",
    "chat_template.jinja": "7f1fcf6bdf7270b515346a77df526191098b1bae",
}
MAX_ABS = 0.002
PROMPT = "Reply with the capital of France in one word."
PROMPT_IDS = (1, 6, 6423, 708, 58423, 916, 779, 5706, 803, 4481, 797, 1235, 2359, 523, 7, 708, 6, 64015, 708)
RENDERED_PROMPT_SHA256 = "e5f4c8e184ba189d9213eaf9bc45984df4d4ab3d71a695f51cdf767cea738022"
EOS, CONTEXT, BUDGET = 7, 64, 4
GGUF_ROLES = {
    "attn_norm": "operator_norm", "ffn_norm": "ffn_norm",
    "ffn_down": "feed_forward.w2", "ffn_gate": "feed_forward.w1", "ffn_up": "feed_forward.w3",
    "shortconv.conv": "conv.conv", "shortconv.in_proj": "conv.in_proj", "shortconv.out_proj": "conv.out_proj",
    "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.out_proj", "attn_q_norm": "self_attn.q_layernorm",
    "attn_k_norm": "self_attn.k_layernorm",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"), allow_nan=False)
        stream.write("\n")


def identity(path):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": digest}


def admit_dense_files(dense):
    dense_files = {name: identity(dense / name) for name in (*DENSE_METADATA, "model.safetensors")}
    for name, expected in DENSE_METADATA.items():
        data = (dense / name).read_bytes()
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        require(blob == expected, f"upstream Git blob differs for {name}")
    require(dense_files["model.safetensors"]["sha256"] == DENSE_WEIGHTS_SHA256, "BF16 weights differ")
    return dense_files


def expected_case():
    return {"prompt_ids": list(PROMPT_IDS), "eos_id": EOS, "context": CONTEXT, "max_new_tokens": BUDGET}


def admit_baseline_assets(dense, gguf):
    dense_files = admit_dense_files(dense)
    require(gguf.name == GGUF_NAME, "expected the official BF16 GGUF filename")
    gguf_id = identity(gguf)
    require(gguf_id["sha256"] == GGUF_SHA256, "BF16 GGUF bytes differ")
    header = inspect_gguf_header(gguf, full_file=True)
    info = header["gguf"]
    metadata = info["metadata"]
    generation = read(dense / "generation_config.json")
    config = read(dense / "config.json")
    require(metadata["general.architecture"] == config["model_type"] == "lfm2", "LFM2 architecture differs")
    require(metadata["tokenizer.ggml.eos_token_id"] == config["eos_token_id"]
            == generation["eos_token_id"] == EOS, "EOS IDs differ")
    require(info["tensors"]["token_embd.weight"]["shape"] == [config["vocab_size"], config["hidden_size"]],
            "GGUF lookup shape differs")
    dtypes = {tensor["dtype"] for tensor in info["tensors"].values()}
    require(dtypes == {"BF16", "F32"}, "unexpected GGUF dtype")
    require(header["file"]["matches_declared_file_size"], "GGUF tensor extents differ")
    return {
        "dense": {"repo": DENSE_REPO, "revision": DENSE, "files": dense_files},
        "gguf": {"repo": GGUF_REPO, "revision": GGUF, "file": gguf_id,
                 "prefix": header["prefix"], "tensors": info["tensor_count"], "dtypes": sorted(dtypes)},
    }


def prepare(dense, gguf, case_file, assets_file):
    from transformers import AutoTokenizer

    operands = admit_baseline_assets(dense, gguf)
    tokenizer = AutoTokenizer.from_pretrained(dense, local_files_only=True, trust_remote_code=False)
    messages = [{"role": "user", "content": PROMPT}]
    template = (dense / "chat_template.jinja").read_text(encoding="utf-8")
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, chat_template=template)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    templated = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, chat_template=template)
    require(ids == templated["input_ids"], "direct template tokenization differs from the frozen render")
    require(tuple(ids) == PROMPT_IDS and tokenizer.eos_token_id == EOS, "tokenizer differs from the published baseline case")
    require(hashlib.sha256(rendered.encode()).hexdigest() == RENDERED_PROMPT_SHA256,
            "rendered prompt differs from the published baseline case")
    case = expected_case()
    write(case_file, case)
    write(assets_file, {
        **operands, "prompt": PROMPT, "rendered_prompt_sha256": RENDERED_PROMPT_SHA256,
        "case": identity(case_file), "max_abs_tolerance": MAX_ABS,
    })


def gguf_parameter_name(name):
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if name == "token_embd_norm.weight":
        return "model.embedding_norm.weight"
    match = re.fullmatch(r"blk\.(\d+)\.(.+)\.weight", name)
    require(match is not None and match[2] in GGUF_ROLES, f"unexpected LFM2 GGUF role: {name}")
    return f"model.layers.{match[1]}.{GGUF_ROLES[match[2]]}.weight"


def match_gguf_precision(model, path):
    """Read the extra F32 precision into the independent Transformers model."""
    import torch

    header = inspect_gguf_header(path, full_file=True)["gguf"]
    parameters = dict(model.named_parameters())
    counts = {"BF16": 0, "F32": 0}
    with path.open("rb") as stream, torch.no_grad():
        for name, tensor in header["tensors"].items():
            parameter = parameters.pop(gguf_parameter_name(name))
            dtype = tensor["dtype"]
            require(dtype in counts, f"unexpected precision for {name}")
            require(parameter.numel() == math.prod(tensor["shape"]), f"tensor extent differs for {name}")
            raw_type, width = (torch.float32, 4) if dtype == "F32" else (torch.bfloat16, 2)
            stream.seek(header["tensor_data_offset"] + tensor["relative_offset"])
            flat = parameter.detach().view(-1)
            for chunk in flat.split(1 << 20):
                raw = bytearray(stream.read(chunk.numel() * width))
                require(len(raw) == chunk.numel() * width, f"truncated weights for {name}")
                values = torch.frombuffer(raw, dtype=raw_type)
                require(torch.equal(values.to(torch.bfloat16).float(), chunk),
                        f"GGUF weights differ after BF16 rounding for {name}")
                if dtype == "F32":
                    chunk.copy_(values)
            counts[dtype] += 1
    require(not parameters, "GGUF weights omit Transformers parameters")
    return counts


def reference(dense, case, gguf=None, *, prepare_model=None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model = AutoModelForCausalLM.from_pretrained(
        dense, dtype=torch.float32, local_files_only=True, trust_remote_code=False, attn_implementation="eager"
    ).eval()
    require(next(model.parameters()).device.type == "cpu", "reference did not load on CPU")
    require(model.config.eos_token_id == case["eos_id"], "reference EOS differs")
    precision = match_gguf_precision(model, gguf) if gguf else None
    if prepare_model is not None:
        prepare_model(model)

    @torch.inference_mode()
    def trace():
        inputs = case["prompt_ids"]
        past = None
        steps = []
        for _ in range(case["max_new_tokens"]):
            output = model(input_ids=torch.tensor([inputs]), past_key_values=past, use_cache=True)
            logits = output.logits[0, -1].float()
            next_id = int(logits.argmax())
            steps.append({"top_id": next_id, "logits": logits.tolist()})
            if next_id == case["eos_id"]:
                break
            inputs, past = [next_id], output.past_key_values
        return steps

    steps = trace()
    require(steps == trace(), "reference cache reset did not reproduce its trace")
    return {
        "mode": "transformers-gguf" if gguf else "transformers", "case": case, "reset_exact": True, "steps": steps,
        "reference": {"transformers": transformers.__version__, "torch": torch.__version__,
                      "modeling_source": identity(Path(inspect.getfile(type(model)))),
                      "interpreter": identity(Path(sys.executable)), "matched_gguf_tensors": precision},
    }


def owned_report(job_path):
    job = read(job_path)
    require(job["child_exit_code"] == 0 and job["termination_reason"] == "exited"
            and job["assigned_before_resume"] is True and job["pid_absent_after_cleanup"] is True,
            f"{job_path} lacks successful owned terminal status")
    log = Path(job["combined_log_path"])
    report_id = identity(log)
    require(report_id["sha256"] == job["combined_log_sha256"] and report_id["bytes"] == job["combined_log_bytes"],
            f"log binding differs for {job_path}")
    lines = [line for line in log.read_text(encoding="utf-8-sig").splitlines() if line.startswith("{")]
    require(len(lines) == 1, f"expected one preservation report in {log}")
    return json.loads(lines[0]), job, report_id


def compare(case_path, assets_path, ref_job, dense_job, gguf_ref_job, gguf_job):
    case = read(case_path)
    assets = read(assets_path)
    require(case == expected_case() and all(type(value) is int for value in (
        *case["prompt_ids"], case["eos_id"], case["context"], case["max_new_tokens"],
    )), "case differs from the published baseline tokens, EOS, context, or budget")
    require(identity(case_path) == assets["case"], "selected case bytes differ")
    dense = assets["dense"]["files"]
    gguf = assets["gguf"]["file"]
    require(dense.keys() == {*DENSE_METADATA, "model.safetensors"}, "incomplete or extra dense metadata in the receipt")
    for key, repo, revision in (("dense", DENSE_REPO, DENSE), ("gguf", GGUF_REPO, GGUF)):
        require((assets[key]["repo"], assets[key]["revision"]) == (repo, revision), f"{key} published revision differs")
    operands = admit_baseline_assets(Path(dense["config.json"]["path"]).parent, Path(gguf["path"]))
    require(all(assets[key] == record for key, record in operands.items()), "receipt differs from admitted published assets")
    require((assets["prompt"], assets["rendered_prompt_sha256"], assets["max_abs_tolerance"])
            == (PROMPT, RENDERED_PROMPT_SHA256, MAX_ABS), "receipt prompt or tolerance differs from the published baseline")
    case_name = str(case_path.resolve())
    commands = {
        "transformers": ["-B", "-m", "tools.lfm2.preservation", "reference",
                         str(Path(dense["config.json"]["path"]).parent), case_name],
        "safetensors": ["--case", case_name, "--config", dense["config.json"]["path"],
                        "--weights", dense["model.safetensors"]["path"]],
        "gguf": ["--case", case_name, "--gguf", gguf["path"]],
    }
    commands["transformers-gguf"] = [*commands["transformers"], "--gguf", gguf["path"]]
    lanes = {}
    for expected, job_path in (("transformers", ref_job), ("safetensors", dense_job),
                               ("transformers-gguf", gguf_ref_job), ("gguf", gguf_job)):
        report, job, log = owned_report(job_path)
        args = [str(Path(arg).resolve()) if Path(arg).is_absolute() else arg for arg in job["arguments"]]
        require(job["arguments_redacted"] is False and args == commands[expected],
                f"{expected} Job command differs from the pinned case and assets")
        require(report["mode"] == expected and report["case"] == case and report["reset_exact"] is True,
                f"{expected} trace identity or reset differs")
        lanes[expected] = (report, job, identity(job_path), log)
    require(lanes["safetensors"][1]["executable_sha256"] == lanes["gguf"][1]["executable_sha256"],
            "Candle traces must use the same executable")
    ref = lanes["transformers"][0]
    gguf_ref = lanes["transformers-gguf"][0]
    require(gguf_ref["reference"]["matched_gguf_tensors"] == {"BF16": 83, "F32": 49}, "GGUF reference inventory differs")
    vocab = read(Path(dense["config.json"]["path"]))["vocab_size"]
    comparisons = {}
    for mode, (report, job, job_id, log_id) in lanes.items():
        target = gguf_ref if mode in ("gguf", "transformers-gguf") else ref
        require(2 <= len(target["steps"]) <= case["max_new_tokens"], "case needs prefill and cached continuation")
        expected_ids = [step["top_id"] for step in target["steps"]]
        require([step["top_id"] for step in report["steps"]] == expected_ids, f"{mode} greedy token IDs differ")
        errors = []
        for left, right in zip(target["steps"], report["steps"], strict=True):
            require(len(left["logits"]) == len(right["logits"]) == vocab, f"{mode} logit row width differs")
            errors.extend(abs(x - y) for x, y in zip(left["logits"], right["logits"], strict=True))
        require(errors and all(math.isfinite(error) for error in errors), f"{mode} logit values are missing or nonfinite")
        maximum = max(errors)
        comparisons[mode] = {"max_abs": maximum, "rms": math.sqrt(math.fsum(e * e for e in errors) / len(errors)),
                             "logits_compared": len(errors), "within_tolerance": maximum <= MAX_ABS,
                             "reference_mode": target["mode"], "generated_ids": expected_ids,
                             "peak_job_bytes": job["peak_job_memory_bytes"], "job": job_id, "log": log_id,
                             "executable_sha256": job["executable_sha256"], "runtime_ms": job["elapsed_milliseconds"]}
    return {"status": "preservation-baseline-verified" if all(row["within_tolerance"] for row in comparisons.values())
            else "preservation-baseline-tolerance-failed",
            "case": case, "assets": identity(assets_path), "max_abs_tolerance": MAX_ABS,
            "references": {"safetensors": ref["reference"], "gguf": gguf_ref["reference"]}, "modes": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    bind = command.add_parser("prepare")
    for name in ("dense", "gguf", "case", "assets"):
        bind.add_argument(name, type=Path)
    ref = command.add_parser("reference")
    ref.add_argument("dense", type=Path)
    ref.add_argument("case", type=Path)
    ref.add_argument("--gguf", type=Path)
    verify = command.add_parser("compare")
    for name in ("case", "assets", "reference_job", "dense_job", "gguf_reference_job", "gguf_job", "output"):
        verify.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.dense, args.gguf, args.case, args.assets)
    elif args.command == "reference":
        print(json.dumps(reference(args.dense, read(args.case), args.gguf), allow_nan=False, separators=(",", ":")))
    else:
        result = compare(args.case, args.assets, args.reference_job, args.dense_job, args.gguf_reference_job, args.gguf_job)
        write(args.output, result)
        return 0 if result["status"] == "preservation-baseline-verified" else 1
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f"preservation: {error}")
