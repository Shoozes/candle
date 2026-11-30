"""Bounded LFM3 FFN sensitivity measurement against a pinned BF16 teacher."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import types

from tools.lfm3.compare_probes import read_object, reject_constant, unique_object
from tools.lfm3.reference_probe import verify_inputs

from .ternary.contract import bind, canonical, check_bound, child, identity, write_json

LAYERS = (0, 12, 23)
BLOCK = 512
GROUP = 128
ROW_TILE = 128
SCHEMA = "candle.lfm3.ffn-sensitivity.v1"
COMPLETION_SCHEMA = "candle.lfm3.ffn-sensitivity-cpu-completion.v1"
LAYOUT = "row-major/224-bit-per-128/PTQ1_0/512-signed-hadamard"
INPUT_PATHS = ("config", "weights", "tokenizer", "cases", "bindings", "model-code", "transformers-src")
WEIGHTS = {"bytes": 3457635448, "sha256": "135922caef64e81e52af88ede8b7c3ddaa9d6da220a9737fb3065275dbfb4330"}
CONFIG_SHA = "8c6ae8b8f6d88c87cfb98cf4b5e34e943d0ee07e24215c4121b3159a46e1399d"
TOKENIZER_SHA = "7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701"


def roles():
    return tuple(f"model.layers.{i}.feed_forward.{role}" for i in LAYERS for role in ("w1", "w3", "w2"))


def signs(torch, width, device):
    indices = torch.arange(width)
    return torch.where((indices * 19 + indices // 7) % 11 < 5, 1.0, -1.0).to(device)


def rotate(torch, values, row_signs, *, inverse=False):
    width = values.shape[-1]
    if width % BLOCK or len(row_signs) != width:
        raise ValueError("LFM3 sensitivity rotation requires 512-wide blocks")
    source = values if inverse else values * row_signs
    flat = source.reshape(-1, BLOCK)
    stride = 1
    while stride < BLOCK:
        pairs = flat.reshape(-1, BLOCK // (stride * 2), 2, stride)
        left, right = pairs.unbind(2)
        flat = torch.stack((left + right, left - right), dim=2).reshape(-1, BLOCK)
        stride *= 2
    result = (flat * (1.0 / math.sqrt(BLOCK))).reshape(values.shape)
    return result * row_signs if inverse else result


def fit(torch, blocks, importance):
    """Minimize group error against the diagonal of rotated activation energy."""
    active = importance.expand_as(blocks)
    rms = blocks.square().mean(-1, keepdim=True).sqrt()
    abs_block = blocks.abs()
    best_error = torch.full_like(rms, float("inf"))
    best_codes = torch.zeros_like(blocks, dtype=torch.int8)
    best_scale = torch.zeros_like(rms, dtype=torch.float16)
    for multiplier in (0.5, 0.75, 1.0, 1.25, 1.5):
        keep = abs_block > rms * (multiplier / 2)
        weighted = active * keep
        scale = ((abs_block * weighted).sum(-1, keepdim=True)
                 / weighted.sum(-1, keepdim=True).clamp_min(1e-20)).to(torch.float16)
        codes = (blocks.sign() * keep).to(torch.int8)
        error = ((blocks - codes * scale.float()).square() * active).sum(-1, keepdim=True)
        winner = error < best_error
        best_error = torch.where(winner, error, best_error)
        best_codes = torch.where(winner, codes, best_codes)
        best_scale = torch.where(winner, scale, best_scale)
    return best_codes, best_scale


def encode_blocks(np, codes, scales):
    code_array = codes.cpu().numpy().reshape(-1, GROUP)
    out = np.empty((len(code_array), 28), dtype=np.uint8)
    for start, lanes, digits, target in ((0, 16, 5, 0), (80, 8, 5, 16), (120, 2, 4, 24)):
        group = code_array[:, start:start + lanes * digits].astype(np.int32).reshape(-1, digits, lanes)
        base3 = np.sum((group + 1) * np.array([3**i for i in reversed(range(digits))])[None, :, None], axis=1)
        padding = 3 if digits == 4 else 1
        out[:, target:target + lanes] = (base3 * padding * 256 + 242) // 243
    out[:, 26:] = scales.cpu().numpy().astype("<f2").reshape(-1, 1).view(np.uint8)
    return out


def decode_blocks(np, data):
    if data.shape[-1] != 28:
        raise ValueError("invalid PTQ1 block byte width")
    regions = []
    for start, lanes, digits in ((0, 16, 5), (16, 8, 5), (24, 2, 4)):
        lane_bytes = data[:, start:start + lanes].astype(np.int32)
        regions.extend(((lane_bytes * 3**i % 256) * 3 // 256 - 1).astype(np.int8) for i in range(digits))
    scales = np.ascontiguousarray(data[:, 26:]).view("<f2").reshape(-1, 1)
    if not np.isfinite(scales).all() or (scales < 0).any():
        raise ValueError("invalid PTQ1 scale")
    return np.concatenate(regions, axis=1), scales


def encode_cases(tokenizer, raw):
    if raw["schema"] != "candle.lfm3.ffn-pilot-cases.v1":
        raise ValueError("invalid calibration manifest")
    calibration = [tokenizer.encode(text, add_special_tokens=False).ids for text in raw["calibration"]]
    choice = [tokenizer.encode(str(k), add_special_tokens=False).ids for k in (1, 2)]
    if len(calibration) != 8 or not all(len(ids) >= 4 for ids in calibration) or any(len(ids) != 1 for ids in choice):
        raise ValueError("calibration or choice tokenization differs")
    names = [case["id"] for case in raw["held_out"]]
    if len(names) != 8 or len(set(names)) != len(names):
        raise ValueError("expected eight distinct held-out cases")
    held_out = []
    for case in raw["held_out"]:
        text = case["prompt"] + "\nAnswer (1 or 2):"
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if not ids or len(ids) > 128 or case["answer"] not in (1, 2) or ids in calibration:
            raise ValueError(f"invalid held-out case {case['id']}")
        held_out.append({"id": case["id"], "ids": ids, "answer": case["answer"]})
    return {"calibration": calibration, "held_out": held_out, "choice_ids": [c[0] for c in choice]}


def report_choices(cases, scores):
    rows = []
    for case, logits in zip(cases, scores, strict=True):
        if len(logits) != 2 or any(not math.isfinite(v) for v in logits):
            raise ValueError(f"invalid choice scores for {case['id']}")
        answer = case["answer"]
        selected = 1 if logits[0] >= logits[1] else 2
        margin = logits[answer - 1] - logits[2 - answer]
        loss = max(0, -margin) + math.log1p(math.exp(-abs(margin)))
        rows.append({"id": case["id"], "answer": answer, "selected": selected,
                     "choice_margin": margin, "choice_nll": loss})
    return {"cases": rows, "correct": sum(row["answer"] == row["selected"] for row in rows),
            "mean_choice_nll": sum(row["choice_nll"] for row in rows) / len(rows)}


def generate_scores(torch, model, held_out, choices, device):
    scores = []
    for case in held_out:
        logits = model(input_ids=torch.tensor([case["ids"]], device=device), use_cache=False).logits
        scores.append(logits[0, -1, choices].tolist())
    return report_choices(held_out, scores)


def calibrate(torch, model, modules, cases, device):
    accumulated = {}
    hooks = []
    for name, module in modules.items():
        width = module.in_features
        state = {"energy": torch.zeros(width, device=device), "tokens": 0}
        row_signs = signs(torch, width, device)
        accumulated[name] = state

        def capture(_module, args, state=state, row_signs=row_signs):
            x = args[0].reshape(-1, len(row_signs))
            state.setdefault("probe", x[0].clone())
            state["energy"] += rotate(torch, x, row_signs).square().sum(0)
            state["tokens"] += len(x)

        hooks.append(module.register_forward_pre_hook(capture))
    try:
        for ids in cases:
            model(input_ids=torch.tensor([ids], device=device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return accumulated


def projection_artifact(torch, np, module, state, path, *, compress):
    weights = module.weight
    out, width = weights.shape
    row_signs = signs(torch, width, weights.device)
    rotation_error = None
    if compress:
        if state["tokens"] <= 0:
            raise ValueError("projection did not observe calibration input")
        importance = state["energy"] / state["tokens"]
        if not importance.isfinite().all() or importance.mean() <= 0:
            raise ValueError("invalid calibration activations")
        importance = (importance / importance.mean()).clamp_min(0.01).reshape(1, -1, GROUP)
        probe = state["probe"]
        sample = weights[:32]
        expected = sample @ probe
        actual = rotate(torch, sample, row_signs) @ rotate(torch, probe, row_signs)
        rotation_error = (actual - expected).abs().max().item()
        if not math.isfinite(rotation_error) or rotation_error > 1e-4 * max(1, expected.abs().max().item()):
            raise ValueError(f"floating-point rotation mismatch: {rotation_error}")
    relative_error = [0.0, 0.0]
    with path.open("xb" if compress else "rb") as stream:
        for start in range(0, out, ROW_TILE):
            original = weights[start:start + ROW_TILE]
            count = original.numel() // GROUP
            if compress:
                transformed = rotate(torch, original, row_signs).reshape(len(original), -1, GROUP)
                codes, scales = fit(torch, transformed, importance)
                blob = encode_blocks(np, codes, scales)
                stream.write(blob.tobytes())
            else:
                raw = stream.read(count * 28)
                if len(raw) != count * 28:
                    raise ValueError(f"truncated PTQ1 payload: {path}")
                blob = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 28)
            decoded, decoded_scales = decode_blocks(np, blob)
            if compress and not np.array_equal(decoded, codes.cpu().numpy().reshape(-1, GROUP)):
                raise ValueError("PTQ1 code readback differs")
            dense = torch.from_numpy(decoded.astype(np.float32) * decoded_scales.astype(np.float32))
            dense = rotate(torch, dense.to(weights.device).reshape_as(original), row_signs, inverse=True)
            relative_error[0] += (original - dense).square().sum().item()
            relative_error[1] += original.square().sum().item()
            original.copy_(dense)
        if not compress and stream.read(1):
            raise ValueError(f"trailing PTQ1 payload bytes: {path}")
    return {"shape": [out, width], "bytes": out * width // GROUP * 28,
            "rotation_max_abs": rotation_error, "relative_weight_rmse": math.sqrt(relative_error[0] / relative_error[1])}


def load_model(torch, args, device):
    from accelerate import init_empty_weights
    from safetensors import safe_open

    config, _ = read_object(args.config)
    source = args.transformers_src.resolve()
    sys.path.insert(0, str(source))
    import transformers

    if not Path(transformers.__file__).resolve().is_relative_to(source):
        raise ValueError("Transformers resolved outside the bound tree")
    package = types.ModuleType("lfm3_sensitivity_reference")
    package.__path__ = [str(args.model_code.resolve())]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__ + ".modeling_lfm3")
    cfg = module.Lfm3Config(**config)
    cfg._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        model = module.Lfm3ForCausalLM(cfg).eval()
    pointers = dict(model.named_parameters())
    tied = {"lm_head.weight": "model.embed_tokens.weight"}
    if not cfg.tie_word_embeddings or model._tied_weights_keys != tied:
        raise ValueError("the pinned model's shared embedding and output head differ")
    with safe_open(args.weights, framework="pt", device="cpu") as stream:
        if set(stream.keys()) != set(pointers) - tied.keys():
            raise ValueError("source tensor inventory differs")
        for name in stream.keys():
            parameter = pointers[name]
            value = stream.get_tensor(name)
            if value.shape != parameter.shape or value.dtype != torch.bfloat16:
                raise ValueError(f"unexpected weight shape or dtype: {name}")
            parent, _, leaf = name.rpartition(".")
            module = model.get_submodule(parent)
            weight = value.to(device=device, dtype=torch.float32)
            setattr(module, leaf, torch.nn.Parameter(weight, requires_grad=False))
            del value
    model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(device)


def verify_reference_inputs(args, interpreter):
    source = Path(__file__).parent
    required = [args.config, args.weights, args.tokenizer, args.cases, interpreter, Path(__file__),
                source / "compare_probes.py", source / "reference_probe.py", source / "ternary/contract.py",
                args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    verify_inputs(args.bindings, required)
    if (identity(args.config)["sha256"] != CONFIG_SHA or identity(args.tokenizer)["sha256"] != TOKENIZER_SHA):
        raise ValueError("the selected LFM3 config or tokenizer differs")
    binding, _ = read_object(args.bindings)
    root = args.bindings.resolve().parent
    files = {(root / name).resolve(): entry for name, entry in binding["files"].items()}
    if files.get(args.weights.resolve()) != WEIGHTS:
        raise ValueError("the selected LFM3 weights are absent from the pinned binding")
    return {
        name: {path.relative_to(source).as_posix(): entry for path, entry in files.items() if path.is_relative_to(source)}
        for name, source in (("model-code", args.model_code.resolve()), ("transformers-src", args.transformers_src.resolve()))
    }


def cpu_completion(packed, job_path, *, replay=None):
    """Verify the producing Job and its finished CPU output without loading the teacher."""
    job, _ = read_object(job_path)
    if (job.get("contract") != "candle-lfm2-vl-bounded-oracle-v1"
            or type(job.get("child_exit_code")) is not int or job["child_exit_code"] != 0
            or job.get("termination_reason") != "exited" or "error" not in job or job["error"] is not None
            or any(type(job.get(field)) is not int or job[field] <= 0 for field in
                   ("pid", "timeout_seconds", "max_job_memory_bytes"))
            or any(job.get(field) is not True for field in
                   ("job_assigned", "assigned_before_resume", "resumed", "pid_absent_after_cleanup"))):
        raise ValueError("sensitivity replay requires a successful CPU Job and verified cleanup")

    argv = job.get("arguments")
    if not isinstance(argv, list) or any(not isinstance(arg, str) for arg in argv):
        raise ValueError("CPU Job is missing the sensitivity fitter command")
    entry = ["-m", "tools.lfm3.ffn_sensitivity"]
    if argv[:4] == ["-B", "-X", "faulthandler", "-m"]:
        argv = argv[3:]
    elif argv[:1] == ["-B"]:
        argv = argv[1:]
    options = argv[2:]
    flags, values = options[::2], options[1::2]
    required = {f"--{name}" for name in (*INPUT_PATHS, "device", "output")}
    if (job.get("arguments_redacted") is not False or argv[:2] != entry
            or len(flags) != len(values) or len(flags) != len(set(flags))
            or set(flags) - {"--threads"} != required
            or any(not value or value.startswith("--") for value in values)):
        raise ValueError("CPU Job must run the sensitivity fitter without replay options")
    arguments = dict(zip(flags, values, strict=True))
    cwd = Path(job["working_directory"])
    output = (cwd / arguments["--output"]).resolve()
    if (arguments["--device"] != "cpu" or not cwd.is_absolute()
            or cwd.resolve() != Path(__file__).resolve().parents[2]
            or packed.resolve() != output / "packed"):
        raise ValueError("CPU Job did not produce the selected packed sensitivity directory")
    inputs = argparse.Namespace(**{name.replace("-", "_"): cwd / arguments[f"--{name}"] for name in INPUT_PATHS})

    report_path = output / "report.json"
    if not report_path.is_file():
        raise ValueError("CPU sensitivity report is missing; the packed run is incomplete")
    report, _ = read_object(report_path)
    log = Path(job["combined_log_path"]).read_bytes()
    if len(log) != job["combined_log_bytes"] or sha256(log).hexdigest() != job["combined_log_sha256"]:
        raise ValueError("CPU Job log differs from the terminal receipt")
    results = [line for line in log.decode("utf-8-sig").splitlines() if line.lstrip().startswith("{")]
    if (len(results) != 1 or canonical(json.loads(results[0], object_pairs_hook=unique_object,
                                                  parse_constant=reject_constant)) != canonical(report)):
        raise ValueError("CPU Job log does not bind the completed sensitivity report")

    manifest_path = child(packed, "manifest.json")
    manifest, manifest_sha = read_object(manifest_path)
    packed_identity = identity(manifest_path)
    cases = identity(inputs.cases)
    if (manifest.get("schema") != SCHEMA or manifest.get("weights") != WEIGHTS or manifest.get("cases") != cases
            or manifest.get("layout") != LAYOUT or packed_identity["sha256"] != manifest_sha
            or set(manifest["files"]) != {f"{name}.ptq1" for name in roles()}):
        raise ValueError("PTQ1 sensitivity manifest differs from the frozen inputs or projection inventory")
    individual = report.get("individual")
    if (report.get("schema") != SCHEMA or report.get("device") != "cpu" or report.get("layers") != list(LAYERS)
            or report.get("packed_manifest") != packed_identity
            or not isinstance(individual, dict) or set(individual) != set(roles())
            or any(not isinstance(scores, dict) or not scores.get("cases")
                   for scores in (report.get("teacher"), report.get("candidate"), *individual.values()))):
        raise ValueError("CPU sensitivity report does not qualify the completed packed manifest")
    check_bound(packed, manifest["files"])

    interpreter = Path(job["executable_path"])
    if identity(interpreter) != {"sha256": job["executable_sha256"], "bytes": job["executable_bytes"]}:
        raise ValueError("CPU sensitivity interpreter differs from the Job receipt")
    source_bindings = verify_reference_inputs(inputs, interpreter)
    if replay is not None and verify_reference_inputs(replay, Path(sys.executable)) != source_bindings:
        raise ValueError("replay reference source differs from the CPU sensitivity fit")
    return {"schema": COMPLETION_SCHEMA, "terminal_path": str(job_path.resolve()), "terminal": identity(job_path),
            "report": identity(report_path), "bindings": identity(inputs.bindings), "cases": cases,
            "packed_manifest": packed_identity}


def verify_replay(args):
    if args.cpu_completion is None:
        raise ValueError("--packed requires --cpu-completion from a successful CPU sensitivity run")
    saved, _ = read_object(args.cpu_completion)
    if saved.get("schema") != COMPLETION_SCHEMA or saved.get("cases") != identity(args.cases):
        raise ValueError("CPU sensitivity completion does not bind the selected cases")
    terminal = Path(saved.get("terminal_path", ""))
    if not terminal.is_absolute() or not terminal.is_file():
        raise ValueError("CPU sensitivity Job terminal is missing from its recorded path")
    if saved.get("terminal") != identity(terminal):
        raise ValueError("CPU sensitivity terminal differs from the completion record")
    if saved != cpu_completion(args.packed, terminal, replay=args):
        raise ValueError("CPU sensitivity completion differs from the verified run")


def run(args, raw):
    compress = args.packed is None
    if compress:
        if args.device != "cpu" or args.cpu_completion is not None:
            raise ValueError("a fresh sensitivity fit requires CPU; --cpu-completion is for --packed replay")
        verify_reference_inputs(args, Path(sys.executable))
    else:
        verify_replay(args)

    import numpy as np
    import torch
    from tokenizers import Tokenizer

    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090":
            raise ValueError("CUDA pilot requires the pinned RTX 4090")
        torch.cuda.set_per_process_memory_fraction(0.65)
        torch.cuda.reset_peak_memory_stats()
    cases = encode_cases(Tokenizer.from_file(str(args.tokenizer)), raw)
    output = args.output
    output.mkdir()
    write_json(output / "token-cases.json", cases)
    timer = time.perf_counter()
    with torch.inference_mode():
        print("Loading pinned BF16 checkpoint for F32 execution", file=sys.stderr, flush=True)
        model = load_model(torch, args, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        load_seconds = time.perf_counter() - timer
        weights_bound = identity(args.weights)
        if weights_bound != WEIGHTS:
            raise ValueError("teacher checkpoint changed during load")
        modules = {name: model.get_submodule(name) for name in roles()}
        print("Scoring held-out teacher cases", file=sys.stderr, flush=True)
        teacher = generate_scores(torch, model, cases["held_out"], cases["choice_ids"], device)
        if compress:
            activation = calibrate(torch, model, modules, cases["calibration"], device)
            artifacts = output / "packed"
            artifacts.mkdir()
        else:
            artifacts = args.packed
            activation = {}
        start = time.perf_counter()
        stats = {}
        individual = {}
        for name, module in modules.items():
            print(f"Measuring {name}", file=sys.stderr, flush=True)
            original = module.weight.clone() if compress else None
            stats[name] = projection_artifact(
                torch, np, module, activation.get(name),
                child(artifacts, f"{name}.ptq1"), compress=compress,
            )
            if compress:
                individual[name] = generate_scores(torch, model, cases["held_out"], cases["choice_ids"], device)
                module.weight.copy_(original)
        if compress:
            files = bind(artifacts, [f"{name}.ptq1" for name in stats])
            if any(files[f"{name}.ptq1"]["bytes"] != result["bytes"] for name, result in stats.items()):
                raise ValueError("PTQ1 pilot payload size differs")
            for name, module in modules.items():
                projection_artifact(torch, np, module, None, child(artifacts, f"{name}.ptq1"), compress=False)
        candidate = generate_scores(torch, model, cases["held_out"], cases["choice_ids"], device)
        if device.type == "cuda":
            torch.cuda.synchronize()
    if compress:
        write_json(artifacts / "manifest.json", {"schema": SCHEMA, "weights": weights_bound,
                   "cases": identity(args.cases), "files": files, "projections": stats, "layout": LAYOUT})
    return {"schema": SCHEMA, "device": args.device, "layers": list(LAYERS),
            "teacher": teacher, "candidate": candidate, "individual": individual,
            "teacher_load_seconds": load_seconds,
            "compression_and_candidate_seconds": time.perf_counter() - start,
            "packed_manifest": identity(artifacts / "manifest.json"),
            "peak_cuda_allocated": torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
            "peak_cuda_reserved": torch.cuda.max_memory_reserved() if device.type == "cuda" else 0}


def main():
    if sys.argv[1:2] == ["seal-cpu-run"]:
        parser = argparse.ArgumentParser(prog=f"{sys.argv[0]} seal-cpu-run", description=cpu_completion.__doc__)
        for name in ("packed", "job", "output"):
            parser.add_argument("--" + name, required=True, type=Path)
        args = parser.parse_args(sys.argv[2:])
        try:
            write_json(args.output, cpu_completion(args.packed, args.job))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.exit(2, f"{exc}\n")
        return

    parser = argparse.ArgumentParser(description=__doc__, epilog="Seal a completed CPU fit with seal-cpu-run --help.")
    for name in (*INPUT_PATHS, "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--threads", choices=range(1, 9), default=6, type=int)
    parser.add_argument("--packed", type=Path)
    parser.add_argument("--cpu-completion", type=Path)
    args = parser.parse_args()
    try:
        raw, _ = read_object(args.cases)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        with redirect_stdout(sys.stderr):
            result = run(args, raw)
        write_json(args.output / "report.json", result)
        print(json.dumps(result, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
