"""Run the standalone CPU F32 reference using explicitly bound local inputs."""

import argparse
from contextlib import redirect_stdout
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

from .compare_probes import check_case, read_object, validate_report
from .ternary.contract import identity


def verify_inputs(bindings, required):
    manifest, _ = read_object(bindings)
    if manifest["schema"] != "candle.lfm3.reference-inputs.v1" or not manifest["files"]:
        raise ValueError("expected a sealed LFM3 reference input list")
    root = bindings.resolve().parent
    seen = set()
    for file, expected in manifest["files"].items():
        path = (root / file).resolve(strict=True)
        if path in seen or identity(path) != expected:
            raise ValueError(f"reference input changed or was listed twice: {path}")
        seen.add(path)
    if not {path.resolve() for path in required} <= seen:
        raise ValueError("a consumed reference input is absent from the binding")
    return len(seen)


def run(args):
    config, _ = read_object(args.config)
    case, _ = read_object(args.case)
    check_case(case)
    context, vocab, chunk = case["context"], case["vocab_size"], case["reference"]["chunk"]
    if (
        case["reference"]["device"] != "cpu" or vocab != config["vocab_size"]
        or context > config["max_position_embeddings"]
    ):
        raise ValueError("case does not match the pinned CPU config")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    source = args.transformers_src.resolve()
    sys.path.insert(0, str(source))
    import torch
    import transformers
    from safetensors import safe_open

    if not Path(transformers.__file__).resolve().is_relative_to(source):
        raise ValueError("Transformers resolved outside the bound source directory")
    torch.set_num_threads(args.threads)
    package = types.ModuleType("lfm3_standalone_reference")
    package.__path__ = [str(args.model_code.resolve())]
    sys.modules[package.__name__] = package
    module = importlib.import_module(package.__name__ + ".modeling_lfm3")

    start = time.perf_counter()
    cfg = module.Lfm3Config(**config)
    cfg._attn_implementation = "eager"
    tokens, probes = case["tokens"], case["probes"]
    with torch.inference_mode():
        model = module.Lfm3ForCausalLM(cfg).cpu().float().eval()
        parameters = dict(model.named_parameters())
        with safe_open(args.weights, framework="pt", device="cpu") as weights:
            if set(weights.keys()) != set(parameters):
                raise ValueError("checkpoint tensor inventory differs")
            for name, parameter in parameters.items():
                weight = weights.get_tensor(name)
                if weight.shape != parameter.shape or weight.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected tensor shape or dtype: {name}")
                parameter.copy_(weight)
                del weight
        loaded = time.perf_counter()
        top_ids, probe_logits, cache = [], [], None
        for i in range(0, len(tokens), chunk):
            block = tokens[i:i + chunk]
            output = model(input_ids=torch.tensor([block]), past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            logits = output.logits.squeeze(0)
            if cache is None or logits.shape != (len(block), vocab) or logits.dtype != torch.float32:
                raise ValueError(f"reference cache or logits differ at position {i}")
            top_ids.extend(logits.argmax(dim=-1).tolist())
            probe_logits.extend(logits[:, probes].tolist())
    report = {
        "device": "cpu", "dtype": "f32", "chunk": chunk, "context": context, "tokens": tokens,
        "probes": probes, "top_ids": top_ids, "probe_logits": probe_logits,
        "load_ms": round((loaded - start) * 1000),
        "forward_ms": round((time.perf_counter() - loaded) * 1000),
    }
    validate_report(report, case, "reference")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "config", "weights", "bindings", "model-code", "transformers-src"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    required = [args.case, args.config, args.weights, Path(sys.executable),
                args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in (
        "modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py",
    ))
    try:
        count = verify_inputs(args.bindings, required)
        if args.verify_only:
            print(json.dumps({"verified_files": count}))
            return
        with redirect_stdout(sys.stderr):
            report = run(args)
        print(json.dumps(report, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
