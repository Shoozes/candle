"""Run the standalone CPU F32 reference using explicitly bound local inputs."""

import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types

from .compare_probes import check_case, read_object, validate_report
from .ternary.contract import identity

REAL_W3_CANDIDATE_SHA = "06d7f8b112f007991a9dc9f12a179b908ce43367ea8a6d92c07ae5927e46b343"
REAL_W3_ROLE = "model.layers.0.feed_forward.w3.weight"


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
    packed_binding = None
    if args.real_admission is not None:
        if chunk != 4 or len(case["tokens"]) != 5:
            raise ValueError("real packed reference requires four prefill tokens and one cached decode token")
        packed_binding = verify_real_admission(args, config)
        packed_bytes = args.packed_w3.read_bytes()
        if len(packed_bytes) != packed_binding["bytes"] or sha256(packed_bytes).hexdigest() != packed_binding["sha256"]:
            raise ValueError("packed w3 sidecar changed while reading")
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
        if packed_binding is not None:
            from .ternary.real_oracle import project_w3

            class PackedW3(torch.nn.Module):
                def __init__(self, packed_bytes):
                    super().__init__()
                    self.packed_bytes = packed_bytes

                def forward(self, inputs):
                    values = inputs.detach().to(device="cpu", dtype=torch.float32).numpy()
                    projected = project_w3(values, self.packed_bytes)
                    return torch.as_tensor(projected, dtype=inputs.dtype, device=inputs.device)

            try:
                w3_module = model.model.layers[0].feed_forward
                if tuple(w3_module.w3.weight.shape) != (7680, 2048):
                    raise ValueError("pinned layer-0 w3 reference shape differs")
                w3_module.w3 = PackedW3(packed_bytes)
            except (AttributeError, IndexError, OSError) as error:
                raise ValueError(f"cannot bind packed w3 to the pinned LFM3 teacher: {error}") from error
        parameters = dict(model.named_parameters())
        with safe_open(args.weights, framework="pt", device="cpu") as weights:
            expected = set(parameters)
            if packed_binding is not None:
                expected.add(REAL_W3_ROLE)
            if set(weights.keys()) != expected:
                raise ValueError("checkpoint tensor inventory differs")
            for name, parameter in parameters.items():
                weight = weights.get_tensor(name)
                if weight.shape != parameter.shape or weight.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected tensor shape or dtype: {name}")
                parameter.copy_(weight)
                del weight
        loaded = time.perf_counter()
        top_ids, probe_logits, cache, all_logits = [], [], None, []
        for i in range(0, len(tokens), chunk):
            block = tokens[i:i + chunk]
            output = model(input_ids=torch.tensor([block]), past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            logits = output.logits.squeeze(0)
            if cache is None or logits.shape != (len(block), vocab) or logits.dtype != torch.float32:
                raise ValueError(f"reference cache or logits differ at position {i}")
            if args.check_cache:
                all_logits.append(logits.detach().clone())
            top_ids.extend(logits.argmax(dim=-1).tolist())
            probe_logits.extend(logits[:, probes].tolist())
        cache_check_passed = None
        if args.check_cache:
            replay_cache = None
            replay_logits = []
            for i in range(0, len(tokens), chunk):
                block = tokens[i:i + chunk]
                output = model(input_ids=torch.tensor([block]), past_key_values=replay_cache, use_cache=True)
                replay_cache = output.past_key_values
                logits = output.logits.squeeze(0)
                if replay_cache is None or logits.shape != (len(block), vocab):
                    raise ValueError(f"fresh-cache replay failed at position {i}")
                replay_logits.append(logits.detach())
            cache_check_passed = len(replay_logits) == len(all_logits) and all(
                torch.equal(original, replay) for original, replay in zip(all_logits, replay_logits, strict=True)
            )
            if not cache_check_passed:
                raise ValueError("prefill, cached single-token decode and fresh-cache reset replay differ")
    report = {
        "device": "cpu", "dtype": "f32", "chunk": chunk, "context": context, "tokens": tokens,
        "probes": probes, "top_ids": top_ids, "probe_logits": probe_logits,
        "load_ms": round((loaded - start) * 1000),
        "forward_ms": round((time.perf_counter() - loaded) * 1000),
    }
    if packed_binding is not None:
        report["packed_w3"] = packed_binding
        report["cache_check_passed"] = cache_check_passed
    validate_report(report, case, "reference")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("case", "config", "weights", "bindings", "model-code", "transformers-src"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--real-admission", type=Path)
    parser.add_argument("--packed-w3", type=Path)
    parser.add_argument("--check-cache", action="store_true")
    args = parser.parse_args()
    entry_point = Path(__file__).resolve()
    required = [entry_point, args.case, args.config, args.weights, Path(sys.executable),
                args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in (
        "modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py",
    ))
    if args.real_admission is not None:
        if args.packed_w3 is None or not args.check_cache:
            parser.error("--real-admission requires --packed-w3 and --check-cache")
        required.extend((args.real_admission, args.packed_w3, entry_point.parent / "ternary/real_oracle.py"))
    elif args.packed_w3 is not None or args.check_cache:
        parser.error("--packed-w3 and --check-cache require --real-admission")
    try:
        count = verify_inputs(args.bindings, required)
        if args.verify_only:
            if args.real_admission is not None:
                verify_real_admission(args, read_object(args.config)[0])
            print(json.dumps({"verified_files": count}))
            return
        with redirect_stdout(sys.stderr):
            report = run(args)
        print(json.dumps(report, allow_nan=False))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.exit(2, f"{error}\n")


def verify_real_admission(args, config):
    admission, admission_sha = read_object(args.real_admission)
    candidate = admission.get("candidate")
    if (admission.get("schema") != "candle.lfm3.real-checkpoint-admission.v1"
            or admission.get("inputs_verified") is not True or admission.get("model_runs") != 0
            or not isinstance(candidate, dict)):
        raise ValueError("expected a model-free LFM3 real checkpoint admission")
    canonical_candidate = (json.dumps(candidate, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if sha256(canonical_candidate).hexdigest() != REAL_W3_CANDIDATE_SHA or admission.get("candidate_sha256") != REAL_W3_CANDIDATE_SHA:
        raise ValueError("admission candidate hash mismatch")
    identities = {
        "config": identity(args.config), "weights": identity(args.weights),
        "packed": identity(args.packed_w3),
    }
    for name in ("config", "packed"):
        if candidate["assets"].get(name) != identities[name]:
            raise ValueError(f"{name} differs from the admitted candidate")
    if candidate["source_shard"] != identities["weights"]:
        raise ValueError("teacher checkpoint differs from the admitted shard")
    if candidate["checkpoint"]["revision"] != "1da06bec6a819da10b54c67e5c90972b46d81871":
        raise ValueError("unsupported LFM3 checkpoint revision")
    if candidate["replaced_tensor"]["role"] != REAL_W3_ROLE or candidate["replaced_tensor"]["packed"] != identities["packed"]:
        raise ValueError("packed w3 bytes differ from the admitted payload")
    if candidate["tied_embedding_output_role"] != "model.embed_tokens.weight" or not config["tie_word_embeddings"]:
        raise ValueError("admitted teacher must use the single tied embedding/output table")
    w3 = candidate["replaced_tensor"]["source"]
    if w3["shape"] != [config["intermediate_size"], config["hidden_size"]] or w3["dtype"] != "BF16":
        raise ValueError("admitted layer-0 w3 source extent differs from the teacher config")
    return {"admission_sha256": admission_sha, **identities["packed"]}


if __name__ == "__main__":
    main()
