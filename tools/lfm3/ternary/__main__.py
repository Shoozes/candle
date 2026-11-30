"""Offline LFM3 fixture conversion, inference and pinned checkpoint admission."""

import argparse
import math
import os
import struct
import subprocess
import sys
from pathlib import Path

from tools.lfm3.compare_probes import compare, read_object
from tools.lfm3.extract_bounded_report import report_from_job

from . import admit, fixture, real_bundle, real_gguf, reference, scale_derivative
from .contract import MIXED_POLICY, POLICY, ROOT, canonical, check_bound, child, identity, require_stage, seal, write_json
from .source import scan_shard

FFN_SUFFIXES = ("feed_forward.w1.weight", "feed_forward.w3.weight", "feed_forward.w2.weight")


def validate_source_roles(config, tensors):
    vocab, hidden, intermediate, layers = (
        config[key] for key in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers")
    )
    if any(type(n) is not int or n <= 0 for n in (vocab, hidden, intermediate, layers)):
        raise ValueError("invalid LFM3 dimensions in source config")
    if config.get("tie_word_embeddings") is not True or "lm_head.weight" in tensors:
        raise ValueError("expected one shared embedding/output table")
    if tensors.get("model.embed_tokens.weight", {}).get("shape") != [vocab, hidden]:
        raise ValueError("shared embedding/output table is missing or has the wrong shape")

    ffn_tensors = {name for name in tensors if name.endswith(FFN_SUFFIXES)}
    if len(ffn_tensors) != layers * len(FFN_SUFFIXES):
        raise ValueError("incomplete or extra LFM3 FFN tensor roles")
    for index in range(layers):
        for suffix, shape in zip(
            FFN_SUFFIXES, ([intermediate, hidden], [intermediate, hidden], [hidden, intermediate]), strict=True
        ):
            name = f"model.layers.{index}.{suffix}"
            if tensors.get(name, {}).get("shape") != shape:
                raise ValueError(f"missing or incorrectly shaped LFM3 FFN tensor: {name}")


def inspect(source, config_path=None):
    config_path = config_path if config_path is not None else child(source, "config.json")
    config_binding = identity(config_path)
    config, config_sha256 = read_object(config_path)
    if config_sha256 != config_binding["sha256"]:
        raise ValueError("source config changed while reading")
    index_path = child(source, "model.safetensors.index.json")
    files = {}
    weight_map = None
    if index_path.is_file():
        index_binding = identity(index_path)
        index, index_sha256 = read_object(index_path)
        if index_sha256 != index_binding["sha256"]:
            raise ValueError("source weight map changed while reading")
        weight_map = index["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("invalid weight map")
        names = sorted(set(weight_map.values()))
        files[index_path.name] = index_binding
    else:
        names = ["model.safetensors"]
    tensors = {}
    for name in names:
        scan = scan_shard(child(source, name))
        files[name] = scan["file"]
        for tensor, item in scan["tensors"].items():
            if tensor in tensors or (weight_map is not None and weight_map.get(tensor) != name):
                raise ValueError(f"invalid tensor binding or extent for {tensor}")
            tensors[tensor] = {key: item[key] for key in ("shape", "dtype", "bytes")}
    if weight_map is not None and set(weight_map) != set(tensors):
        raise ValueError("weight map contains missing tensors")
    validate_source_roles(config, tensors)
    optional = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
    for name in optional:
        asset = child(source, name)
        if asset.is_file():
            files[name] = identity(asset)
    return {
        "schema": "candle.lfm3.source-inventory.v1",
        "config": {"path": str(config_path.resolve()), **config_binding},
        "files": {name: files[name] for name in sorted(files)},
        "tensors": tensors, "tied": True, "source": str(source.resolve()),
    }


def plan(inventory, policy):
    if inventory["schema"] != "candle.lfm3.source-inventory.v1" or inventory["tied"] is not True:
        raise ValueError("expected a tied LFM3 source inventory")
    if inspect(Path(inventory["source"]), Path(inventory["config"]["path"])) != inventory:
        raise ValueError("source files or tensor inventory changed since inspection")
    totals = {}
    for name, tensor in inventory["tensors"].items():
        shape, dtype = tensor["shape"], tensor["dtype"]
        size = tensor["bytes"]
        if name.endswith(FFN_SUFFIXES):
            if shape[-1] % 512:
                raise ValueError(f"unsupported 512-wide FFN transform at {name}")
            dtype, size = "PTQ1_0", math.prod(shape) // 128 * 28
        elif policy == "compact-v1" and name == "model.embed_tokens.weight":
            if shape[-1] % 32:
                raise ValueError(f"unaligned embedding width at {name}")
            dtype, size = "Q8_0", math.prod(shape) // 32 * 34
        elif policy == "compact-v1" and (
            ".self_attn." in name and "_proj.weight" in name
            or name.endswith((".conv.in_proj.weight", ".conv.out_proj.weight"))
        ):
            if shape[-1] % 256:
                raise ValueError(f"unaligned Q4_K width at {name}")
            dtype, size = "Q4_K", math.prod(shape) // 256 * 144
        totals[dtype] = totals.get(dtype, 0) + size
    if "PTQ1_0" not in totals:
        raise ValueError("no LFM3 FFNs in the source inventory")
    return {"policy": policy, "weight_payload_bytes": sum(totals.values()), "bytes_by_dtype": totals}


def infer(bundle, binary, sha256, output):
    manifest = read_object(bundle / "manifest.json")[0]
    policy = manifest["policy"]
    proof = require_stage(bundle, "fixture-export", fixture.BUNDLE_FILES, policy=policy)
    tensors = fixture.load_bundle(bundle, policy=policy)
    exe = binary.resolve(strict=True)
    binary_identity = identity(exe)
    if binary_identity["sha256"] != sha256:
        raise ValueError("selected Candle binary digest differs")
    output.mkdir()
    arguments = [
        "--packed-manifest", str((bundle / "manifest.json").resolve()),
        "--tokens", ",".join(map(str, fixture.CASE["tokens"])),
        "--probes", ",".join(map(str, fixture.CASE["probes"])),
        "--context", str(fixture.CASE["context"]),
        "--chunk", str(fixture.CASE["candidate"]["chunk"]),
        "--check-cache",
    ]
    expected = reference.report(tensors, policy=policy)
    write_json(output / "case.json", fixture.CASE)
    write_json(output / "reference.json", expected)
    job = (output / "job.json").resolve()
    log = (output / "probe.log").resolve()
    spec = output / "invocation.json"
    write_json(spec, {"executable": str(exe), "sha256": sha256, "arguments": arguments,
                      "receipt": str(job), "log": str(log)})
    env = dict(os.environ, RAYON_NUM_THREADS="2", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with (output / "launcher.log").open("xb") as launcher:
        run = subprocess.run(
            ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(ROOT / "scripts/lfm3/run-owned-probe.ps1"),
             "-Spec", str(spec.resolve())],
            env=env, stdout=launcher, stderr=subprocess.STDOUT, check=False,
        )
    if run.returncode != 0:
        raise ValueError(f"owned Candle Job failed ({run.returncode}): {output / 'launcher.log'}")
    actual = report_from_job(job, fixture.CASE, "candidate", executable_sha256=sha256, log_path=log)
    inventory = {r["name"]: r for r in fixture.layout(policy)}
    packed = [r for r in inventory.values() if r["dtype"] == "ptq1_0"]
    dense = [r for r in inventory.values() if r["dtype"] == "f32"]
    expected_residency = {
        "packed_tensor_count": len(packed),
        "packed_weight_bytes": sum(fixture.size_of(r) for r in packed),
        "shared_embedding_head": True,
    }
    if policy == MIXED_POLICY:
        expected_residency.update(
            dense_tensor_count=len(dense),
            dense_weight_bytes=sum(fixture.size_of(r) for r in dense),
        )
    if any(actual.get(key) != value for key, value in expected_residency.items()):
        raise ValueError("Candle packed residency differs")
    if actual.get("cache_check_passed") is not True:
        raise ValueError("Candle cache refusal and reset replay did not pass")
    comparison = compare(expected, actual, fixture.CASE)
    check_bound(bundle, proof["files"])
    if identity(exe) != binary_identity:
        raise ValueError("Candle binary changed while running fixture")
    result = {"comparison": comparison, "packed": expected_residency, "binary": binary_identity}
    write_json(output / "comparison.json", result)
    seal(output, "fixture-infer", ["case.json", "reference.json", "job.json", "probe.log",
         "invocation.json", "comparison.json", "preflight.json", "postflight.json"],
         inputs={"bundle": identity(bundle / "stage.json"), "binary": binary_identity}, policy=policy)
    return result


def regrade(cases, outputs):
    expected = {}
    for case in cases["cases"]:
        name = case["id"]
        if not isinstance(name, str) or not name or name in expected:
            raise ValueError(f"invalid or duplicate case ID: {name}")
        expected[name] = case
    if not expected:
        raise ValueError("no frozen cases")
    verdicts = {}
    for output in outputs["outputs"]:
        name = output["id"]
        if name not in expected or name in verdicts:
            raise ValueError(f"unexpected or duplicate output ID: {name}")
        status = output["status"]
        if status not in ("complete", "truncated", "runtime-error", "malformed"):
            raise ValueError(f"unknown output status: {status}")
        verdict = status
        if status == "complete":
            verdict = "pass" if canonical(output["value"]) == canonical(expected[name]["expected"]) else "wrong"
        verdicts[name] = {"family": expected[name]["family"], "verdict": verdict}
    for name in sorted(expected.keys() - verdicts.keys()):
        verdicts[name] = {"family": expected[name]["family"], "verdict": "missing"}
    return {"cases": len(expected), "passed": sum(r["verdict"] == "pass" for r in verdicts.values()),
            "verdicts": verdicts}


def parser():
    app = argparse.ArgumentParser(description=__doc__)
    commands = app.add_subparsers(dest="command", required=True)
    admission = commands.add_parser("admit", help="verify the one pinned real mixed checkpoint without inference")
    for flag in ("weights", "config", "tokenizer", "tokenizer-config", "chat-template", "generation-config",
                 "packed", "packed-manifest", "host-report", "output"):
        admission.add_argument(f"--{flag}", required=True, type=Path)
    production = commands.add_parser("export-real", help="export the verified pinned single-w3 checkpoint")
    production.add_argument("--admission", required=True, type=Path)
    production.add_argument("--bundle", required=True, type=Path)
    gguf = commands.add_parser("export-real-gguf", help="package the unchanged single-w3 bundle as GGUF")
    for flag in ("bundle", "receipt", "output"):
        gguf.add_argument(f"--{flag}", required=True, type=Path)
    gguf.add_argument("--receipt-sha256", required=True)
    verification = commands.add_parser("verify-real-gguf", help="verify a selected real single-w3 GGUF package")
    verification.add_argument("--package", required=True, type=Path)
    verification.add_argument("--manifest-sha256", required=True)
    derivative = commands.add_parser("export-real-gguf-scale-derivative", help="seal an LFM3 GGUF scale-only derivative")
    derivative.add_argument("--retuned", required=True, type=Path, help="raw PTQ1_0 payload before checkpoint reload")
    derivative.add_argument("--reloaded", type=Path, help="optional independently written payload after checkpoint reload")
    derivative.add_argument("--output", required=True, type=Path)
    verify_derivative = commands.add_parser("verify-real-gguf-scale-derivative", help="verify a sealed scale derivative")
    verify_derivative.add_argument("--derivative", required=True, type=Path)
    verify_derivative.add_argument("--derivative-sha256", required=True)
    exchange = commands.add_parser("verify-scale-recovery-fixture",
                                   help="verify producer outputs against the synthetic native replay fixture")
    exchange.add_argument("--parent-manifest-sha256", required=True)
    for flag in ("retuned", "reloaded", "output"):
        exchange.add_argument(f"--{flag}", required=True, type=Path)
    for command in (derivative, verify_derivative):
        command.add_argument("--package", required=True, type=Path)
        command.add_argument("--manifest-sha256", required=True)
    inspection = commands.add_parser("inspect")
    inspection.add_argument("source", type=Path)
    inspection.add_argument("--config", type=Path, help="Explicit config when stored outside the weights directory")
    planning = commands.add_parser("plan")
    planning.add_argument("inventory", type=Path)
    planning.add_argument("--policy", choices=("diagnostic-ffn", "compact-v1"), default="compact-v1")
    orchestration = commands.add_parser("fixture")
    orchestration.add_argument("run", type=Path)
    orchestration.add_argument("--policy", choices=(POLICY, MIXED_POLICY), default=POLICY)
    packing = commands.add_parser("export")
    packing.add_argument("state", type=Path)
    packing.add_argument("bundle", type=Path)
    packing.add_argument("--policy", choices=(POLICY, MIXED_POLICY), default=POLICY)
    commands.add_parser("verify").add_argument("bundle", type=Path)
    runtime = commands.add_parser("infer")
    runtime.add_argument("bundle", type=Path)
    runtime.add_argument("result", type=Path)
    for cmd in (orchestration, runtime):
        cmd.add_argument("--candle-exe", required=True, type=Path)
        cmd.add_argument("--candle-sha256", required=True)
    scoring = commands.add_parser("regrade")
    scoring.add_argument("cases", type=Path)
    scoring.add_argument("outputs", type=Path)
    return app


def main():
    args = parser().parse_args()
    try:
        match args.command:
            case "admit":
                result = admit.admission(args)
            case "export-real":
                result = real_bundle.export(args.admission, args.bundle)
            case "export-real-gguf":
                result = real_gguf.export(args.bundle, args.receipt, args.receipt_sha256, args.output)
            case "verify-real-gguf":
                result = real_gguf.verify(args.package, args.manifest_sha256)
            case "export-real-gguf-scale-derivative":
                result = scale_derivative.export(args.package, args.manifest_sha256, args.retuned, args.output,
                                                 reloaded=args.reloaded)
            case "verify-real-gguf-scale-derivative":
                result = scale_derivative.verify(args.package, args.manifest_sha256, args.derivative, args.derivative_sha256)
            case "verify-scale-recovery-fixture":
                result = scale_derivative.verify_exchange_fixture(args.parent_manifest_sha256, args.retuned,
                                                                 args.reloaded, args.output)
            case "inspect":
                result = inspect(args.source, args.config)
            case "plan":
                result = plan(read_object(args.inventory)[0], args.policy)
            case "fixture":
                args.run.mkdir()
                rotations = reference.rotation_checks()
                fixture.make_state(args.run / "state", args.policy)
                fixture.export(args.run / "state", args.run / "bundle", args.policy)
                result = infer(args.run / "bundle", args.candle_exe, args.candle_sha256, args.run / "result")
                result["rotation_max_abs"] = rotations
                write_json(args.run / "summary.json", result)
            case "export":
                fixture.export(args.state, args.bundle, args.policy)
                result = {"bundle": str(args.bundle.resolve())}
            case "verify":
                policy = read_object(args.bundle / "manifest.json")[0]["policy"]
                require_stage(args.bundle, "fixture-export", fixture.BUNDLE_FILES, policy=policy)
                result = {"verified_tensors": len(fixture.load_bundle(args.bundle, policy=policy))}
            case "infer":
                result = infer(args.bundle, args.candle_exe, args.candle_sha256, args.result)
            case "regrade":
                cases, case_digest = read_object(args.cases)
                outputs, output_digest = read_object(args.outputs)
                result = regrade(cases, outputs)
                result.update(cases_sha256=case_digest, outputs_sha256=output_digest)
        sys.stdout.buffer.write(canonical(result))
    except (OSError, TypeError, ValueError, KeyError, struct.error) as exc:
        print(f"lfm3 ternary: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
