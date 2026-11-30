"""Model-free admission for the one pinned real-checkpoint mixed LFM3 candidate."""

from hashlib import sha256
import math
import shutil

from tools.lfm3.compare_probes import read_object
from tools.lfm3.ffn_chat_quality import EOS, LAYER, PACKED, TEMPLATE_SHA, TOKENIZER_CONFIG_SHA
from tools.lfm3.ffn_sensitivity import BLOCK, CONFIG_SHA, GROUP, TOKENIZER_SHA, WEIGHTS

from .contract import canonical, identity, output_run, write_json
from .source import scan_shard

SCHEMA = "candle.lfm3.real-checkpoint-admission.v1"
REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
SOURCE_ROLE = f"{LAYER}.weight"
TIED_ROLE = "model.embed_tokens.weight"
HEADER = {"bytes": 32376, "sha256": "86f0afa37892f680e67e3d0b8f6959f02325666d5bcd7c013bb45d21798c308a"}
PACKED_MANIFEST_SHA = "6cb3e89dcfa0ef5ef188f1422a4cb7cf6e8341e37825af6beaaba2baed71f5ee"
GENERATION_SHA = "0095ba7158e938b1e2d3082d412f00d8be85e42cbbd7608b63866f7a081cf270"
LAYOUT = "row-major/224-bit-per-128/PTQ1_0/512-signed-hadamard"


def bind_asset(path, digest=None):
    binding = identity(path)
    if digest is not None and binding["sha256"] != digest:
        raise ValueError(f"pinned input SHA-256 mismatch: {path}")
    return binding


def bound_object(path, binding):
    value, digest = read_object(path)
    if digest != binding["sha256"]:
        raise ValueError(f"input changed while reading: {path}")
    return value


def validate_checkpoint(config, scan):
    tensors = scan["tensors"]
    if (
        config["tie_word_embeddings"] is not True or "lm_head.weight" in tensors
        or tensors.get(TIED_ROLE, {}).get("shape") != [config["vocab_size"], config["hidden_size"]]
    ):
        raise ValueError("expected one correctly shaped tied embedding/output table")
    shape = [config["intermediate_size"], config["hidden_size"]]
    if tensors.get(SOURCE_ROLE, {}).get("shape") != shape or shape[1] % BLOCK:
        raise ValueError(f"wrong shape or rotation width for {SOURCE_ROLE}")
    if any(tensor["dtype"] != "BF16" for tensor in tensors.values()):
        raise ValueError("the admitted source stores all tensors in BF16")
    # The independently audited header pins every role, shape and byte extent, including dense roles.
    if scan["header"] != HEADER:
        raise ValueError("source tensor role, shape or extent differs from the pinned header")


def storage_projection(scan, packed):
    tensors = scan["tensors"]
    dense_bf16 = sum(tensor["bytes"] for tensor in tensors.values())
    mixed_bf16 = dense_bf16 - tensors[SOURCE_ROLE]["bytes"]
    return {
        "source_shard_bytes": scan["file"]["bytes"],
        "source_payload_bytes": dense_bf16,
        "source_plus_packed_sidecar_bytes": scan["file"]["bytes"] + packed["bytes"],
        "projected_export_payload_bytes_before_headers_and_alignment": mixed_bf16 + packed["bytes"],
        "dense_f32_weight_bytes": dense_bf16 * 2,
        "mixed_f32_dense_weight_bytes": mixed_bf16 * 2,
        "mixed_ptq1_weight_bytes": packed["bytes"],
        "mixed_resident_weight_bytes_lower_bound": mixed_bf16 * 2 + packed["bytes"],
        "tied_f32_table_bytes_included_once": tensors[TIED_ROLE]["bytes"] * 2,
    }


def host_headroom(path, output, storage):
    binding = bind_asset(path)
    host = bound_object(path, binding)
    if host["schema"] != "candle-lfm2-vl-resource-preflight-v1":
        raise ValueError("expected a Candle Windows resource preflight receipt")
    physical = host["physical_memory"]["available_physical_bytes"]
    commit = host["committed_memory"]["headroom_bytes"]
    if any(type(value) is not int or value <= 0 for value in (physical, commit)):
        raise ValueError("Windows physical-memory or commit headroom is unavailable")
    resident = storage["mixed_resident_weight_bytes_lower_bound"]
    free_disk = shutil.disk_usage(output.parent).free
    return {
        "receipt": {"path": str(path.resolve()), **binding}, "sample_time_utc": host["generated_at_utc"],
        "native_preflight_status": host["admission"]["status"],
        "available_physical_bytes": physical, "available_commit_bytes": commit,
        "physical_bytes_after_weights_only": physical - resident,
        "commit_bytes_after_weights_only": commit - resident,
        "output_volume": output.resolve().anchor, "output_free_bytes": free_disk,
        "fits_weight_payload_only": min(physical, commit) >= resident,
        "fits_raw_export_payload_only": free_disk >= storage["projected_export_payload_bytes_before_headers_and_alignment"],
        "limits": "Projections exclude cache, scratch and staging or loading transients. Measure them before execution.",
    }


def admission(args):
    with output_run(args.output) as temporary:
        paths = {
            "config": (args.config, CONFIG_SHA), "tokenizer": (args.tokenizer, TOKENIZER_SHA),
            "tokenizer_config": (args.tokenizer_config, TOKENIZER_CONFIG_SHA),
            "chat_template": (args.chat_template, TEMPLATE_SHA),
            "generation_config": (args.generation_config, GENERATION_SHA),
            "packed_manifest": (args.packed_manifest, PACKED_MANIFEST_SHA),
            "packed": (args.packed, PACKED["sha256"]),
        }
        assets = {name: bind_asset(path, digest) for name, (path, digest) in paths.items()}
        config = bound_object(args.config, assets["config"])
        manifest = bound_object(args.packed_manifest, assets["packed_manifest"])
        shape = manifest["projections"][LAYER]["shape"]
        if (
            manifest["layout"] != LAYOUT or manifest["weights"] != WEIGHTS
            or manifest["files"][f"{LAYER}.ptq1"] != assets["packed"] or assets["packed"] != PACKED
            or shape != [config["intermediate_size"], config["hidden_size"]]
            or math.prod(shape) // GROUP * 28 != PACKED["bytes"]
        ):
            raise ValueError("inconsistent retained layer-0 w3 payload or transform")
        scan = scan_shard(args.weights, expected=WEIGHTS, slice_tensor=SOURCE_ROLE)
        validate_checkpoint(config, scan)
        candidate = {
            "checkpoint": {"repo": "LiquidAI/LFM3-1.7B", "revision": REVISION},
            "source_shard": scan["file"], "source_header": scan["header"], "assets": assets,
            "tensors": scan["tensors"],
            "replaced_tensor": {"role": SOURCE_ROLE, "source": {**scan["tensors"][SOURCE_ROLE],
                                "sha256": scan["slice_sha256"]}, "packed": PACKED},
            "rotation": {"layout": LAYOUT, "block": BLOCK, "normalization": "1/sqrt(512)",
                         "forward": "sign then Hadamard", "sign_positive_if": "(i * 19 + i // 7) % 11 < 5",
                         "sign_index": "full row, starting at zero", "values_per_ptq1_block": GROUP,
                         "bytes_per_ptq1_block": 28},
            "tied_embedding_output_role": TIED_ROLE,
            "tokens": {"bos": config["bos_token_id"], "eos": EOS, "pad": config["pad_token_id"]},
            "target": {"device": "Windows CPU", "dense_dtype": "F32", "packed_dtype": "PTQ1_0"},
        }
        storage = storage_projection(scan, assets["packed"])
        report = {
            "schema": SCHEMA, "candidate_sha256": sha256(canonical(candidate)).hexdigest(),
            "candidate": candidate, "inputs_verified": True, "parity_runnable": False,
            "input_paths": {"weights": str(args.weights.resolve()),
                            **{name: str(path.resolve()) for name, (path, _) in paths.items()}},
            "storage_bytes": storage, "host": host_headroom(args.host_report, args.output, storage),
            "model_runs": 0,
            "missing_prerequisites": [
                "Windows CPU loader for just layer-0 w3 PTQ1_0 with the 512-wide transform, remaining F32 tensors and one shared table",
                "Independent real-checkpoint packed oracle for signed-Hadamard input rotation and PTQ1_0 x Q8_0 activation arithmetic across prefill, cached decode and reset",
            ],
        }
        write_json(temporary[args.output], report)
    return {field: report[field] for field in ("candidate_sha256", "inputs_verified", "parity_runnable", "model_runs")}
