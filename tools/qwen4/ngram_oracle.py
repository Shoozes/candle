#!/usr/bin/env python3
"""Generate model-free Qwen4 PLE hash fixtures from pinned official helpers.

The integer helpers are extracted unchanged with AST from the pinned Transformers
source. A tiny torch.tensor adapter returns lists; no torch package or weights are
loaded. Window semantics are checked two ways: a scalar translation of upstream
EOS-aware shifting, and an independently expressed segmented-history algorithm.
These fixtures prove integer layout/history expectations, not model inference.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace


TRANSFORMERS_COMMIT = "c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c"
MODEL_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
MODEL_REPO = "Qwen/Qwen4-35B-A3B"
MODEL_SOURCE_SHA256 = "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164"
MODEL_SOURCE_GIT_BLOB = "15117850bbdff07b53065fee0ed2faba5d887679"
CONFIG_SOURCE_SHA256 = "5d714f2a1eed524da9b0d74daf425641733fb5028efb2868760b60660fd7334a"
CONFIG_SOURCE_GIT_BLOB = "6b251a72b9257a7e69fd58592b93f8fccd6116a3"
CHECKPOINT_CONFIG_SHA256 = "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
GENERATION_CONFIG_SHA256 = "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc"
CHECKPOINT_INDEX_SHA256 = "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
MAX_SOURCE_BYTES = 2 * 1024 * 1024


def read_pinned(path: Path, expected_sha256: str, git_blob: str | None = None) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(MAX_SOURCE_BYTES + 1)
    if len(raw) > MAX_SOURCE_BYTES:
        raise ValueError(f"Source exceeds byte limit: {path}")
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"Source digest mismatch for {path}: {actual}")
    if git_blob is not None:
        header = b"blob " + str(len(raw)).encode() + b"\0"
        actual_blob = hashlib.sha1(header + raw).hexdigest()
        if actual_blob != git_blob:
            raise ValueError(f"Git blob mismatch for {path}: {actual_blob}")
    return raw


def extract_helpers(source: bytes) -> dict:
    function_names = {
        "_splitmix64", "_build_layer_multipliers", "_is_prime", "_find_nth_prime_after"
    }
    constant_names = {"_MASK64", "_SPLITMIX_GAMMA", "_SPLITMIX_M1", "_SPLITMIX_M2", "_PRIME_1"}
    nodes = []
    found = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name in function_names:
            nodes.append(node)
            found.add(node.name)
        elif isinstance(node, ast.Assign):
            targets = {target.id for target in node.targets if isinstance(target, ast.Name)}
            if targets & constant_names:
                nodes.append(node)
                found.update(targets)
    if found != function_names | constant_names:
        raise ValueError(f"Unexpected helper selection: {sorted(found)}")
    environment = {
        "math": math,
        "torch": SimpleNamespace(tensor=lambda values, dtype=None: list(values), long="long", Tensor=list),
    }
    module = ast.Module(body=nodes, type_ignores=[])
    exec(compile(module, "pinned-modeling-qwen4-moe-helpers", "exec"), environment)
    return environment


def official_seed_default(configuration_source: bytes) -> int:
    for node in ast.parse(configuration_source).body:
        if isinstance(node, ast.ClassDef) and node.name == "Qwen4MoeTextConfig":
            for field in node.body:
                if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name) and field.target.id == "seed":
                    return ast.literal_eval(field.value)
    raise ValueError("Pinned official config does not declare the expected seed default")


def make_layout(config: dict, helpers: dict, seed: int, ple_ordinal: int) -> dict:
    ngram_size = config["ngram_size"]
    head_count = (ngram_size - 1) * config["heads_per_ngram"]
    primes = [
        helpers["_find_nth_prime_after"](config["ngram_vocab_size_base"] - 1, ple_ordinal * head_count + head + 1)
        for head in range(head_count)
    ]
    offsets = []
    total = 0
    for prime in primes:
        offsets.append(total)
        total += prime
    divisor = config["make_ngram_vocab_size_divisible_by"]
    padded = ((total + divisor - 1) // divisor) * divisor
    if config["ple_embed_dim"] % head_count or padded % config["split_ngram_parts"]:
        raise ValueError("Reference configuration has incompatible row geometry")
    return {
        "ple_ordinal": ple_ordinal,
        "unigram_vocab_size": config["vocab_size"],
        "hash_eos_token_id": config["eos_token_id"],
        "ngram_size": ngram_size,
        "heads_per_ngram": config["heads_per_ngram"],
        "head_count": head_count,
        "embedding_dim": config["ple_embed_dim"],
        "row_width": config["ple_embed_dim"] // head_count,
        "seed": seed,
        "layer_multipliers": helpers["_build_layer_multipliers"](config["vocab_size"], ngram_size, ple_ordinal, seed),
        "head_vocab_sizes": primes,
        "head_offsets": offsets,
        "total_vocab_size": total,
        "vocab_divisor": divisor,
        "padded_vocab_size": padded,
        "split_parts": config["split_ngram_parts"],
        "rows_per_part": padded // config["split_ngram_parts"],
        "computed_bf16_table_bytes": padded * (config["ple_embed_dim"] // head_count) * 2,
    }


def windows_by_shift(token_history: list[int], ngram_size: int, eos: int) -> list[list[int]]:
    """Scalar form of upstream _shift_right_ignore_eos, without packed seq_idx."""
    rows = []
    for position in range(len(token_history)):
        previous_eos = max((i for i in range(position) if token_history[i] == eos), default=-1)
        segment_start = previous_eos + 1
        position_in_segment = position - segment_start
        row = []
        for shift in range(ngram_size):
            source_position = position - shift
            valid = position_in_segment >= shift and source_position >= 0
            row.append(token_history[source_position] if valid else eos)
        rows.append(row)
    return rows


def windows_by_segments(token_history: list[int], ngram_size: int, eos: int) -> list[list[int]]:
    """Independently enumerate EOS-delimited windows, including EOS in its old segment."""
    segment = []
    rows = []
    for token in token_history:
        previous = list(reversed(segment[-(ngram_size - 1):]))
        rows.append(([token] + previous + [eos] * (ngram_size - 1))[:ngram_size])
        if token == eos:
            segment = []
        else:
            segment.append(token)
    return rows


def hash_windows(windows: list[list[int]], layout: dict) -> list[list[int]]:
    rows = []
    for window in windows:
        by_order = []
        for order in range(2, layout["ngram_size"] + 1):
            mixed = 0
            for position, token in enumerate(window[:order]):
                product = token * layout["layer_multipliers"][position]
                if not 0 <= product < (1 << 63):
                    raise ValueError("Validated token multiplication must fit signed 64-bit")
                mixed ^= product
            by_order.append(mixed)
        rows.append([
            by_order[head // layout["heads_per_ngram"]] % prime + offset
            for head, (prime, offset) in enumerate(zip(layout["head_vocab_sizes"], layout["head_offsets"]))
        ])
    return rows


def chunk_result(tokens: list[int], history: list[int], layout: dict) -> dict:
    if not tokens:
        raise ValueError("Empty chunks are outside this fixture's supported contract")
    if any(type(token) is not int or not 0 <= token < layout["unigram_vocab_size"] for token in tokens):
        raise ValueError("Token ID outside unigram vocabulary")
    context_len = layout["ngram_size"] - 1
    if len(history) != context_len:
        raise ValueError("Unexpected history length")
    complete = history + tokens
    windows = windows_by_shift(complete, layout["ngram_size"], layout["hash_eos_token_id"])
    independent = windows_by_segments(complete, layout["ngram_size"], layout["hash_eos_token_id"])
    if windows != independent:
        raise AssertionError("Independent window calculations disagree")
    current_windows = windows[-len(tokens):]
    return {
        "input_ids": tokens,
        "history_before": history,
        "windows_current_to_oldest": current_windows,
        "expected_ids": hash_windows(current_windows, layout),
        "history_after": complete[-context_len:],
    }


def make_case(name: str, tokens: list[int], layout: dict, chunk_lengths: list[list[int]]) -> dict:
    initial = [layout["hash_eos_token_id"]] * (layout["ngram_size"] - 1)
    whole = chunk_result(tokens, initial, layout)
    plans = []
    for lengths in chunk_lengths:
        if sum(lengths) != len(tokens) or any(length <= 0 for length in lengths):
            raise ValueError("Chunk plan does not cover the input")
        history = initial
        offset = 0
        chunks = []
        for length in lengths:
            chunk = chunk_result(tokens[offset:offset + length], history, layout)
            chunks.append(chunk)
            history = chunk["history_after"]
            offset += length
        combined = [row for chunk in chunks for row in chunk["expected_ids"]]
        if combined != whole["expected_ids"] or history != whole["history_after"]:
            raise AssertionError("Chunk/decode equivalence failed")
        plans.append({"chunk_lengths": lengths, "chunks": chunks})
    return {"name": name, **whole, "chunk_plans": plans}


def generate(source_dir: Path, checkpoint_dir: Path) -> dict:
    modeling = read_pinned(source_dir / "modeling_qwen4_moe.py", MODEL_SOURCE_SHA256, MODEL_SOURCE_GIT_BLOB)
    configuration = read_pinned(source_dir / "configuration_qwen4_moe.py", CONFIG_SOURCE_SHA256, CONFIG_SOURCE_GIT_BLOB)
    checkpoint = json.loads(read_pinned(checkpoint_dir / "config.json", CHECKPOINT_CONFIG_SHA256))
    generation = json.loads(read_pinned(checkpoint_dir / "generation_config.json", GENERATION_CONFIG_SHA256))
    index = json.loads(read_pinned(checkpoint_dir / "model.safetensors.index.json", CHECKPOINT_INDEX_SHA256))
    if checkpoint["model_type"] != "qwen4_moe":
        raise ValueError("Fixture is specific to the pinned Qwen4 MoE checkpoint")
    config = checkpoint["text_config"]
    seed_default = official_seed_default(configuration)
    seed = config.get("seed", seed_default)
    helpers = extract_helpers(modeling)
    layout = make_layout(config, helpers, seed, 0)
    eos = layout["hash_eos_token_id"]
    eos_candidates = generation["eos_token_id"]
    non_hash_stop = next(token for token in eos_candidates if token != eos)
    tokens = [17, 289, eos, 23, 42, config["vocab_size"] - 1]
    cases = [
        make_case("fresh_single_token", [17], layout, [[1]]),
        make_case("eos_boundary_and_max_valid_token", tokens, layout, [[6], [1, 1, 1, 1, 1, 1], [2, 1, 1, 2]]),
        make_case("generation_stop_is_not_hash_eos", [17, non_hash_stop, 23], layout, [[1, 1, 1]]),
        make_case("consecutive_eos", [17, eos, eos, 23], layout, [[2, 2]]),
        make_case("zero_and_max_valid_ids", [0, config["vocab_size"] - 1, 0], layout, [[2, 1]]),
    ]
    boundary_case = cases[1]
    if boundary_case["windows_current_to_oldest"][2:4] != [[eos, 289, 17], [23, eos, eos]]:
        raise AssertionError("EOS must reset history after, not before, its own row")
    if cases[2]["windows_current_to_oldest"][2] != [23, non_hash_stop, 17]:
        raise AssertionError("Generation stop token incorrectly reset hash history")
    initial = [eos] * (layout["ngram_size"] - 1)
    before_reset = chunk_result([17, 289], initial, layout)
    after_reset = chunk_result([23, 42], initial, layout)
    without_reset = chunk_result([23, 42], before_reset["history_after"], layout)
    if after_reset["expected_ids"] == without_reset["expected_ids"]:
        raise AssertionError("Reset negative control was not discriminating")
    second_layout = make_layout(config, helpers, seed, 1)
    second_case = make_case("hypothetical_second_ple_ordinal", tokens, second_layout, [[2, 4]])
    if second_layout["layer_multipliers"] == layout["layer_multipliers"] or second_case["expected_ids"] == boundary_case["expected_ids"]:
        raise AssertionError("PLE ordinal negative control was not discriminating")
    zero_padding_ids = hash_windows([[17, 0, 0]], layout)[0]
    if zero_padding_ids == cases[0]["expected_ids"][0]:
        raise AssertionError("Zero-history negative control was not discriminating")
    rows_per_part = layout["rows_per_part"]
    address_ids = sorted(set([0, rows_per_part - 1, rows_per_part, layout["total_vocab_size"] - 1,
                             layout["total_vocab_size"], layout["padded_vocab_size"] - 1]))
    address_cases = [
        {"global_row": row, "part": row // rows_per_part, "row_in_part": row % rows_per_part,
         "hash_reachable": row < layout["total_vocab_size"]}
        for row in address_ids
    ]
    prefix = "model.language_model.layers.1.ple.ple_embedding."
    shard_keys = [f"{prefix}ngram_embedding.shard_{part}.weight" for part in range(layout["split_parts"])]
    buffer_keys = [prefix + suffix for suffix in ["layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"]]
    if any(key not in index["weight_map"] for key in shard_keys + buffer_keys):
        raise AssertionError("Pinned checkpoint index does not contain the expected PLE tensors")
    return {
        "schema_version": 1,
        "purpose": "Independent model-free integer PLE layout, hash, history, reset and split-row-address reference",
        "proof_boundary": {
            "exact_official_helpers_executed": ["_splitmix64", "_build_layer_multipliers", "_is_prime", "_find_nth_prime_after"],
            "history_oracles": ["scalar translation of upstream EOS-aware shifting", "independent EOS-segmented windows"],
            "torch_installed_or_executed": False,
            "weights_loaded": False,
            "checkpoint_buffer_payloads_compared": False,
            "model_or_backend_inference_proven": False,
            "unsupported": ["packed seq_idx", "padded batches without upstream mask-to-EOS normalization", "empty input chunks"],
        },
        "provenance": {
            "transformers_repository": "huggingface/transformers",
            "transformers_commit": TRANSFORMERS_COMMIT,
            "modeling_source_git_blob": MODEL_SOURCE_GIT_BLOB,
            "modeling_source_sha256": MODEL_SOURCE_SHA256,
            "modeling_url": f"https://github.com/huggingface/transformers/blob/{TRANSFORMERS_COMMIT}/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py",
            "configuration_source_git_blob": CONFIG_SOURCE_GIT_BLOB,
            "configuration_source_sha256": CONFIG_SOURCE_SHA256,
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REVISION,
            "checkpoint_config_sha256": CHECKPOINT_CONFIG_SHA256,
            "checkpoint_config_url": f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/config.json",
            "generation_config_sha256": GENERATION_CONFIG_SHA256,
            "checkpoint_index_sha256": CHECKPOINT_INDEX_SHA256,
            "oracle_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "checkpoint_contract": {
            "ple_layer_ids_one_indexed": config["ple_layer_ids"],
            "decoder_layer_index": 1,
            "ple_ordinal": 0,
            "seed_present_in_checkpoint_config": "seed" in config,
            "seed_default_from_pinned_official_configuration": seed_default,
            "hash_eos_token_id": eos,
            "generation_eos_token_ids": eos_candidates,
            "generation_stop_that_does_not_reset_hash_history": non_hash_stop,
            "persistent_buffer_files": {key: index["weight_map"][key] for key in buffer_keys},
            "expected_ngram_weight_shards": len(shard_keys),
            "first_shard_tensor": shard_keys[0],
            "last_shard_tensor": shard_keys[-1],
        },
        "layout": layout,
        "cases": cases,
        "explicit_reset_case": {"before_reset": before_reset, "after_reset": after_reset, "without_reset_control": without_reset},
        "second_ple_ordinal_control": {
            "note": "Hypothetical ordinal1 is a negative control; the actual checkpoint has one PLE at ordinal0.",
            "layout": second_layout,
            "case": second_case,
        },
        "zero_padding_negative_control": {"wrong_window": [17, 0, 0], "wrong_ids": zero_padding_ids},
        "split_row_address_cases": address_cases,
        "rejected_input_controls": [{"input_ids": [-1]}, {"input_ids": [config["vocab_size"]]}, {"input_ids": []}],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = generate(args.source_dir, args.checkpoint_dir)
    output = json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"
    raw_output = output.encode("utf-8")
    if args.output.exists():
        with args.output.open("rb") as stream:
            previous = stream.read(len(raw_output) + 1)
        if previous != raw_output:
            raise ValueError(f"Existing output differs; select a fresh output path: {args.output}")
    else:
        with args.output.open("xb") as stream:
            stream.write(raw_output)
    print(json.dumps({
        "output": str(args.output),
        "bytes": len(output.encode()),
        "sha256": hashlib.sha256(output.encode()).hexdigest(),
        "cases": len(fixture["cases"]),
        "ngram_heads": fixture["layout"]["head_count"],
        "model_inference_proven": False,
    }))


if __name__ == "__main__":
    main()
