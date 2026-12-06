"""Synthetic Qwen4 CPU checkpoint and logits from the pinned decoder blocks."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from safetensors.torch import save_file

from attention_oracle import ATTENTION, attention_scope, new_attention_cache, samples, seeded
from gdn_oracle import CACHE_BLOB, CACHE_SHA, pinned_scope as gdn_scope
from intake import publish_bytes
from moe_oracle import SOURCE_BLOB, SOURCE_REVISION, SOURCE_SHA, flat, reference_block
from ngram_oracle import hash_windows, read_pinned, windows_by_segments
from ple_oracle import TinyCache, pinned_objects
from qsa_oracle import CACHED, RESET

TOKENS = [3, 9, 15, 22, 29, 1, 41, 51, 19, 43, 11, 27, 33, 4, 62]
EOS = 1
PLE_PREFIX = "layers.1.ple.ple_embedding.ngram_embedding."
HASH = {"ngram_size": 2, "heads_per_ngram": 2, "layer_multipliers": [3, 5],
        "head_vocab_sizes": [7, 11], "head_offsets": [0, 7]}
TABLE = seeded((20, 2), 601, 4).to(torch.bfloat16)
CONFIG = {key: ATTENTION[key] for key in (
    "num_attention_heads", "num_key_value_heads", "head_dim", "indexer_n_heads",
    "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
    "attention_bias", "rms_norm_eps",
)}
CONFIG.update(
    layer_types=["linear_attention"] * 3 + ["full_attention"], hidden_size=16,
    vocab_size=64, eos_token_id=EOS, max_position_embeddings=24, hc_count=4,
    hc_lowrank=8, hidden_act="silu", output_gate_type="sigmoid", num_experts=5,
    num_experts_per_tok=3, moe_intermediate_size=16, shared_expert_intermediate_size=16,
    norm_topk_prob=True, linear_num_key_heads=2, linear_num_value_heads=4,
    linear_key_head_dim=4, linear_value_head_dim=4, linear_conv_kernel_dim=4,
    rotary_width=64, rope_theta=1e7, ple_layer_ids=[2], ple_conv_kernel_size=3,
    ple={"ngram_size": 2, "heads_per_ngram": 2, "row_width": 2, "padded_rows": 20,
         "multipliers": [3, 5], "head_vocab_sizes": [7, 11], "head_offsets": [0, 7]},
)


def weight(name, shape):
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")
    scale = 4 if name == "embed_tokens.weight" else 1
    return seeded(shape, seed, scale)


class LexicalTable(nn.Module):
    def __init__(self, config, width, layer, ordinal):
        super().__init__()
        assert (layer, ordinal, width) == (1, 0, 4)
        self.register_buffer("table", TABLE.clone(), persistent=False)

    def forward(self, ids, cache, **kwargs):
        tokens = ids[0].tolist()
        windows = windows_by_segments(cache.lexical.tokens + tokens, HASH["ngram_size"], EOS)
        indices = hash_windows(windows[-len(tokens):], HASH)
        cache.lexical.tokens.extend(tokens)
        return self.table[torch.tensor([indices])].flatten(-2)


class GraphCache:
    def __init__(self, indexed_scope, linear_scope):
        self.linear = linear_scope["FixtureCache"]()
        self.linear.layers = [linear_scope["LinearAttentionLayer"]() for _ in range(3)]
        self.lexical = TinyCache()
        self.indexed = new_attention_cache(indexed_scope)

    def __getattr__(self, name):
        return getattr(self.linear, name)

    def update_conv_state(self, states, layer_idx, state_idx=0, **kwargs):
        if state_idx == 1:
            return self.lexical.update_conv_state(states, layer_idx, state_idx=state_idx, **kwargs)
        return self.linear.update_conv_state(states, layer_idx, state_idx=state_idx, **kwargs)

    def update(self, key, value, layer_idx, **kwargs):
        assert layer_idx == 3
        return self.indexed.update(key, value, 0, **kwargs)

    def get_compression_tail(self, layer_idx):
        assert layer_idx == 3
        return self.indexed.get_compression_tail(0)

    def update_compressed_states(self, states, layer_idx, *args, **kwargs):
        assert layer_idx == 3
        return self.indexed.update_compressed_states(states, 0, *args, **kwargs)


class TinyDecoder(nn.Module):
    def __init__(self, scope, config):
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(scope["Qwen4MoeTextDecoderLayer"](config, i) for i in range(4))
        self.hyper_connection_mixer = scope["Qwen4MoeTextGatedResidual"](config, use_combine=False)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)


def reference_model(source, cache_source, dtype):
    indexed = attention_scope(source, cache_source)
    linear = gdn_scope(source, cache_source)
    indexed.update(Qwen4MoeTextGatedDeltaNet=linear["Qwen4MoeTextGatedDeltaNet"],
                   Qwen4MoeTextSparseMoeBlock=reference_block(source),
                   Qwen4MoeTextNGramEmbedding=LexicalTable,
                   causal_conv1d_fn=linear["causal_conv1d_fn"],
                   GradientCheckpointingLayer=nn.Module)
    pinned_objects(read_pinned(source, SOURCE_SHA, SOURCE_BLOB),
                   {"Qwen4MoeTextPLELayer", "Qwen4MoeTextGatedResidual", "Qwen4MoeTextDecoderLayer"}, indexed)
    config = SimpleNamespace(**{**ATTENTION, **CONFIG, "ple_embed_dim": 4, "ngram_size": 2,
                                "layer_types": CONFIG["layer_types"][:3] + ["indexed_attention"]})
    model = TinyDecoder(indexed, config).to(dtype).eval()
    # The publisher computes nonpersistent inverse frequencies in FP32.
    # Cast checkpoint weights without rounding the freshly initialized buffer.
    model.rope = indexed["Qwen4MoeTextRotaryEmbedding"](config)
    for name, parameter in model.named_parameters():
        parameter.copy_(weight(name, parameter.shape))
    return model, indexed, linear


def evaluate(model, indexed, linear):
    handles = []
    observed = {}
    original_mask = indexed["build_attention_mask_from_topk"]

    def mask(config, topk_indices, query_states, kv_length):
        observed["selected_ids"] = topk_indices[0].tolist()
        return original_mask(config, topk_indices, query_states, kv_length)

    def capture(name, tensor):
        observed[name] = samples(tensor)

    def record(name):
        def hook(module, args, output):
            capture(name, output)
        return hook

    def mix_record(index):
        def hook(module, args, output):
            capture(f"{index}.attention_input", output[0])
            if index == 1:
                capture("1.after_ple", args[0])
        return hook

    def expert_input(index):
        def hook(module, args):
            capture(f"{index}.after_attention", args[0])
        return hook

    def expert_ids(index):
        def hook(module, args, output):
            observed[f"{index}.expert_ids"] = output[2].tolist()
        return hook

    indexed["build_attention_mask_from_topk"] = mask
    for i, layer in enumerate(model.layers):
        handles.append(layer.attn_hyper_connection.register_forward_hook(mix_record(i)))
        handles.append(layer.mlp_hyper_connection.register_forward_pre_hook(expert_input(i)))
        handles.append(layer.mlp.gate.register_forward_hook(expert_ids(i)))
        handles.append(layer.register_forward_hook(record(f"{i}.after_experts")))
    handles.append(model.hyper_connection_mixer.register_forward_hook(record("final_mix")))

    def sequence(splits):
        cache = GraphCache(indexed, linear)
        start = 0
        for count in splits:
            observed.clear()
            end = start + count
            ids = torch.tensor([TOKENS[start:end]])
            hidden = model.embed_tokens(ids)
            rope = model.rope(hidden, torch.arange(start, end)[None, None, :])
            residual = hidden.repeat(1, 1, CONFIG["hc_count"])
            for layer in model.layers:
                residual = layer(residual, position_embeddings=rope,
                                 attention_mask=torch.arange(end + 1)[None, :],
                                 cache=cache, ple_input_ids=ids)
            logits = model.lm_head(model.hyper_connection_mixer(residual))
            cache_rows = {}
            for i in range(3):
                cache_rows[f"gdn_conv_{i}"] = samples(cache.get_conv_state(i).transpose(1, 2))
                cache_rows[f"gdn_recurrent_{i}"] = samples(cache.get_recurrent_state(i))
            cache_rows["ple_conv"] = samples(cache.lexical.history.transpose(1, 2))
            cache_rows["ple_history"] = cache.lexical.tokens[-1:]
            indexed_layer = CONFIG["layer_types"].index("full_attention")
            cache_rows[f"main_key_{indexed_layer}"] = samples(cache.indexed.key.transpose(1, 2))
            cache_rows[f"main_value_{indexed_layer}"] = samples(cache.indexed.value.transpose(1, 2))
            group = CONFIG["indexer_compress_ratio"]
            pooled = cache.indexed.compressed_states["indexer"][:, :end // group]
            tail = cache.indexed.get_compression_tail(0)[:, :end % group]
            cache_rows[f"index_pool_{indexed_layer}"] = samples(pooled) if pooled.numel() else []
            cache_rows[f"index_tail_{indexed_layer}"] = samples(tail) if tail.numel() else []
            yield {"logits": flat(logits), "top_ids": logits.argmax(dim=-1)[0].tolist(),
                   "stages": dict(observed), "caches": cache_rows}
            start = end
    try:
        return {"full": list(sequence([len(TOKENS)])), "cached": list(sequence(CACHED)),
                "decode": list(sequence([1] * len(TOKENS))), "reset": list(sequence(RESET))}
    finally:
        indexed["build_attention_mask_from_topk"] = original_mask
        for handle in handles:
            handle.remove()


@torch.no_grad()
def generate(source, cache_source, checkpoint_dir=None):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    result = {"reference": {"revision": SOURCE_REVISION, "model_sha256": SOURCE_SHA,
                            "cache_sha256": CACHE_SHA, "cache_blob": CACHE_BLOB,
                            "torch": str(torch.__version__)},
              "config": CONFIG, "tokens": TOKENS, "cached_splits": CACHED, "reset_splits": RESET}
    for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
        model, indexed, linear = reference_model(source, cache_source, dtype)
        result["shapes"] = {name: list(param.shape) for name, param in model.named_parameters()}
        result[name] = evaluate(model, indexed, linear)
        if checkpoint_dir is not None:
            save_file({name: param.detach().contiguous() for name, param in model.named_parameters()},
                      checkpoint_dir / f"weights-{name}.safetensors")
    if checkpoint_dir is not None:
        save_file({PLE_PREFIX + "shard_0.weight": TABLE}, checkpoint_dir / "ple.safetensors")
        publish_bytes(checkpoint_dir / "config.json", (json.dumps(CONFIG, indent=2) + "\n").encode())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cache-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path)
    args = parser.parse_args()
    if args.checkpoint_dir:
        args.checkpoint_dir.mkdir()
    fixture = generate(args.source, args.cache_source, args.checkpoint_dir)
    publish_bytes(args.output, (json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n").encode())
