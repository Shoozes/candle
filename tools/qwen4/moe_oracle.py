"""Generate tiny CPU MoE traces from the pinned Transformers definitions."""

import argparse
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from intake import publish_bytes
from ngram_oracle import read_pinned

SOURCE_SHA = "c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164"
SOURCE_BLOB = "15117850bbdff07b53065fee0ed2faba5d887679"
SOURCE_REVISION = "c7dbc44b01662fbf53f9e39bd0ab1902f3e4a20c"
HIDDEN, EXPERTS, INTERMEDIATE, SHARED, TOP_K = 3, 5, 2, 3, 3


def reference_block(source):
    names = {
        "Qwen4MoeTextMLP",
        "Qwen4MoeTextExperts",
        "Qwen4MoeTextTopKRouter",
        "Qwen4MoeTextSparseMoeBlock",
    }
    tree = ast.parse(read_pinned(source, SOURCE_SHA, SOURCE_BLOB))
    nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError("Missing pinned MoE definitions")
    for node in nodes:
        node.decorator_list = []
    scope = {"torch": torch, "nn": nn, "F": F, "ACT2FN": {"silu": F.silu}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<pinned MoE>", "exec"), scope)
    return scope["Qwen4MoeTextSparseMoeBlock"]


def values(shape, seed):
    count = math.prod(shape)
    return torch.tensor(
        [((i * 13 + seed * 11) % 41 - 20) / 16 for i in range(count)], dtype=torch.float32
    ).reshape(shape)


def flat(tensor):
    return tensor.detach().float().flatten().tolist()


def run_case(block_type, input_f32, weights, dtype, renormalize):
    config = SimpleNamespace(
        hidden_size=HIDDEN, num_experts=EXPERTS, moe_intermediate_size=INTERMEDIATE,
        shared_expert_intermediate_size=SHARED, hidden_act="silu",
        num_experts_per_tok=TOP_K, norm_topk_prob=renormalize,
    )
    block = block_type(config).to(dtype=dtype)
    for name, parameter in block.named_parameters():
        parameter.copy_(weights[name])
    x = input_f32.to(dtype)
    logits, routing_weights, ids = block.gate(x)
    probs = logits.softmax(dim=-1, dtype=torch.float32)
    stable = probs.argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]
    if not torch.equal(ids, stable):
        raise ValueError(f"Pinned raw top-k changed for {dtype}: {ids.tolist()}")
    assert set(ids.flatten().tolist()) == set(range(EXPERTS))
    leading = [2, 3, 0] if dtype == torch.bfloat16 else [2, 3, 1]
    assert ids[0].tolist() == leading
    score_tied = logits[0, 0].item() == logits[0, 1].item()
    assert score_tied == (dtype == torch.bfloat16)
    for row in probs[1:].sort(dim=-1, descending=True).values:
        assert row[TOP_K - 1] > row[TOP_K]

    routed = block.experts(x, ids, routing_weights)
    shared = block.shared_expert(x)
    shared_gate = torch.sigmoid(block.shared_expert_gate(x))
    combined = block(x.unsqueeze(0)).squeeze(0)
    assert torch.equal(combined, routed + shared * shared_gate)

    per_expert = []
    token_outputs = {}
    for expert in range(EXPERTS):
        tokens, slots = torch.where(ids == expert)
        fused = F.linear(x[tokens], block.experts.gate_up_proj[expert])
        gate, up = fused.chunk(2, dim=-1)
        down = F.linear(F.silu(gate) * up, block.experts.down_proj[expert])
        weighted = down * routing_weights[tokens, slots, None]
        for token, vec in zip(tokens.tolist(), weighted):
            token_outputs[token, expert] = vec
        per_expert.append({"tokens": tokens.tolist(), "fused": flat(fused), "down": flat(down)})
    by_score = torch.zeros_like(routed)
    for token, row in enumerate(ids.tolist()):
        for expert in row:
            by_score[token].add_(token_outputs[token, expert])

    return {
        "logits": flat(logits), "probabilities": flat(probs), "ids": ids.tolist(),
        "routing_weights": flat(routing_weights), "per_expert": per_expert,
        "routed": flat(routed), "shared": flat(shared), "shared_gate": flat(shared_gate),
        "gated_shared": flat(shared * shared_gate), "combined": flat(combined),
        "score_order_routed": flat(by_score), "cutoff_tied": score_tied,
    }


@torch.no_grad()
def generate(source):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    block_type = reference_block(source)
    shapes = {
        "experts.gate_up_proj": (EXPERTS, 2 * INTERMEDIATE, HIDDEN),
        "experts.down_proj": (EXPERTS, HIDDEN, INTERMEDIATE),
        "shared_expert.gate_proj.weight": (SHARED, HIDDEN),
        "shared_expert.up_proj.weight": (SHARED, HIDDEN),
        "shared_expert.down_proj.weight": (HIDDEN, SHARED),
        "shared_expert_gate.weight": (1, HIDDEN),
    }
    weights = {name: values(shape, i + 1) for i, (name, shape) in enumerate(shapes.items())}
    weights["gate.weight"] = torch.tensor([
        [1., .45, .1], [1.001, -.55, .31], [1.5, .6, -.42],
        [1.25, -.22, .42], [-.625, .7, -.7],
    ], dtype=torch.float32)
    inputs = torch.tensor([
        [1., 0., 0.], [-.5, 1., -.3], [.125, -.75, .8],
        [0., .5, -1.], [-.8, -.6, .65],
    ], dtype=torch.float32)
    cases = {
        name: {
            "plain": run_case(block_type, inputs, weights, dtype, False),
            "renormalized": run_case(block_type, inputs, weights, dtype, True),
        }
        for name, dtype in [("f32", torch.float32), ("bf16", torch.bfloat16)]
    }
    assert any(case["routed"] != case["score_order_routed"] for case in cases["bf16"].values())
    return {
        "reference": {
            "revision": SOURCE_REVISION, "blob": SOURCE_BLOB, "source_sha256": SOURCE_SHA,
            "pytorch": str(torch.__version__),
        },
        "config": {
            "tokens": len(inputs), "hidden": HIDDEN, "experts": EXPERTS,
            "top_k": TOP_K, "intermediate": INTERMEDIATE, "shared": SHARED,
        },
        "input": flat(inputs), "weights": {name: flat(weight) for name, weight in weights.items()},
        **cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fixture = generate(args.source)
    publish_bytes(args.output, (json.dumps(fixture, indent=2) + "\n").encode())
