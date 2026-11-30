"""Independent scalar oracle for the small exported LFM3 fixture."""

import math
import struct

from .contract import MIXED_POLICY, POLICY
from .fixture import CASE, CONFIG, HIDDEN, VOCAB, pack_block, rotation, unpack_block


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def hadamard(values, block):
    out = list(values)
    scale = f32(1 / math.sqrt(block))
    for base in range(0, len(out), block):
        stride = 1
        while stride < block:
            for start in range(base, base + block, 2 * stride):
                for i in range(start, start + stride):
                    a, b = out[i], out[i + stride]
                    out[i], out[i + stride] = f32(a + b), f32(a - b)
            stride *= 2
        out[base:base + block] = [f32(x * scale) for x in out[base:base + block]]
    return out


def rotate(values, signs, block):
    return hadamard([v * sign for v, sign in zip(values, signs, strict=True)], block)


def q8_blocks(values):
    for start in range(0, len(values), 32):
        group = values[start:start + 32]
        scale = f32(max(map(abs, group)) / 127)
        inverse = f32(1 / scale) if scale else 0.0
        rounded = [f32(x * inverse) for x in group]
        yield [int(math.copysign(math.floor(abs(n) + 0.5), n)) for n in rounded], (
            struct.unpack("<e", struct.pack("<e", scale))[0]
        )


def packed_projection(weights, values, signs, block):
    inputs = list(q8_blocks(rotate(values, signs, block)))
    groups = len(values) // 128
    output = []
    for row in range(0, len(weights), groups):
        total = 0.0
        for group, (codes, scale) in enumerate(weights[row:row + groups]):
            subtotal = 0.0
            for i, (activation, step) in enumerate(inputs[group * 4:group * 4 + 4]):
                integer = sum(a * b for a, b in zip(codes[i * 32:i * 32 + 32], activation))
                subtotal = f32(subtotal + f32(integer * step))
            total = f32(total + f32(subtotal * scale))
        output.append(total)
    return output


def dot(values, weights):
    return math.fsum(a * b for a, b in zip(values, weights, strict=True))


def project(weights, values):
    width = len(values)
    return [dot(values, weights[i:i + width]) for i in range(0, len(weights), width)]


def norm(values, scales):
    root = math.sqrt(dot(values, values) / len(values) + CONFIG["norm_eps"])
    return [x * w / root for x, w in zip(values, scales, strict=True)]


def softmax(values):
    peak = max(values)
    weights = [math.exp(x - peak) for x in values]
    total = math.fsum(weights)
    return [w / total for w in weights]


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def rotary_heads(values, scales, position, kind):
    p = CONFIG["rope_parameters"][kind]
    head = CONFIG["head_dim"]
    rotated = int(head * p["partial_rotary_factor"]) // 2
    result = []
    for start in range(0, len(values), head):
        v = norm(values[start:start + head], scales)
        for i in range(rotated):
            angle = position / p["rope_theta"] ** (2 * i / head)
            j = i + head // 2
            a, b = v[i], v[j]
            v[i] = a * math.cos(angle) - b * math.sin(angle)
            v[j] = b * math.cos(angle) + a * math.sin(angle)
        result.append(v)
    return result


def convolution(weights, prefix, values, history):
    bank = prefix + "conv."
    kernel = CONFIG["conv_L_cache"]
    row = project(weights[bank + "in_proj.weight"], values)
    row = [a + b for a, b in zip(row, weights[bank + "in_proj.bias"], strict=True)]
    history.append([row[i] * row[2 * HIDDEN + i] for i in range(HIDDEN)])
    filters = weights[bank + "conv.weight"]
    bias = weights[bank + "conv.bias"]
    mixed = []
    for i in range(HIDDEN):
        padding = kernel - len(history)
        samples = [0.0] * padding + [old[i] for old in history]
        mixed.append(row[HIDDEN + i] * (dot(samples, filters[i * kernel:(i + 1) * kernel]) + bias[i]))
    if len(history) == kernel:
        history.pop(0)
    out = project(weights[bank + "out_proj.weight"], mixed)
    return [a + b for a, b in zip(out, weights[bank + "out_proj.bias"], strict=True)]


def attention(weights, prefix, values, history, position, kind):
    bank = prefix + "self_attn."
    head = CONFIG["head_dim"]
    q = rotary_heads(project(weights[bank + "q_proj.weight"], values),
                     weights[bank + "q_norm.weight"], position, kind)
    k = rotary_heads(project(weights[bank + "k_proj.weight"], values),
                     weights[bank + "k_norm.weight"], position, kind)
    v = project(weights[bank + "v_proj.weight"], values)
    history.append((k, v))
    if kind == "sliding_attention" and len(history) > CONFIG["sliding_window"]:
        history.pop(0)
    gates = project(weights[bank + "gate_proj.weight"], values)
    mixed = []
    for i, query in enumerate(q):
        kv_head = i // (CONFIG["num_attention_heads"] // CONFIG["num_key_value_heads"])
        probs = softmax([dot(query, keys[kv_head]) / math.sqrt(head) for keys, _ in history])
        for j in range(head):
            mixed.append(sigmoid(gates[i]) * math.fsum(
                prob * old[kv_head * head + j] for prob, (_, old) in zip(probs, history, strict=True)
            ))
    return project(weights[bank + "o_proj.weight"], mixed)


def report(weights, case=CASE, policy=POLICY):
    transform = rotation(policy)
    rows = []
    history = [[] for _ in CONFIG["layer_types"]]
    table = weights["model.embed_tokens.weight"]
    for position, token in enumerate(case["tokens"]):
        hidden = table[token * HIDDEN:(token + 1) * HIDDEN]
        for layer, kind in enumerate(CONFIG["layer_types"]):
            prefix = f"model.layers.{layer}."
            x = norm(hidden, weights[prefix + "operator_norm.weight"])
            if kind == "conv":
                mixed = convolution(weights, prefix, x, history[layer])
            else:
                mixed = attention(weights, prefix, x, history[layer], position, kind)
            hidden = [a + b for a, b in zip(hidden, norm(mixed, weights[prefix + "post_operator_norm.weight"]))]
            x = norm(hidden, weights[prefix + "ffn_norm.weight"])
            signs = transform["signs_by_width"]
            if policy == MIXED_POLICY:
                gate = project(weights[prefix + "feed_forward.w1.weight"], x)
            else:
                gate = packed_projection(weights[prefix + "feed_forward.w1.weight"], x, signs[str(len(x))],
                                         transform["block"])
            up = packed_projection(weights[prefix + "feed_forward.w3.weight"], x, signs[str(len(x))],
                                   transform["block"])
            products = [f32(f32(a * sigmoid(a)) * b) for a, b in zip(gate, up, strict=True)]
            if policy == MIXED_POLICY:
                down = project(weights[prefix + "feed_forward.w2.weight"], products)
            else:
                down = packed_projection(weights[prefix + "feed_forward.w2.weight"], products,
                                         signs[str(len(products))], transform["block"])
            hidden = [a + b for a, b in zip(hidden, norm(down, weights[prefix + "post_ffn_norm.weight"]))]
        logits = project(table, norm(hidden, weights["model.embedding_norm.weight"]))
        rows.append(logits)
    return {
        "device": "cpu", "dtype": "f32", "context": case["context"], "chunk": case["reference"]["chunk"],
        "tokens": case["tokens"], "probes": case["probes"],
        "top_ids": [max(range(VOCAB), key=row.__getitem__) for row in rows],
        "probe_logits": [[row[p] for p in case["probes"]] for row in rows],
    }


def rotation_checks():
    errors = {}
    for width, block in ((128, 128), (2048, 512), (7680, 512)):
        signs = [1 if (i % 7) < 3 else -1 for i in range(width)]
        inputs = [((i * 29) % 47 - 23) / 64 for i in range(width)]
        weights = [((i * 13) % 41 - 20) / 128 for i in range(width)]
        expected = dot(inputs, weights)
        actual = dot(rotate(inputs, signs, block), rotate(weights, signs, block))
        error = abs(expected - actual)
        if error > 1e-5 * max(1, abs(expected)):
            raise ValueError(f"rotation equivalence failed at width {width}: {error}")
        for start in range(0, width, 128):
            trits = [int(w > 0) - int(w < 0) for w in weights[start:start + 128]]
            if unpack_block(pack_block(trits, 0.125)) != (trits, 0.125):
                raise ValueError(f"PTQ1 byte round trip failed at width {width}")
        errors[str(width)] = error
    return errors
