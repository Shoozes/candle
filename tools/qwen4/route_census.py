"""Select one eligible routed-down expert from the frozen six-case Qwen4 trace."""

import json
import re
from collections import Counter


def read_trace(path):
    prefix = "decode_probe {"
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        offset = line.find(prefix)
        if offset >= 0:
            rows.append(json.loads(line[offset + len(prefix) - 1:]))
    return rows


def decode_rows(case, trace):
    """Check the per-decision binding before accepting any coverage or miss."""
    name = case["id"]
    if trace["prompt_ids"] != case["prompt_ids"]:
        raise ValueError(f"{name}: prompt IDs differ from the frozen input")
    decisions = trace["generated_ids"].copy()
    eos = trace["eos"]
    if eos is not None:
        decisions.append(eos)
    hashes = trace["logits_sha256"]
    rows = trace["decode_router_rows"]
    if (
        not 1 <= len(decisions) <= case["max_new_tokens"]
        or len(hashes) != len(decisions)
        or len(rows) != len(decisions) - 1
        or any(not re.fullmatch(r"[0-9a-f]{64}", digest) for digest in hashes)
    ):
        raise ValueError(f"{name}: incomplete decision trace")
    for index, row in enumerate(rows, 1):
        if (
            row["decision_row"] != index
            or row["input_position"] != len(case["prompt_ids"]) + index - 1
            or row["next_token"] != decisions[index]
            or row["logits_sha256"] != hashes[index]
        ):
            raise ValueError(f"{name}: decode row {index} does not match its decision")
        ids = row["selected_experts"]
        if (
            len(ids) != 8
            or any(type(expert) is not int or not 0 <= expert < 256 for expert in ids)
            or len(set(ids)) != 8
            or type(row["is_ordinary_content"]) is not bool
            or (index == len(trace["generated_ids"]) and row["is_ordinary_content"])
        ):
            raise ValueError(f"{name}: invalid census evidence at decode row {index}")
    return rows


def score(protocol, traces):
    """Require both lexical families and an exercised case with no decode selection."""
    cases = protocol["cases"]
    if (
        Counter(case["family"] for case in cases) != {None: 2, "bird": 2, "fish": 2}
        or len({case["id"] for case in cases}) != 6
        or [trace["id"] for trace in traces] != [case["id"] for case in cases]
    ):
        raise ValueError("Census must contain the six frozen cases in order")
    # The packet order is the matrix index. Keep it even when an ID is excluded.
    packet_experts = protocol["packet_experts"]
    if (
        any(type(expert) is not int or not 0 <= expert < 256 for expert in packet_experts)
        or len(set(packet_experts)) != len(packet_experts)
        or 90 not in packet_experts
    ):
        raise ValueError("Invalid authenticated expert order")
    eligible = {expert: index for index, expert in enumerate(packet_experts) if expert != 90}
    hits = {expert: {"bird": [], "fish": []} for expert in eligible}
    misses = {expert: [] for expert in eligible}
    aligned = []
    for case, trace in zip(cases, traces, strict=True):
        rows = decode_rows(case, trace)
        name = case["id"]
        if rows:
            selected = {expert for row in rows for expert in row["selected_experts"]}
            for expert in eligible.keys() - selected:
                misses[expert].append(name)
        family = case["family"]
        if family is None:
            continue
        prefix = case["expected_prefix_ids"]
        index = len(prefix)
        if not prefix:
            raise ValueError(f"{name}: missing frozen generated prefix")
        matched = trace["generated_ids"][:index] == prefix
        row = rows[index - 1] if index <= len(rows) else None
        aligned.append({"id": name, "family": family, "matched_prefix": matched, "decision": row})
        if matched and row is not None and row["is_ordinary_content"]:
            for expert in row["selected_experts"]:
                if expert in eligible:
                    hits[expert][family].append(name)

    ranked = sorted(
        (expert for expert, families in hits.items() if all(families.values()) and misses[expert]),
        key=lambda expert: (-sum(map(len, hits[expert].values())), expert),
    )
    selection = None
    if ranked:
        expert = ranked[0]
        selection = {
            "expert": expert,
            "bf16_matrix_index": eligible[expert],
            "hits_by_family": hits[expert],
            "distinct_qualifying_cases": sum(map(len, hits[expert].values())),
            "natural_decode_miss_cases": misses[expert],
        }
    return {
        "selection": selection,
        "eligible_expert_count": len(eligible),
        "qualified_expert_count": len(ranked),
        "decode_row_count": sum(len(trace["decode_router_rows"]) for trace in traces),
        "aligned_contrasts": aligned,
    }
