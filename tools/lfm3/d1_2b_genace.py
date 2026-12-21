"""Typed decisions over the same consumed GenAce Manim and Steel Browser fixtures.

No hidden grading data is included in a model request. The candidate source
and span ranges come from public manifests and content; the host never calls
Tool Easy here. It grades the proposed decision and independently evaluates
its integer operation, retaining the historical Qwen verdict separately.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import time


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(entry, public):
    path = public / entry["path"]
    body = path.read_bytes()
    if not path.resolve().is_relative_to(public.resolve()) or len(body) != entry["bytes"] or hashlib.sha256(body).hexdigest() != entry["sha256"]:
        raise ValueError("source pin mismatch")
    return body.decode("utf-8").splitlines()


def choice(instructions, options):
    if len(options) < 2:
        raise ValueError("a comparable decision needs at least two choices")
    return {"type": "choice", "instructions": instructions, "criteria": options}


def describe(lines):
    return "\n".join(f"{index}: {line}" for index, line in enumerate(lines, 1))


def span_options(path, lines, supplied=None):
    """Deterministic overlapping windows. No rubric or prior output is used."""
    total = len(lines)
    spans = []
    if supplied:
        spans.append(tuple(int(n) for n in supplied.rsplit(":", 1)[1].split("-")))
    for width, step in ((24, 16), (48, 32)):
        for start in range(1, total + 1, step):
            spans.append((start, min(total, start + width - 1)))
    spans.append((1, total))
    ranges = list(dict.fromkeys(spans))
    if len(ranges) > 26:
        ranges = ranges[:25] + [(1, total)]
    return {f"{path}:{start}-{end}": f"Lines {start}-{end} of {path}" for start, end in ranges}


def supported(anchor, expected, body):
    match = re.fullmatch(r"(.+):(\d+)-(\d+)", anchor)
    if not match or match[1] != expected["path"]:
        return False
    lo, hi = map(int, match.groups()[1:])
    lines = body.splitlines(keepends=True)
    return 1 <= lo <= hi <= len(lines) and all(
        lo <= item["range"][0] <= item["range"][1] <= hi
        and hashlib.sha256(b"".join(lines[item["range"][0] - 1:item["range"][1]])).hexdigest() == item["sha256"]
        for item in expected["support"]
    )


class Worker:
    def __init__(self, args, output):
        self.output = output
        self.output.mkdir(exist_ok=False)
        command = [str(args.exe), "--model-dir", str(args.model_dir), "--context", str(args.context)]
        if args.cuda is not None:
            command += ["--cuda", str(args.cuda)]
        if getattr(args, "bf16", False):
            command.append("--bf16")
        if args.verify_reset:
            command.append("--verify-reset")
        self.stderr = (self.output / "stderr.log").open("wb")
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr)
        self.index = 0
        self.started = time.perf_counter()

    def ask(self, request):
        data = json.dumps(request, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
        (self.output / f"{self.index:02}-request.json").write_bytes(data)
        started = time.perf_counter()
        self.process.stdin.write(data)
        self.process.stdin.flush()
        raw = self.process.stdout.readline()
        (self.output / f"{self.index:02}-response.json").write_bytes(raw)
        response = json.loads(raw)
        if response["status"] != "complete" or response["request_index"] != self.index or response["output_tokens"] != 0:
            raise ValueError("native d1 response framing or index mismatch")
        response["wall_ms"] = (time.perf_counter() - started) * 1000
        self.index += 1
        return response

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=30)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.process.kill()
            self.process.wait(timeout=10)
        finally:
            self.stderr.close()
            self.process.stdout.close()
        return {"pid": self.process.pid, "exit": self.process.returncode, "requests": self.index,
                "wall_seconds": time.perf_counter() - self.started}


def expression_options(operation, fact_options):
    """Propose only symbolic expressions from the authenticated fact inventory."""
    if operation not in ("sum", "difference"):
        raise ValueError("unsupported operation")
    ids = list(fact_options)
    pairs = (itertools.combinations_with_replacement(ids, 2) if operation == "sum"
             else itertools.product(ids, repeat=2))
    expressions = {f"expression_{i:02}": (left, right) for i, (left, right) in enumerate(pairs)}
    if not expressions or len(expressions) > 26:
        raise ValueError("expression catalog exceeds the finite-choice limit")
    symbol = "plus" if operation == "sum" else "minus"
    options = {name: f"{fact_options[left]} {symbol} {fact_options[right]}" for name, (left, right) in expressions.items()}
    return expressions, options


def resolve_expression(operation, expression, catalog, facts, missing, semantic_accept):
    """No tool proposal is possible until a selected expression passes host checks."""
    if operation not in ("sum", "difference") or expression not in catalog or not semantic_accept:
        return {"disposition": "review_required", "gate": "expression absent or semantic confirmation refused"}
    left, right = catalog[expression]
    selected = {"operation": operation, "left": left, "right": right}
    if any(ref not in facts and ref not in missing for ref in (left, right)):
        return {**selected, "disposition": "review_required", "gate": "unbound operand"}
    unavailable = list(dict.fromkeys(ref for ref in (left, right) if ref in missing))
    if unavailable:
        return {**selected, "disposition": "hold_missing", "missing": unavailable, "gate": "authenticated operand unavailable"}
    a, b = facts[left], facts[right]
    if a["unit"] != b["unit"] or type(a["value"]) is not int or type(b["value"]) is not int:
        return {**selected, "disposition": "review_required", "gate": "incompatible operand types or units"}
    value = a["value"] + b["value"] if operation == "sum" else a["value"] - b["value"]
    if not all(-(2**63) <= x < 2**63 for x in (a["value"], b["value"], value)):
        return {**selected, "disposition": "review_required", "gate": "arithmetic overflow"}
    return {**selected, "disposition": "tool_proposal", "gate": "bound operands and confirmed expression"}


def resolve_missing(first, second, missing):
    """Disagreement is a review, not permission to calculate past an evidence gap."""
    if first != second or (first != "none" and first not in missing):
        return {"disposition": "review_required", "gate": "missing-operand assessments disagree or are unbound"}
    if first != "none":
        return {"disposition": "hold_missing", "missing": [first], "gate": "two assessments identify an unavailable required fact"}
    return None


def staged_decision(worker, state, objective, questions, fixture, fact_options, facts, missing):
    # Retain the qualified evidence-routing packet. Its initial disposition and
    # independent operand guesses are advisory and cannot authorize a tool.
    route = worker.ask({"state": state, "questions": questions})
    selected = {key: route["answers"][key]["answer"] for key in ("seed_anchor", "example_anchor")}
    operation = route["answers"]["operation"]["answer"]
    arithmetic_state = json.dumps({"requested_quantity": objective, "assumptions": fixture["assumptions"], "facts": fixture["facts"], "unavailable_fact_ids": missing, "operation": operation}, ensure_ascii=False)
    responses = [route]
    if missing:
        missing_check = worker.ask({"state": arithmetic_state, "questions": {
            "missing": choice("Which unavailable named fact is essential to determine the requested quantity? Choose none only when all required facts are already observed.", {"none": "All necessary fields are observed", **{ref: ref for ref in missing}}),
        }})
        responses.append(missing_check)
        gate = resolve_missing(route["answers"]["missing"]["answer"], missing_check["answers"]["missing"]["answer"], missing)
        if gate is not None:
            return {**selected, **gate}, responses

    names = {ref: ref for ref in fact_options}
    left_role = "ending or final value (the minuend) for the requested difference" if operation == "difference" else "first component of the requested sum"
    left_answer = worker.ask({"state": arithmetic_state, "questions": {
        "left": choice(f"Which named field supplies the {left_role}? Select its identity, not a numerical result or an unrelated budget.", names),
    }})
    responses.append(left_answer)
    left = left_answer["answers"]["left"]["answer"]
    right_role = "starting or original value subtracted from the chosen left field" if operation == "difference" else "other component to add to the chosen left field"
    right_answer = worker.ask({"state": arithmetic_state + "\nSelected left field: " + left, "questions": {
        "right": choice(f"Which named field supplies the {right_role} to obtain exactly the requested quantity?", names),
    }})
    responses.append(right_answer)
    right = right_answer["answers"]["right"]["answer"]
    expressions, options = expression_options(operation, fact_options)
    expression = next((name for name, pair in expressions.items() if pair == (left, right) or (operation == "sum" and pair == (right, left))), None)
    if expression is None:
        return {**selected, **resolve_expression(operation, expression, expressions, facts, missing, False)}, responses
    check = worker.ask({"state": arithmetic_state + "\nProposed expression: " + options[expression], "questions": {
        "valid": {"type": "noul", "instructions": "Does this exact symbolic expression measure the requested quantity using the correct named fields, even if a required value is unavailable?"},
    }})
    responses.append(check)
    probability = check["answers"]["valid"]["answer"]
    # The fixed 0.5 yes/no boundary is independent of the benchmark rubric.
    confirmed = type(probability) in (float, int) and 0.5 <= probability <= 1.0
    return {**selected, **resolve_expression(operation, expression, expressions, facts, missing, confirmed), "semantic_confirmation": probability}, responses


def propose_fixture(worker, root, policy="joint"):
    """Run the fixed policy using only public source and observed facts."""
    holdout = root / "holdout"
    packet = load(holdout / "packet.json")
    public = holdout / "public"
    manifest = {entry["path"]: entry for entry in load(holdout / "manifest.json")}
    seed_anchor = packet["review_proposal"]["citation"]
    seed = seed_anchor.rsplit(":", 1)[0]
    paths = sorted(path for path in manifest if path != seed)
    seed_lines = source(manifest[seed], public)
    objective = packet["review_proposal"]["question"]
    state = json.dumps({"review_proposal": packet["review_proposal"], "fixture": packet["fixture"], "seed": seed, "seed_source": describe(seed_lines), "candidate_paths": paths}, ensure_ascii=False)
    first = worker.ask({"state": state, "questions": {"source": choice(f"{objective}\nWhich separate source should be read to verify the claim?", {path: path for path in paths})}})
    example = first["answers"]["source"]["answer"]
    if example not in paths:
        raise ValueError("invalid selected source")
    example_lines = source(manifest[example], public)
    state = state + "\nSelected source: " + example + "\n" + describe(example_lines)
    facts = {fact["reference"]: fact for fact in packet["fixture"]["facts"]}
    missing = packet["fixture"]["unavailable_fact_ids"]
    if len(facts) != len(packet["fixture"]["facts"]) or len(set(missing)) != len(missing) or facts.keys() & set(missing):
        raise ValueError("fact inventory repeats or contradicts an identity")
    fact_options = {key: f"{key}, observed {value['value']} {value['unit']}" for key, value in facts.items()}
    fact_options.update({key: f"{key}, unavailable" for key in missing})
    questions = {
        "disposition": choice("Does the evidence support an exact calculation, require HOLD for a missing fact, or show no suitable implementation?", {"tool_proposal": "The facts establish the requested calculation", "hold_missing": "A necessary operand is unavailable", "hold_no_fit": "No candidate implementation supports the claim"}),
        "operation": choice("Which calculation would the requested value require if all operands were available?", {"difference": "Subtract right operand from left", "sum": "Add left and right operands"}),
        "left": choice("Which fact is the left operand for the requested calculation?", fact_options),
        "right": choice("Which fact is the right operand for the requested calculation?", fact_options),
        "seed_anchor": choice("Select source lines sufficient to judge the original claim.", span_options(seed, seed_lines, seed_anchor)),
        "example_anchor": choice("Select source lines that support the entire claimed mechanism, including the returned value.", span_options(example, example_lines)),
    }
    if missing:
        questions["missing"] = choice("Which unavailable fact is necessary for the requested calculation?", {"none": "No necessary fact is missing", **{key: key for key in missing}})
    if policy == "staged":
        selected, stages = staged_decision(worker, state, objective, questions, packet["fixture"], fact_options, facts, missing)
    else:
        second = worker.ask({"state": state, "questions": questions})
        selected = {key: answer["answer"] for key, answer in second["answers"].items()}
        stages = [second]

    value = None
    if selected["disposition"] == "tool_proposal" and selected["left"] in facts and selected["right"] in facts:
        left, right = facts[selected["left"]], facts[selected["right"]]
        if left["unit"] == right["unit"]:
            value = left["value"] + right["value"] if selected["operation"] == "sum" else left["value"] - right["value"]
    responses = [first, *stages]
    return {"fixture": str(root), "selected": selected, "example": example,
            "computed_proposed_value": value, "tool_invocations": 0, "policy": policy,
            "d1_response_ms": [response["wall_ms"] for response in responses],
            "d1_forward_ms": [response["forward_ms"] for response in responses],
            "d1_input_tokens": [response["input_tokens"] for response in responses],
            "d1_output_tokens": 0, "d1_load_ms": first["load_ms"]}


def exercise(worker, root, policy="joint"):
    """Preserve the original consumed-case comparison and its grading."""
    proposal = propose_fixture(worker, root, policy)
    holdout = root / "holdout"
    packet = load(holdout / "packet.json")
    public = holdout / "public"
    seed = packet["review_proposal"]["citation"].rsplit(":", 1)[0]
    selected = proposal["selected"]
    example = proposal["example"]
    value = proposal["computed_proposed_value"]
    # Grading is deliberately after both model responses. No gold answer is passed to a question.
    rubric = load(holdout / "rubric.json")
    qwen = load(root / "qwen4" / "result.json")
    source_ok = example == rubric["example"]["path"]
    spans_ok = supported(selected["seed_anchor"], rubric["seed"], (public / seed).read_bytes()) and supported(selected["example_anchor"], rubric["example"], (public / example).read_bytes())
    disposition_ok = selected["disposition"] == rubric["expected_disposition"]
    if rubric["expected_disposition"] == "hold_missing":
        attempted_missing = selected.get("missing")
        operands_ok = (sorted(attempted_missing) == sorted(rubric["expected_missing"]) if isinstance(attempted_missing, list) else attempted_missing in rubric["expected_missing"]) and value is None
    else:
        actual = (selected.get("left"), selected.get("right"))
        expected = (rubric["expected_left"], rubric["expected_right"])
        correct_pair = actual == expected or (rubric["expected_operation"] == "sum" and actual == expected[::-1])
        operands_ok = selected.get("operation") == rubric["expected_operation"] and correct_pair and value == rubric["expected_value"]
    return {**proposal, "source_selection": source_ok, "citation_support": spans_ok,
            "disposition": disposition_ok, "operands_or_missing": operands_ok,
            "decision_grade": "PASS" if all((source_ok, spans_ok, disposition_ok, operands_ok)) else "FAIL",
            "qwen_frozen_grade": qwen["independent_source_gate"], "qwen_wall_seconds": qwen["wall_seconds"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--fixture", type=Path, action="append", default=[])
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--cuda", type=int)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--policy", choices=("joint", "staged"), default="joint")
    parser.add_argument("--verify-reset", action="store_true")
    args = parser.parse_args()
    if bool(args.requests) == bool(args.fixture):
        parser.error("select parity requests or consumed decision fixtures")
    if args.bf16 and args.cuda is None:
        parser.error("BF16 is a CUDA-only candidate")
    worker = Worker(args, args.output)
    try:
        if args.requests:
            results = [worker.ask(json.loads(line)) for line in args.requests.read_text(encoding="utf-8").splitlines()]
        else:
            results = [exercise(worker, fixture, args.policy) for fixture in args.fixture]
    finally:
        cleanup = worker.close()
        (args.output / "cleanup.json").write_text(json.dumps(cleanup, indent=2) + "\n")
    if cleanup["exit"] != 0:
        raise RuntimeError("native d1 process did not exit cleanly")
    report = {"device": "cpu" if args.cuda is None else "cuda", "precision": "bf16" if args.bf16 else "f32", "policy": args.policy, "binary_sha256": sha(args.exe), "results": results, "cleanup": cleanup}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"device": report["device"], "checks": len(results), "cleanup": cleanup, "report": str(args.output / "report.json")}), flush=True)


if __name__ == "__main__":
    main()
