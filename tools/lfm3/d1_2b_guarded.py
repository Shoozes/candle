"""Opt-in independent public-evidence guard for the unchanged verified policy."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from tools.lfm3.d1_2b_genace import resolve_expression
from tools.lfm3.d1_2b_grounded import bind_citation, citation_options, citation_slice, confirmed, propose_grounded_fixture
from tools.lfm3.d1_2b_public_witness import observation_intent, public_source_witness


def encloses(anchor, path, bounds):
    if not anchor or anchor.rsplit(":", 1)[0] != path:
        return False
    try:
        lo, hi = map(int, anchor.rsplit(":", 1)[1].split("-"))
    except ValueError:
        return False
    return 1 <= lo <= bounds[0] <= bounds[1] <= hi


def proper_witness_anchor(proposal, path, lines, bounds, current, rejected):
    """Use the existing proper catalog, never a whole-file fallback."""
    whole = f"{path}:1-{len(lines)}"
    catalog = citation_options(path, lines, proposal["question"] + " " + proposal["claim"])
    eligible = [anchor for anchor in catalog if anchor != whole and anchor not in rejected and encloses(anchor, path, bounds)]
    if current in eligible:
        return current
    def width(anchor):
        lo, hi = map(int, anchor.rsplit(":", 1)[1].split("-"))
        return hi - lo
    return min(eligible, key=lambda anchor: (width(anchor), anchor)) if eligible else None


def same_expression(selected, intent):
    if selected.get("operation") != intent.operation or intent.pair is None:
        return False
    chosen = selected.get("left"), selected.get("right")
    return chosen == intent.pair or (intent.operation == "sum" and chosen == intent.pair[::-1])


def propose_guarded_fixture(worker, root, *, generalized=False):
    """The v5 path is advisory; only the final guarded result can be proposed.

    An unrecognized public intent or source is review-required. No historical
    rubric, repository identity, hidden target or external evaluator is used.
    """
    holdout = Path(root) / "holdout"
    inputs = {path: path.read_bytes() for path in (holdout / "packet.json", holdout / "manifest.json")}
    packet = json.loads(inputs[holdout / "packet.json"])
    manifest = {entry["path"]: entry for entry in json.loads(inputs[holdout / "manifest.json"])}
    public = holdout / "public"

    def check_inputs():
        if any(path.read_bytes() != body for path, body in inputs.items()):
            raise ValueError("guarded packet or manifest changed during decision")
        if generalized:
            for entry in manifest.values():
                body = (public / entry["path"]).read_bytes()
                if len(body) != entry["bytes"] or hashlib.sha256(body).hexdigest() != entry["sha256"]:
                    raise ValueError("guarded source no longer matches manifest")

    result = propose_grounded_fixture(worker, root, verified=True)
    check_inputs()
    previous = result["selected"].copy()
    result["policy"] = "grounded-guarded-generalized" if generalized else "grounded-guarded"
    result["verified_disposition"] = previous["disposition"]
    result["verified_scope_assessment"] = result["scope_assessment"]
    result["verified_operand_agreement"] = result["operand_agreement"]
    result["verified_citation_confirmed"] = result["citation_confirmed"]
    result["independent_witness"] = None
    result["guarded_operand_confirmed"] = False
    seed_anchor = previous.get("seed_anchor")
    example_anchor = previous.get("example_anchor")

    def ask(state, questions):
        response = worker.ask({"state": json.dumps(state, ensure_ascii=False), "questions": questions})
        result["d1_response_ms"].append(response["wall_ms"])
        result["d1_forward_ms"].append(response["forward_ms"])
        result["d1_input_tokens"].append(response["input_tokens"])
        return {key: answer["answer"] for key, answer in response["answers"].items()}

    def finish(decision, value=None):
        check_inputs()
        if result["evidence_binding"] and seed_anchor and example_anchor:
            current = {role: bind_citation(anchor, manifest[anchor.rsplit(":", 1)[0]], public)
                       for role, anchor in (("seed", seed_anchor), ("example", example_anchor))}
            if current != result["evidence_binding"]:
                raise ValueError("guarded evidence changed during decision")
        result["selected"] = {"seed_anchor": seed_anchor, "example_anchor": example_anchor, **decision}
        result["computed_proposed_value"] = value if decision["disposition"] == "tool_proposal" else None
        return result

    def review(reason):
        return finish({"disposition": "review_required", "gate": reason})

    if not result["source_agreement"] or not result["citation_confirmed"] or not result["evidence_binding"]:
        return review("verified source or proper citation did not clear")

    proposal = packet["review_proposal"]
    source = result["example"]
    seed = seed_anchor.rsplit(":", 1)[0]
    bindings = {"seed": bind_citation(seed_anchor, manifest[seed], public),
                "example": bind_citation(example_anchor, manifest[source], public)}
    if bindings != result["evidence_binding"]:
        raise ValueError("guarded evidence changed after verified proposal")
    body = (public / source).read_bytes()
    if hashlib.sha256(body).hexdigest() != manifest[source]["sha256"]:
        raise ValueError("guarded source no longer matches manifest")
    lines = body.decode("utf-8").splitlines()
    if generalized:
        from tools.lfm3.d1_2b_generalized_witness import generalized_binding
        intent, witness = generalized_binding(packet, source, lines)
        if witness is not None and witness["kind"] in ("explicit_structural_observation", "structural_conditional_record",
                                                        "structural_source_expression"):
            # Newly admitted structural evidence must uniquely locate the
            # requested observation amongst all eligible authenticated files.
            for other in manifest.keys() - {source, seed}:
                other_lines = (public / other).read_bytes().decode("utf-8").splitlines()
                if generalized_binding(packet, other, other_lines)[1] is not None:
                    return review("independent source witness is ambiguous")
    else:
        intent = observation_intent(packet)
        witness = public_source_witness(packet, source, lines, intent) if intent is not None else None
    if intent is None:
        return review("public arithmetic intent is not uniquely established")
    if witness is None:
        return review("public source does not uniquely establish the requested observation")
    result["independent_witness"] = {"intent": asdict(intent), "source": witness}
    candidate = proper_witness_anchor(proposal, source, lines, witness["range"], example_anchor,
                                      result["rejected_citations"])
    if candidate is None:
        result["citation_confirmed"] = False
        return review("no proper citation encloses the independent source evidence")
    if candidate != example_anchor:
        result["rejected_citations"].append(example_anchor)
        answer = ask({"claim": proposal["claim"], "requested_quantity": proposal["question"],
                      "citation": candidate, "numbered_citation": citation_slice(candidate, source, lines)},
                     {"support": {"type": "choice", "instructions": "Do these exact lines establish the relevant source mechanism or its actual scope limit? Consider every required condition, calculation and returned result. Hypothetical measurements are separate.",
                                  "criteria": {"complete": "The citation contains the necessary source behavior or explicit scope limit",
                                               "partial": "The lines omit necessary behavior or a condition",
                                               "unrelated": "The lines describe a different mechanism"}}})["support"]
        if answer not in ("complete", "partial", "unrelated"):
            raise ValueError("unbound guarded support assessment")
        if answer != "complete":
            result["citation_confirmed"] = False
            return review("independent proper citation confirmation refused")
        example_anchor = candidate
        result["evidence_binding"]["example"] = bind_citation(candidate, manifest[source], public)
    result["scope_assessment"] = witness["scope"]
    if witness["scope"] == "unsupported_scope":
        return finish({"disposition": "hold_no_fit", "gate": "public condition excludes the requested observation"})
    if intent.operation == "no_fit":
        return finish({"disposition": "hold_no_fit", "gate": "public request requires an unsupported arithmetic form"})
    if witness["scope"] != "in_scope":
        return review("public condition does not establish the observation scope")

    fixture = packet["fixture"]
    facts = {fact["reference"]: fact for fact in fixture["facts"]}
    missing = fixture["unavailable_fact_ids"]
    left, right = intent.pair
    if left == right:
        return review("public arithmetic witness repeats an operand")
    # The exact named-field witness resolves missing-vs-no-fit independently
    # of any mistaken operation or missing identity from the advisory path.
    decision = resolve_expression(intent.operation, "witness", {"witness": intent.pair}, facts, missing, True)
    if decision["disposition"] == "hold_missing":
        return finish({"disposition": "hold_missing", "missing": decision["missing"], "gate": "public expression contains an unavailable operand"})
    if decision["disposition"] != "tool_proposal":
        return review(decision["gate"])

    if previous["disposition"] == "tool_proposal":
        if not same_expression(previous, intent):
            return review("verified proposal conflicts with the independent public expression")
    else:
        if "left" in previous and "right" in previous and not same_expression(previous, intent):
            return review("verified rejected operands conflict with the independent public expression")
        if previous.get("gate") in ("expression absent or semantic confirmation refused",
                                     "duplicate operand lacks a supported repeat contract"):
            return review("verified expression refusal retained")
        # A model refusal is never converted by majority vote. Recover only
        # when a new confirmation agrees with the independently grounded pair.
        confirmation = ask({"requested_quantity": proposal["question"], "assumptions": fixture["assumptions"],
                            "facts": fixture["facts"], "unavailable_fact_ids": missing,
                            "source_citation": citation_slice(example_anchor, source, lines),
                            "proposed_expression": {"operation": intent.operation, "left": left, "right": right}},
                           {"guarded_confirm": {"type": "noul", "instructions": "Do these exact named operands, in this arithmetic order, measure the requested quantity under the cited source scope and supplied observations? Confirm only when the source defines the observation and the fields match the requested operation. Do not require hypothetical aggregate counts to appear in source code."}})["guarded_confirm"]
        if not confirmed(confirmation):
            return review("independently grounded expression confirmation refused")
    a, b = facts[left]["value"], facts[right]["value"]
    value = a + b if intent.operation == "sum" else a - b
    result["guarded_operand_confirmed"] = True
    return finish({"disposition": "tool_proposal", "operation": intent.operation, "left": left, "right": right,
                   "gate": "bound public observation and exact independent expression confirmed"}, value)
