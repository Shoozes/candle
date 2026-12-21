"""Opt-in evidence-grounded d1 decisions. All candidate evidence is public."""

import ast
import hashlib
import json
import math
import re

from tools.lfm3.d1_2b_genace import choice, describe, expression_options, load, resolve_expression, source


STOP_WORDS = {"a", "an", "and", "as", "at", "be", "by", "could", "for", "from", "in", "is", "it",
              "of", "on", "or", "that", "the", "to", "which", "with", "would", "select", "find", "separate"}


def words(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {term for term in re.findall(r"[a-z0-9]+", text.casefold()) if len(term) > 1 and term not in STOP_WORDS}


def excerpt(lines, query, low=1, high=None, *, limit=3):
    """Select short verbatim numbered lines using only query and source text."""
    high = len(lines) if high is None else high
    terms = words(query)
    candidates = [(len(words(line) & terms), index, line.strip())
                  for index, line in enumerate(lines[low - 1:high], low) if line.strip()]
    selected = sorted(sorted(candidates, key=lambda row: (-row[0], row[1]))[:limit], key=lambda row: row[1])
    return " | ".join(f"{index}: {line[:100]}" for _, index, line in selected)


def citation_options(path, lines, query, supplied=None):
    """A deterministic multiscale, overlapping catalog with whole-file fallback."""
    count = len(lines)
    if count < 2:
        raise ValueError("citation source needs at least two lines")
    spans = []
    if supplied:
        match = re.fullmatch(r"(.+):(\d+)-(\d+)", supplied)
        if not match or match[1] != path:
            raise ValueError("invalid supplied seed citation")
        lo, hi = map(int, match.groups()[1:])
        if not 1 <= lo <= hi <= count:
            raise ValueError("supplied seed citation outside source")
        spans.append((lo, hi))
    # Large overlapping windows make cross-block evidence selectable. Smaller
    # windows and source-derived declaration ranges allow precise citations.
    for numerator, denominator, starts in ((3, 4, (0, 1)), (1, 2, (0, 1, 2)), (1, 4, tuple(range(7)))):
        width = math.ceil(count * numerator / denominator)
        for start in starts:
            step = count * ((1 / 8) if denominator == 4 and numerator == 1 else (1 / 4))
            lo = min(count - width + 1, 1 + math.floor(start * step))
            spans.append((lo, min(count, lo + width - 1)))
    # Relevant syntax boundaries provide narrower alternatives without a grader.
    declarations = [index for index, line in enumerate(lines, 1)
                    if re.match(r"\s*(?:async\s+def|def|class|pub\s+fn|fn|function|export\s+(?:async\s+)?function)\s+", line)]
    blocks = []
    terms = words(query)
    for index, lo in enumerate(declarations):
        hi = declarations[index + 1] - 1 if index + 1 < len(declarations) else count
        score = len(words(" ".join(lines[lo - 1:hi])) & terms)
        blocks.append((score, lo, hi))
    spans.extend((lo, hi) for _, lo, hi in sorted(blocks, key=lambda row: (-row[0], row[1]))[:10])
    whole = (1, count)
    spans = [span for span in dict.fromkeys(spans) if span != whole][:25] + [whole]
    return {f"{path}:{lo}-{hi}": f"Lines {lo}-{hi}: {excerpt(lines, query, lo, hi, limit=2)}"
            for lo, hi in spans}


def citation_slice(anchor, path, lines):
    match = re.fullmatch(r"(.+):(\d+)-(\d+)", anchor)
    if not match or match[1] != path:
        raise ValueError("citation does not identify the selected source")
    lo, hi = map(int, match.groups()[1:])
    if not 1 <= lo <= hi <= len(lines):
        raise ValueError("citation is outside the selected source")
    return "\n".join(f"{index}: {lines[index - 1]}" for index in range(lo, hi + 1))


def confirmed(answer):
    if type(answer) not in (float, int) or not math.isfinite(answer) or not 0 <= answer <= 1:
        raise ValueError("invalid finite binary-decision probability")
    return answer >= 0.5


def resolve_fit(operation, fit):
    if operation == "no_fit" and not fit:
        return {"disposition": "hold_no_fit", "gate": "independent operation and fit checks reject both available operations"}
    if operation not in ("sum", "difference") or not fit:
        return {"disposition": "review_required", "gate": "operation and fit assessments disagree"}
    return None


def resolve_grounded_expression(operation, expression, catalog, facts, missing, independently_missing, semantic_accept):
    if expression not in catalog:
        return {"disposition": "review_required", "gate": "expression absent from bound catalog"}
    required = {ref for ref in catalog[expression] if ref in missing}
    if required != set(independently_missing):
        return {"disposition": "review_required", "gate": "expression and independent missing-fact assessments disagree"}
    return resolve_expression(operation, expression, catalog, facts, missing, semantic_accept)


def bind_citation(anchor, entry, public):
    """Bind the actual selected raw source bytes and line range to the manifest."""
    path = entry["path"]
    match = re.fullmatch(r"(.+):(\d+)-(\d+)", anchor)
    if not match or match[1] != path:
        raise ValueError("citation source identity mismatch")
    target = (public / path).resolve(strict=True)
    if not target.is_relative_to(public.resolve()):
        raise ValueError("citation source escapes the public source root")
    body = target.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    if digest != entry["sha256"] or len(body) != entry["bytes"]:
        raise ValueError("selected source no longer matches manifest")
    lo, hi = map(int, match.groups()[1:])
    raw_lines = body.splitlines(keepends=True)
    if not 1 <= lo <= hi <= len(raw_lines):
        raise ValueError("citation outside authenticated source")
    return {"path": path, "revision": entry["revision"], "source_sha256": digest,
            "range": [lo, hi], "span_sha256": hashlib.sha256(b"".join(raw_lines[lo - 1:hi])).hexdigest()}


def select_precise_citation(ask, proposal, objective, path, lines):
    """At most two public proper-range selections; rejection never widens to a whole file."""
    whole = f"{path}:1-{len(lines)}"
    catalog = citation_options(path, lines, objective + " " + proposal["claim"]) if len(lines) > 1 else {}
    catalog.pop(whole, None)
    rejected = []
    selected = None
    for _ in range(min(2, len(catalog))):
        remaining = {anchor: description for anchor, description in catalog.items() if anchor not in rejected}
        if len(remaining) == 1:
            selected = next(iter(remaining))
        else:
            selected = ask({"claim": proposal["claim"], "requested_quantity": objective, "file": path,
                            "numbered_source": describe(lines), "rejected_ranges": rejected},
                           {"citation": choice("Select the smallest proper enclosing range covering the relevant behavior, including required conditions and returned or recorded result. If a range was rejected, choose a different source-derived candidate.", remaining)})["citation"]
        if selected not in remaining:
            raise ValueError("unbound or rejected citation selection")
        answer = ask({"claim": proposal["claim"], "requested_quantity": objective, "citation": selected,
                      "numbered_citation": citation_slice(selected, path, lines)},
                     {"support": choice("Do these exact lines establish the relevant source mechanism or its actual scope limit? Consider every required condition, calculation and returned result. Hypothetical measurements are separate.", {
                         "complete": "The citation contains the necessary source behavior or explicit scope limit",
                         "partial": "The lines omit necessary behavior or a condition",
                         "unrelated": "The lines describe a different mechanism"})})["support"]
        if answer == "complete":
            return selected, True, rejected
        if answer not in ("partial", "unrelated"):
            raise ValueError("unbound citation support assessment")
        rejected.append(selected)
    return selected, False, rejected


def explicit_python_branch(ask, state, path, lines, anchor):
    """Check an explicit public key=value against a literal Python if/else.

    Only a simple, uniquely bound comparison is evaluated. A distinctive
    literal source phrase links the request to one branch. The host can deny
    an excluded branch; ambiguous or unconfirmed branch evidence requires
    review. Other languages and prose conditions retain the scope checks.
    """
    settings = {}
    for key, value in re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?([A-Za-z_][A-Za-z0-9_-]*)['\"]?", state["assumptions"]):
        if key in settings and settings[key] != value:
            return {"disposition": "review_required", "gate": "conflicting explicit source conditions"}
        settings[key] = value
    if not settings or not path.endswith(".py"):
        return None
    try:
        tree = ast.parse("\n".join(lines))
    except SyntaxError:
        return None
    lo, hi = map(int, anchor.rsplit(":", 1)[1].split("-"))
    matches = []
    for function in (node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))):
        for node in (item for item in ast.walk(function) if isinstance(item, ast.If)):
            test = node.test
            if not (node.lineno <= hi and node.end_lineno >= lo and node.orelse and isinstance(test, ast.Compare)
                    and isinstance(test.left, ast.Name) and len(test.ops) == 1
                    and isinstance(test.ops[0], (ast.Eq, ast.NotEq)) and isinstance(test.comparators[0], ast.Constant)
                    and isinstance(test.comparators[0].value, str)):
                continue
            name = test.left.id
            # Accept a direct named input or a unique straight-line alias of
            # an input mapping key. Refuse reassigned or ambiguous aliases.
            stores = [item for item in ast.walk(function) if isinstance(item, ast.Name)
                      and item.id == name and isinstance(item.ctx, ast.Store)]
            key = name if any(arg.arg == name for arg in function.args.args) and not stores else None
            for assignment in function.body:
                if (isinstance(assignment, ast.Assign) and len(assignment.targets) == 1
                        and isinstance(assignment.targets[0], ast.Name) and assignment.targets[0].id == name
                        and len(stores) == 1 and assignment.lineno < node.lineno
                        and isinstance(assignment.value, ast.Subscript) and isinstance(assignment.value.value, ast.Name)
                        and any(arg.arg == assignment.value.value.id for arg in function.args.args)
                        and isinstance(assignment.value.slice, ast.Constant) and isinstance(assignment.value.slice.value, str)):
                    key = assignment.value.slice.value
            if key not in settings:
                continue
            active = settings[key] == test.comparators[0].value
            if isinstance(test.ops[0], ast.NotEq):
                active = not active
            matches.append((key, settings[key], node, active))
    if not matches:
        return None
    if len(matches) != 1:
        return {"disposition": "review_required", "gate": "ambiguous explicit source conditions"}
    key, value, node, active = matches[0]

    def tokens(text):
        terms = re.findall(r"[a-z0-9]+", text.casefold())
        return [term[:-1] if len(term) > 3 and term.endswith("s") and not term.endswith("ss") else term for term in terms]

    ignored = set(tokens(key) + tokens(value) + tokens(node.test.comparators[0].value)) | STOP_WORDS

    def phrases(text):
        terms = tokens(text)
        return {" ".join(pair) for pair in zip(terms, terms[1:]) if not set(pair) & ignored}

    requested = phrases(state["requested_quantity"])
    matches_by_branch = {}
    for name, statements in (("if_branch", node.body), ("else_branch", node.orelse)):
        matches_by_branch[name] = sorted({phrase for statement in statements for item in ast.walk(statement)
                                         if isinstance(item, ast.Constant) and isinstance(item.value, str)
                                         and lo <= item.lineno <= hi for phrase in phrases(item.value) & requested})
    # Distinctive literal phrases establish only a bounded association. Never
    # allow an explicit conditional request on ambiguous or missing evidence.
    supported = [name for name, phrases_found in matches_by_branch.items() if phrases_found]
    evidence = {"input_key": key, "input_value": value, "condition_line": node.lineno,
                "condition": lines[node.lineno-1], "active_branch": "if_branch" if active else "else_branch",
                "literal_phrase_matches": matches_by_branch}
    if len(supported) != 1:
        return {"disposition": "review_required", "gate": "explicit source branch lacks a unique literal phrase", "branch_evidence": evidence}
    if supported[0] != evidence["active_branch"]:
        return {"disposition": "hold_no_fit", "gate": "explicit input condition excludes the source phrase branch", "branch_evidence": evidence}
    # Compare verbatim statement lines containing literal messages rather
    # than entire branches. The source need only define the event measured;
    # a count or aggregate across external runs is not expected in the code.
    descriptions = {}
    for name, statements in (("if_branch", node.body), ("else_branch", node.orelse)):
        locations = sorted({item.lineno for statement in statements for item in ast.walk(statement)
                            if isinstance(item, ast.Constant) and isinstance(item.value, str) and lo <= item.lineno <= hi})
        descriptions[name] = "\n".join(f"{i}: {lines[i-1]}" for i in locations) or "No cited literal observation labels"
    descriptions["unestablished"] = "Neither branch contains a source label for the requested observation"
    selected = ask({"requested_quantity": state["requested_quantity"], "condition": lines[node.lineno-1],
                    "source": path}, {"branch": choice("Which branch explicitly emits or records the named event that the question wants to measure? Match the requested observation to the verbatim source labels. Hypothetical counts or aggregates across separate runs are computed elsewhere and need not appear in the source.", descriptions)})["branch"]
    if selected not in descriptions:
        raise ValueError("unbound branch selection")
    if selected != supported[0]:
        return {"disposition": "review_required", "gate": "source phrase and branch assessments disagree", "branch_evidence": evidence}
    return None


def evidence_scope(ask, state, seed_text, citation_text, binding):
    """A source-bound scope check is independent of mathematical form."""
    evidence = {**state, "seed_claim_locator": seed_text, "selected_citation": citation_text,
                "citation_binding": binding}
    options = {"in_scope": "The cited mechanism directly governs the requested observation; the request is within its actual scope",
               "unsupported_scope": "The cited mechanism has an explicit mode, condition or capability boundary excluding the request",
               "insufficient_evidence": "The citation does not establish whether the requested behavior is in scope"}
    first = ask(evidence, {"scope": choice("Does the cited implementation actually cover the requested behavior under the stated conditions? Do not infer applicability from arithmetic or matching names alone.", options)})["scope"]
    second = ask(evidence, {"scope": choice("Independently check the source's actual mode, conditions and observable behavior against the request. Is the requested behavior supported, explicitly excluded, or unestablished by the supplied lines?", options)})["scope"]
    if first not in options or second not in options:
        raise ValueError("unbound scope assessment")
    return first if first == second else "insufficient_evidence"


def equal_operand_pair(operation, first, second, catalog):
    if first not in catalog or second not in catalog:
        return False
    a, b = catalog[first], catalog[second]
    return a == b or (operation == "sum" and a == b[::-1])


def propose_grounded_fixture(worker, root, *, verified=False):
    holdout = root / "holdout"
    packet = load(holdout / "packet.json")
    public = holdout / "public"
    entries = load(holdout / "manifest.json")
    manifest = {entry["path"]: entry for entry in entries}
    if verified:
        revision = packet["revision"]
        if len(manifest) != len(entries) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("duplicate source identity or unpinned revision")
        for entry in entries:
            target = (public / entry["path"]).resolve(strict=True)
            if (entry["revision"] != revision or entry.get("repo", packet["repo"]).casefold() != packet["repo"].casefold()
                    or not target.is_relative_to(public.resolve())):
                raise ValueError("source repository, revision or path mismatch")
    proposal = packet["review_proposal"]
    seed_anchor = proposal["citation"]
    seed = seed_anchor.rsplit(":", 1)[0]
    objective = proposal["question"]
    query = objective + " " + proposal["claim"]
    sources = {path: source(entry, public) for path, entry in manifest.items()}
    if verified:
        # The displayed line numbers and raw-byte span hash must use the same
        # line boundaries, including CRLF and a final non-terminated line.
        for path, lines in sources.items():
            body = (public / path).read_bytes()
            raw_lines = [line.decode("utf-8").rstrip("\r\n") for line in body.splitlines(keepends=True)]
            if raw_lines != lines:
                raise ValueError("source text and raw-byte line boundaries differ")
    responses = []

    def ask(state, questions):
        response = worker.ask({"state": state if isinstance(state, str) else json.dumps(state, ensure_ascii=False), "questions": questions})
        responses.append(response)
        return {key: value["answer"] for key, value in response["answers"].items()}

    paths = sorted(path for path in sources if path != seed)
    # The original path decision and the content-grounded decision are
    # separately queried. Neither a filename nor a heuristic alone is authority.
    path_answer = ask({"review_proposal": proposal, "fixture": packet["fixture"], "seed": seed,
                       "seed_source": describe(sources[seed]), "candidate_paths": paths},
                      {"source": choice(f"{objective}\nWhich separate source should be read to verify the claim?",
                                        {path: path for path in paths})})["source"]
    options = {path: f"{path}\n{excerpt(sources[path], query, limit=5)}" for path in paths}
    example = ask({"claim": proposal["claim"], "requested_quantity": objective,
                   "seed_excerpt": citation_slice(seed_anchor, seed, sources[seed])},
                  {"source": choice("Which separate source directly implements or constrains the requested behavior? Select from the actual source excerpts.", options)})["source"]
    if example not in options or path_answer not in options:
        raise ValueError("unbound source selection")
    source_agreement = path_answer == example
    # The supplied seed citation is the authenticated host claim locator.
    # It need not independently implement the separate source's mechanism.
    citation_slice(seed_anchor, seed, sources[seed])
    lines = sources[example]
    rejection_history = []
    if verified:
        anchor, citation_ok, rejection_history = select_precise_citation(ask, proposal, objective, example, lines)
        selected = {"seed_anchor": seed_anchor, "example_anchor": anchor}
    else:
        catalog = citation_options(example, lines, query)
        anchor = ask({"claim": proposal["claim"], "requested_quantity": objective, "file": example,
                      "numbered_source": describe(lines)},
                     {"citation": choice("Select a complete enclosing citation for this source: include every relevant condition, computation and returned or recorded result. Select a broader range when evidence crosses blocks.", catalog)})["citation"]
        if anchor not in catalog:
            raise ValueError("unbound citation selection")
        answer = ask({"claim": proposal["claim"], "requested_quantity": objective,
                      "citation": anchor, "numbered_citation": citation_slice(anchor, example, lines)},
                     {"complete": {"type": "noul", "instructions": "Do these actual lines cover the relevant code mechanism? Hypothetical numeric measurements are supplied separately and are not expected in the code."}})["complete"]
        citation_ok = confirmed(answer)
        # Retain the original frozen grounded profile and its fallback behavior.
        selected = {"seed_anchor": seed_anchor, "example_anchor": anchor if citation_ok else f"{example}:1-{len(lines)}"}

    fixture = packet["fixture"]
    facts = {fact["reference"]: fact for fact in fixture["facts"]}
    missing = fixture["unavailable_fact_ids"]
    if len(facts) != len(fixture["facts"]) or len(set(missing)) != len(missing) or facts.keys() & set(missing):
        raise ValueError("fact inventory repeats or contradicts an identity")
    fact_options = {ref: f"{ref}, observed {fact['value']} {fact['unit']}" for ref, fact in facts.items()}
    fact_options.update({ref: f"{ref}, unavailable" for ref in missing})
    state = {"requested_quantity": objective, "assumptions": fixture["assumptions"],
             "facts": fixture["facts"], "unavailable_fact_ids": missing}
    binding = None
    scope = None
    pair_agreement = False

    def finish(decision):
        nonlocal selected
        if verified and decision["disposition"] == "tool_proposal" and not (
                source_agreement and citation_ok and binding and scope == "in_scope" and pair_agreement):
            decision = {"disposition": "review_required", "gate": "grounded evidence, scope or operand gate is incomplete"}
        selected = {**selected, **decision}
        value = None
        if selected["disposition"] == "tool_proposal":
            a, b = facts[selected["left"]]["value"], facts[selected["right"]]["value"]
            value = a + b if selected["operation"] == "sum" else a - b
        result = {"fixture": str(root), "selected": selected, "example": example,
                "computed_proposed_value": value, "tool_invocations": 0, "policy": "grounded-verified" if verified else "grounded",
                "d1_response_ms": [r["wall_ms"] for r in responses],
                "d1_forward_ms": [r["forward_ms"] for r in responses],
                "d1_input_tokens": [r["input_tokens"] for r in responses], "d1_output_tokens": 0,
                "d1_load_ms": responses[0]["load_ms"], "citation_confirmed": citation_ok,
                "source_agreement": source_agreement, "citation_fallback": not citation_ok}
        if verified:
            result.update({"citation_fallback": False, "rejected_citations": rejection_history,
                           "evidence_binding": binding, "scope_assessment": scope, "operand_agreement": pair_agreement})
        return result

    if not source_agreement:
        return finish({"disposition": "review_required", "gate": "path and content source assessments disagree"})
    if verified:
        if not citation_ok:
            return finish({"disposition": "review_required", "gate": "no independently confirmed proper citation"})
        binding = {"seed": bind_citation(seed_anchor, manifest[seed], public),
                   "example": bind_citation(anchor, manifest[example], public)}
        branch_denial = explicit_python_branch(ask, state, example, lines, anchor)
        if branch_denial is not None:
            scope = "unsupported_scope" if branch_denial["disposition"] == "hold_no_fit" else "insufficient_evidence"
            return finish(branch_denial)
        scope = evidence_scope(ask, state, citation_slice(seed_anchor, seed, sources[seed]),
                               citation_slice(anchor, example, lines), binding)
        if scope == "unsupported_scope":
            return finish({"disposition": "hold_no_fit", "gate": "independent scope assessments exclude requested behavior"})
        if scope != "in_scope":
            return finish({"disposition": "review_required", "gate": "grounded scope not independently established"})
    # Classify the mathematical form without availability or measured values
    # influencing the result. Unknown operands are a distinct later gate.
    shape = {"requested_quantity": objective, "named_fields": list(fact_options)}
    operation_options = {
        "sum": "Add two named components for a combined total",
        "difference": "Subtract one named quantity from another for a change, elapsed amount, remainder or reduction",
        "no_fit": "Neither form fits: the request needs division, multiplication, a percentage, conversion, or another unsupported operation"}
    first_form = ask(shape, {"operation": choice("Assume all named fields are available. Which mathematical form does the requested quantity require? Do not classify missing values as an unsupported operation.", operation_options)})["operation"]
    second_form = ask(shape, {"fit": choice("Ignoring data availability, which mathematical operation actually measures the quantity?", {
        "sum": "One addition of named fields",
        "difference": "One ordered subtraction of named fields",
        "no_fit": "No single addition or subtraction can measure this request"})})["fit"]
    route = first_form
    if first_form != second_form:
        # Resolve a disagreement with an independent public-fact assessment.
        # Three distinct choices or an unbound choice cannot authorize a tool.
        third_form = ask(state, {"operation": choice("Which single permitted operation would exactly determine the requested quantity if required facts were observed?", operation_options)})["operation"]
        if third_form not in (first_form, second_form):
            return finish({"disposition": "review_required", "gate": "independent operation assessments disagree"})
        route = third_form
    if route == "no_fit":
        return finish(resolve_fit(route, False))
    if route not in ("sum", "difference"):
        return finish({"disposition": "review_required", "gate": "unbound operation"})
    arithmetic = {**state, "operation": route}
    arithmetic_text = json.dumps(arithmetic, ensure_ascii=False)
    independently_missing = []
    if missing:
        missing_options = {"none": "All necessary fields are observed", **{ref: ref for ref in missing}}
        first = ask(arithmetic, {"missing": choice("Which unavailable named fact is essential to determine the requested quantity? Choose none only when all required facts are already observed.", missing_options)})["missing"]
        second = ask(arithmetic, {"missing": choice("Which named unavailable quantity is an operand of the exact requested mathematical expression? Select none when the missing facts are unrelated to that expression.", missing_options)})["missing"]
        if first != second or first not in missing_options:
            return finish({"disposition": "review_required", "gate": "independent missing-fact identity assessments disagree"})
        if first != "none":
            return finish({"disposition": "hold_missing", "missing": [first], "gate": "two independent assessments identify the required unavailable operand"})
    expressions, descriptions = expression_options(route, fact_options)
    names = {ref: ref for ref in fact_options}

    def direct_expression():
        return ask(arithmetic, {"expression": choice(
            "Select the symbolic expression that represents the requested quantity exactly. For subtraction, A minus B means the minuend A reduced by B; an increase is later minus earlier, a decrease is earlier minus later, and a remainder is total minus used. Select named fields by meaning, including unavailable fields if necessary. Avoid duplicate operands unless the objective explicitly requires them.",
            descriptions)})["expression"]

    def role_expression():
        left_role = "quantity A in A minus B, from which the other must be subtracted" if route == "difference" else "first component of the requested sum"
        right_role = "quantity B in A minus B, subtracted from the first field" if route == "difference" else "other component to add to the chosen left field"
        if verified and route == "difference":
            # Independent semantic roles, without measured numbers influencing
            # the direction. The full expression decision still has to agree.
            role_state = json.dumps({"requested_quantity": objective, "assumptions": fixture["assumptions"],
                                     "named_fields": list(names)}, ensure_ascii=False)
            right = ask(role_state, {"right": choice("Which field must be subtracted? An increase or additional amount subtracts the earlier baseline; a decrease subtracts the later value; a remainder subtracts the used amount. Use the direction required by the question.", names)})["right"]
            left = ask(role_state + "\nField being subtracted: " + right,
                       {"left": choice("Which distinct field is the quantity from which that field must be subtracted? Additional or increased amount is later minus earlier; decrease is earlier minus later; remainder is total minus used. Choose the named field that yields the requested quantity.", names)})["left"]
        else:
            left = ask(arithmetic_text, {"left": choice(f"Which named field supplies the {left_role}? Select its identity, not a numerical result or an unrelated budget.", names)})["left"]
            right = ask(arithmetic_text + "\nSelected left field: " + left,
                        {"right": choice(f"Which named field supplies the {right_role} to obtain exactly the requested quantity?", names)})["right"]
        return next((name for name, pair in expressions.items() if pair == (left, right) or (route == "sum" and pair == (right, left))), None)

    def confirm_expression(candidate):
        if candidate not in expressions:
            return False
        context = arithmetic_text + "\nProposed expression: " + descriptions[candidate] if route == "sum" else {**arithmetic, "proposed_expression": descriptions[candidate]}
        semantic = ask(context, {"valid": {"type": "noul", "instructions": "Does this exact symbolic expression measure the requested quantity using the correct named fields, even if a required value is unavailable?"}})["valid"]
        return confirmed(semantic)

    primary = role_expression if route == "sum" else direct_expression
    secondary = direct_expression if route == "sum" else role_expression
    expression = primary()
    if verified:
        alternative = secondary()
        pair_agreement = equal_operand_pair(route, expression, alternative, expressions)
        if not pair_agreement:
            return finish({"disposition": "review_required", "gate": "independent operand identities or order disagree"})
        left, right = expressions[expression]
        if left == right:
            # This packet schema does not authorize an explicitly repeated
            # operand. Numerical equality cannot substitute for distinct IDs.
            return finish({"disposition": "review_required", "gate": "duplicate operand lacks a supported repeat contract"})
        return finish(resolve_grounded_expression(route, expression, expressions, facts, missing, independently_missing,
                                                  confirm_expression(expression)))
    semantic_accept = confirm_expression(expression)
    if not semantic_accept:
        # A rejected pair is never authorized. Try one independently selected
        # alternative, which must itself pass confirmation.
        alternative = secondary()
        if alternative == expression or alternative not in expressions:
            return finish({"disposition": "review_required", "gate": "independent expression confirmation refused"})
        expression = alternative
        semantic_accept = confirm_expression(expression)
    return finish(resolve_grounded_expression(route, expression, expressions, facts, missing, independently_missing, semantic_accept))
