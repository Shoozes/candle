"""Bounded additional public expression and structural observation witnesses.

Expressions must bind two public fact identities through an explicit arithmetic
relation. Source proof covers observable declarations, not arbitrary program
semantics. Unrecognized or ambiguous language and control flow stays in review.
"""

import ast
import re
from dataclasses import dataclass

from tools.lfm3.d1_2b_public_witness import (Intent, observation_intent, public_source_witness,
    quantity_text, request_text, disjoint_asserted, declarations, brace_branches, complement_evidence)


def words(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    result = []
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        result.append(word)
    return tuple(result)


def metric(name):
    """Normalize the name of the observation without dropping its quantity kind."""
    parts = words(name)
    if len(parts) > 1 and parts[0] == "count":
        return parts[1:] + ("count",)
    return parts


def fact_aliases(names):
    aliases = {}
    for name in names:
        parts = name.rsplit(".", 1)
        field = words(parts[-1])
        scope = words(parts[0]) if len(parts) == 2 else ()
        options = {words(name), field}
        if scope and field:
            options.update((field + scope, field + ("of",) + scope, field + ("in",) + scope))
        for alias in options:
            if alias:
                aliases.setdefault(alias, set()).add(name)
    return {alias: next(iter(bound)) for alias, bound in aliases.items() if len(bound) == 1}


# Two-slot relational grammar. The connector supplies operand order, independent
# of the advisory model or the order and numerical values of the supplied facts.
RELATIONS = (
    ("difference", (), ("minus",), False),
    ("difference", ("subtract",), ("from",), True),
    ("difference", ("how", "much", "larger", "is"), ("than",), False),
    ("difference", ("how", "much", "greater", "is"), ("than",), False),
    ("difference", ("change", "from"), ("to",), True),
    ("difference", ("delta", "from"), ("to",), True),
    ("sum", (), ("plus",), False),
    ("sum", ("sum", "of"), ("and",), False),
    ("sum", ("combined", "total", "of"), ("and",), False),
    ("sum", ("add",), ("to",), False),
    ("no_fit", (), ("times",), False),
    ("no_fit", (), ("divided", "by"), False),
    ("no_fit", ("product", "of"), ("and",), False),
    ("no_fit", ("ratio", "of"), ("to",), False),
)


def expression_query(question):
    quantity = quantity_text(question)
    if not quantity:
        quantity = re.split(r"(?<=[.!?])\s+", request_text(question))[-1]
    quantity = re.sub(r"\s-\s", " minus ", quantity)
    quantity = quantity.replace("+", " plus ").replace("*", " times ")
    quantity = re.sub(r"\s/\s", " divided by ", quantity)
    query = words(quantity)
    for prefix in (("what", "was"), ("what", "is"), ("report",), ("give",)):
        if query[:len(prefix)] == prefix:
            query = query[len(prefix):]
            break
    if query[:1] == ("the",):
        query = query[1:]
    if query[-2:] == ("if", "possible"):
        query = query[:-2]
    # A report locator after an otherwise explicit expression is not an
    # additional arithmetic operand. Only the simple referential form fits.
    text = re.sub(r" (?:from|in) the (?:(?:observation|source) )?(?:report|snapshot|record)$", "", " ".join(query))
    return tuple(text.split())


def explicit_intent(packet):
    fixture = packet["fixture"]
    question = packet["review_proposal"]["question"]
    names = [fact["reference"] for fact in fixture["facts"]] + fixture["unavailable_fact_ids"]
    if len(names) != len(set(names)):
        return None
    aliases = fact_aliases(names)
    query = expression_query(question)

    def identity(tokens):
        if tokens in aliases:
            return aliases[tokens]
        if tokens[:1] == ("the",):
            return aliases.get(tokens[1:])
        return None

    matches = set()
    for operation, prefix, connector, reverse in RELATIONS:
        if query[:len(prefix)] != prefix:
            continue
        body = query[len(prefix):]
        for offset in range(1, len(body) - len(connector)):
            if body[offset:offset + len(connector)] != connector:
                continue
            a = identity(body[:offset])
            b = identity(body[offset + len(connector):])
            if not a or not b or a == b:
                continue
            if reverse:
                a, b = b, a
            if operation == "sum":
                a, b = sorted((a, b))
            matches.add((operation, a, b))
    if len(matches) != 1:
        return None
    operation, left, right = matches.pop()
    if operation == "sum" and not independent_counts(packet):
        return None
    observations = tuple(dict.fromkeys(metric(ref.rsplit(".", 1)[-1]) for ref in (left, right)))
    if any(not name or set(name) <= {"count", "number", "total", "value", "item"} for name in observations):
        return None
    return Intent(operation, None if operation == "no_fit" else (left, right),
                  "explicit_public_expression", observations)


def independent_counts(packet):
    assumptions = packet["fixture"]["assumptions"]
    question = packet["review_proposal"]["question"]
    uncertain = {"may", "might", "unknown", "uncertain", "possibly", "unless", "if"}
    # Scope uncertainty is resolved separately; overlap-specific uncertainty
    # or contradictory joint counting still denies additive authority.
    clauses = re.split(r"[.;]", request_text(question) + ". " + assumptions)
    for clause in clauses:
        normalized = re.sub(r"\bnon[- ]?overlapping\b|\b(?:do not|does not|no|without) overlap\b", " disjoint ", clause, flags=re.I)
        if re.search(r"\boverlap\w*\b|\b(?:share\w*\s+(?:an?|the|some|one)|same\s+\w+\s+can appear|not\s+mutually\s+exclusive)\b", normalized, re.I):
            return False
        if ("disjoint" in words(normalized) and (set(words(normalized)) & uncertain or
                 re.search(r"\bnot\s+(?:necessarily\s+)?disjoint\b", clause, re.I))):
            return False
    return disjoint_asserted("", assumptions)


ROLE_GRAMMAR = (
    ("sum", r"(?:combined|sum of|total of|put together)(?: the)?(?: (?:number|count) of)? (?P<field>.+?) (?:from|reported by|for) (?P<a>.+?) and (?P<b>.+)"),
    ("difference", r"(?:how many )?more (?P<field>.+?) (?:were |was )?(?:recorded|reported) at (?P<a>.+?) than at (?P<b>.+)"),
    ("increase", r"(?:by how much did )?(?P<field>.+?) (?:rise|increase|change) from (?P<a>.+?) to (?P<b>.+)"),
    ("decrease", r"(?:by how much did )?(?P<field>.+?) (?:fall|decrease|decline) from (?P<a>.+?) to (?P<b>.+)"),
)
ROLE_NOUNS = {"shift", "report", "group", "batch", "window", "snapshot", "run", "partition", "measurement"}


def role_intent(packet):
    query = " ".join(expression_query(packet["review_proposal"]["question"]))
    query = re.sub(r" if (?:this|the) (?:stage|mode|branch) (?:actually )?(?:return|emit|report) (?:that|the|this) field$", "", query)
    names = [fact["reference"] for fact in packet["fixture"]["facts"]] + packet["fixture"]["unavailable_fact_ids"]
    for operation, pattern in ROLE_GRAMMAR:
        match = re.fullmatch(pattern, query)
        if not match:
            continue
        field = metric(match["field"])
        if field[:1] == ("the",):
            field = field[1:]
        field_names = [name for name in names if metric(name.rsplit(".", 1)[-1]) == field
                       or metric(name.rsplit(".", 1)[-1]) + ("count",) == field]
        def role(text):
            tokens = words(text)
            if tokens[:1] == ("the",):
                tokens = tokens[1:]
            forms = {tokens}
            if tokens and tokens[-1] in ROLE_NOUNS:
                forms.add(tokens[:-1])
            found = [name for name in field_names if "." in name and words(name.rsplit(".", 1)[0]) in forms]
            return found[0] if len(found) == 1 else None
        a, b = role(match["a"]), role(match["b"])
        if not a or not b or a == b:
            continue
        if operation == "sum" and not independent_counts(packet):
            return None
        if operation in ("increase", "decrease"):
            assumptions = packet["fixture"]["assumptions"]
            if re.search(r"\breset\b", re.sub(r"\b(?:no|never|not) reset\b", "", assumptions, flags=re.I), re.I):
                return None
        if operation == "increase":
            a, b = b, a
        metric_name = metric(a.rsplit(".", 1)[-1])
        if metric_name != metric(b.rsplit(".", 1)[-1]):
            return None
        return Intent("sum" if operation == "sum" else "difference", (a, b),
                      "explicit_public_expression", (metric_name,))
    return None


def generalized_intent(packet):
    return observation_intent(packet) or explicit_intent(packet) or role_intent(packet)


@dataclass(frozen=True)
class Observation:
    name: tuple[str, ...]
    start: int
    end: int


def access_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
        return node.slice.value
    return None


def observation_names(body, function):
    """Return only explicit output identities in a straight-line declaration."""
    statements = [node for node in body if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                                                and isinstance(node.value.value, str))]
    if not statements or not isinstance(statements[-1], ast.Return) or statements[-1].value is None:
        return set()
    aliases = {}
    arguments = {arg.arg for arg in function.args.posonlyargs + function.args.args + function.args.kwonlyargs}
    for node in statements[:-1]:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, value = node.targets[0].id, node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name, value = node.target.id, node.value
        else:
            return set()
        if name in aliases or name in arguments:
            return set()
        aliases[name] = value
    # A straight-line alias can only see earlier assignments. Resolving a
    # future binding would incorrectly describe a different program state.
    seen_aliases = set()
    for name, value in aliases.items():
        if any(isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)
               and item.id in aliases and item.id not in seen_aliases for item in ast.walk(value)):
            return set()
        seen_aliases.add(name)

    def resolve(node):
        seen = set()
        while isinstance(node, ast.Name) and node.id in aliases:
            if node.id in seen:
                return None
            seen.add(node.id)
            node = aliases[node.id]
        return node

    def dynamic(node):
        node = resolve(node)
        if node is None:
            return False
        if isinstance(node, (ast.Attribute, ast.Subscript)):
            return dynamic(node.value)
        if isinstance(node, ast.Name):
            return node.id in arguments
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("len", "sum"):
            return len(node.args) == 1 and not node.keywords and dynamic(node.args[0])
        if isinstance(node, ast.GeneratorExp):
            return bool(node.generators) and all(dynamic(generator.iter) for generator in node.generators)
        return False

    def direct(node, expected):
        # A local variable's spelling cannot prove the expression assigned to
        # it. Resolve it before checking the actual access or aggregation.
        node = resolve(node)
        if node is None:
            return False
        name = access_name(node)
        if name is not None and metric(name) == expected and dynamic(node):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
            if node.func.id == "len":
                name = access_name(resolve(node.args[0]))
                return (name is not None and metric(name) in (expected, expected[:-1] if expected[-1:] == ("count",) else expected)
                        and dynamic(node))
            if node.func.id == "sum" and isinstance(node.args[0], ast.GeneratorExp):
                expression = node.args[0]
                if (len(expression.generators) != 1 or not isinstance(expression.elt, ast.Constant)
                        or type(expression.elt.value) is not int or expression.elt.value != 1):
                    return False
                generator = expression.generators[0]
                if len(generator.ifs) != 1 or not isinstance(generator.target, ast.Name):
                    return False
                predicate = generator.ifs[0]
                field = expected[:-1] if expected[-1:] == ("count",) else expected
                # A positive field predicate is the actual counted condition.
                # Refuse negation, unrelated filters or a blanket len(rows).
                return (len(field) == 2 and isinstance(predicate, ast.Attribute) and isinstance(predicate.value, ast.Name)
                        and predicate.value.id == generator.target.id and metric(predicate.attr) == field[:1]
                        and dynamic(generator.iter))
        return False

    returned = resolve(statements[-1].value)
    if returned is None:
        return set()
    if isinstance(returned, ast.Dict):
        if not all(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in returned.keys):
            return set()
        keys = [metric(key.value) for key in returned.keys]
        if len(keys) != len(set(keys)):
            return set()
        return {key for key, value in zip(keys, returned.values) if direct(value, key)}
    # The named callable is an explicit observation interface. Its returned
    # expression must actually read dynamic state or count that state.
    declared = metric(function.name)
    if direct(returned, declared):
        return {declared}
    if any(isinstance(decorator, ast.Name) and decorator.id == "property" for decorator in function.decorator_list):
        if isinstance(returned, ast.Attribute) and isinstance(returned.value, ast.Name) and returned.value.id == "self":
            return {declared}
    returned_name = access_name(returned)
    if returned_name is not None and dynamic(returned):
        return {metric(returned_name)}
    return set()


def python_observations(lines):
    try:
        module = ast.parse("\n".join(lines))
    except SyntaxError:
        return []
    functions = [node for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in module.body:
        if isinstance(node, ast.ClassDef):
            functions.extend(item for item in node.body if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)))
    found = []
    for function in functions:
        if any(not isinstance(decorator, ast.Name) or decorator.id not in ("property", "staticmethod", "classmethod")
               for decorator in function.decorator_list):
            continue
        start = min([function.lineno] + [node.lineno for node in function.decorator_list])
        for name in observation_names(function.body, function):
            found.append(Observation(name, start, function.end_lineno))
    return found


def brace_output_names(lines, bounds, parameters):
    text = "\n".join(lines[bounds[0] - 1:bounds[1]])
    match = re.fullmatch(r"\s*return\s*\{(?P<fields>[^{}]*)\}\s*;?\s*", text)
    if not match:
        return set()
    fields = [field.strip() for field in match["fields"].split(",") if field.strip()]
    result = set()
    seen = set()
    for field in fields:
        prop = re.fullmatch(r"(?:['\"](?P<quoted>\w+)['\"]|(?P<name>\w+))\s*:\s*(?P<value>\w+)", field)
        if not prop:
            return set()
        name = metric(prop["quoted"] or prop["name"])
        if name in seen:
            return set()
        seen.add(name)
        if prop["value"] in parameters:
            result.add(name)
    return result


def literal_mode(assumptions, key):
    tokens = set(words(assumptions))
    if tokens & {"unknown", "unspecified", "unestablished", "documentation", "may", "might", "possibly"}:
        return None
    assignments = re.findall(r"\b" + re.escape(key) + r"\s*=\s*['\"]?([\w-]+)", assumptions)
    if len(set(assignments)) != 1:
        return None
    for clause in re.split(r"[.;]", assumptions):
        if re.search(r"\b" + re.escape(key) + r"\s*=", clause) and set(words(clause)) & {"not", "if", "unless"}:
            return None
    return assignments[0]


def conditional_record_witness(packet, path, lines, requested):
    if not path.endswith(".ts"):
        return None
    matches = []
    for block in declarations(path, lines):
        header = lines[block.start - 1]
        params = set(re.findall(r"\b(\w+)\s*:", header.partition("(")[2].partition(")")[0]))
        branches = brace_branches(block, lines)
        if len(branches) != 1:
            continue
        branch = branches[0]
        # No executable statement around the literal condition is admitted.
        if any(line.strip() for line in lines[block.start:branch.start - 1] + lines[branch.end:block.end - 1]):
            continue
        first = brace_output_names(lines, branch.first, params)
        second = brace_output_names(lines, branch.second, params)
        supports_first = set(requested) <= first
        supports_second = set(requested) <= second
        if supports_first == supports_second:
            continue
        mode = literal_mode(packet["fixture"]["assumptions"], branch.key)
        scope = "insufficient_evidence"
        if mode is not None:
            first_active = (mode == branch.mode) != branch.negated
            scope = "in_scope" if supports_first == first_active else "unsupported_scope"
        matches.append({"kind": "structural_conditional_record", "range": [block.start, block.end],
                        "scope": scope, "condition_key": branch.key, "condition_value": branch.mode,
                        "observed_mode": mode})
    return matches[0] if len(matches) == 1 else None


def rust_derived_intent(packet, path, lines):
    if not path.endswith(".rs"):
        return None
    question = packet["review_proposal"]["question"]
    query = " ".join(expression_query(question))
    full = " ".join(words(request_text(question)))
    refs = [fact["reference"] for fact in packet["fixture"]["facts"]] + packet["fixture"]["unavailable_fact_ids"]
    matches = []
    for block in declarations(path, lines):
        code = "\n".join(lines[block.start - 1:block.end])
        method = re.fullmatch(r"\s*(?:pub\s+)?fn\s+(\w+)\s*\(\s*&self\s*\)\s*->\s*(?:u|i)\d+\s*\{\s*(?:return\s+)?self\.(\w+)\s*-\s*self\.(\w+)\s*;?\s*\}\s*", code)
        if not method:
            continue
        output, lhs, rhs = map(metric, method.groups())
        name = " ".join(output)
        pairs = [(a, b) for a in refs for b in refs if a != b and "." in a and "." in b
                 and a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0]
                 and metric(a.rsplit(".", 1)[-1]) == lhs and metric(b.rsplit(".", 1)[-1]) == rhs]
        if len(pairs) != 1:
            continue
        a, b = pairs[0]
        ctx = " ".join(words(a.rsplit(".", 1)[0]))
        escaped = re.escape(name)
        # Bind an explicitly named result or a tightly referential second
        # clause whose locator explicitly names the returned metric.
        left, right = " ".join(lhs), " ".join(rhs)
        abbreviated_left = " ".join(lhs[:-1]) if len(lhs) > 1 and lhs[-1] == rhs[-1] else left
        operands = rf"(?:{re.escape(left)}|{re.escape(abbreviated_left)}) and {re.escape(right)}"
        direct = re.fullmatch(rf"{escaped}(?: are reported)?(?: from {operands}| for (?:the )?{re.escape(ctx)})?", query)
        referential = (re.fullmatch(rf"its result for (?:the )?(?:supplied )?{re.escape(ctx)}", query)
                       and re.search(rf"\b{escaped}\b", full))
        ratio = re.search(rf"\bratio of {escaped} to {re.escape(left)}\b", full)
        if not direct and not referential and not ratio:
            continue
        op = "no_fit" if ratio else "difference"
        intent = Intent(op, None if ratio else (a, b), "explicit_source_expression", (output, lhs, rhs))
        matches.append((intent, {"kind": "structural_source_expression", "range": [block.start, block.end],
                                  "scope": "in_scope", "result_field": output, "source_operands": [lhs, rhs]}))
    return matches[0] if len(matches) == 1 else None


def generalized_source_witness(packet, path, lines, intent):
    # Preserve the independently qualified original literal branch and
    # declaration rules for the original intent forms.
    if intent.kind != "explicit_public_expression":
        previous = public_source_witness(packet, path, lines, intent)
        if previous is not None:
            if (not path.endswith(".py") or previous["kind"] != "observable_declaration"
                    or any(complement_evidence(block, intent) for block in declarations(path, lines))):
                return previous
            if intent.kind == "unsupported_ratio":
                refs = [fact["reference"] for fact in packet["fixture"]["facts"]] + packet["fixture"]["unavailable_fact_ids"]
                metrics = {metric(ref.rsplit(".", 1)[-1]) for ref in refs}
                if any(item.name in metrics and previous["range"][0] <= item.start <= item.end <= previous["range"][1]
                       for item in python_observations(lines)):
                    return previous
                return None
            if intent.kind not in ("ordered_snapshot_change", "disjoint_observation_sum"):
                return previous
    if not path.endswith(".py"):
        return conditional_record_witness(packet, path, lines, intent.observations)
    # Conditional or uncertain outputs are outside the new straight-line
    # grammar. Do not establish scope using a conditional mention of a field.
    observations = python_observations(lines)
    if intent.kind == "explicit_public_expression":
        requested = intent.observations
    elif intent.pair is not None and intent.kind in ("ordered_snapshot_change", "disjoint_observation_sum"):
        requested = tuple(dict.fromkeys(metric(ref.rsplit(".", 1)[-1]) for ref in intent.pair))
    else:
        return None
    matches = []
    for name in requested:
        candidates = [observation for observation in observations if observation.name == name]
        if len(candidates) != 1:
            return None
        matches.append(candidates[0])
    return {"kind": "explicit_structural_observation", "range": [min(item.start for item in matches),
                                                                 max(item.end for item in matches)],
            "scope": "in_scope"}


def generalized_binding(packet, path, lines):
    question = request_text(packet["review_proposal"]["question"])
    directive = r"(?:determine|compute|calculate|measure|estimate)"
    if (re.search(rf"\b{directive}\b.*?\b(?:and|then|also)\s+(?:also\s+)?{directive}\b", question, re.I)
            or len(re.findall(rf"(?:^|[.!?]\s+){directive}\b", question, re.I)) > 1):
        return None, None
    derived = rust_derived_intent(packet, path, lines)
    if derived is not None:
        return derived
    intent = generalized_intent(packet)
    return (intent, generalized_source_witness(packet, path, lines, intent)) if intent is not None else (None, None)
