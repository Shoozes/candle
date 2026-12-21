"""Bounded, model-free evidence for arithmetic over public named observations.

This recognizes explicit request forms and simple source declarations. Unknown
language, scope, operand identity or source evidence is deliberately unresolved.
It does not run source code or infer a value from an unavailable observation.
"""

import ast
from dataclasses import dataclass
import re


WORD_ALIASES = {
    "dirs": "folder", "directories": "folder", "directory": "folder", "folders": "folder",
    "passed": "pass", "passing": "pass", "successful": "pass", "failed": "fail", "failing": "fail",
    "failures": "fail", "rejected": "reject", "rejection": "reject", "rejections": "reject",
    "colliding": "collision", "collisions": "collision",
}
GENERIC_FIELDS = {"count", "number", "total", "error", "entry", "item", "value", "observed", "message", "runtime"}


def terms(text):
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    result = []
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if word in WORD_ALIASES:
            result.append(WORD_ALIASES[word])
        elif word.endswith(("ches", "shes", "xes", "zes")):
            result.append(word[:-2])
        elif len(word) > 3 and word.endswith("s") and not word.endswith("ss") and word not in {"minus", "plus", "status", "bias", "analysis"}:
            result.append(word[:-1])
        else:
            result.append(word)
    return tuple(result)


def contains(haystack, needle):
    return bool(needle) and any(haystack[i:i + len(needle)] == needle for i in range(len(haystack) - len(needle) + 1))


def request_text(question):
    # Exclusions are separate clauses. Their distractor names cannot select an
    # observation or operand. Unsupported phrasing remains unresolved.
    return " ".join(part for part in re.split(r"(?<=[.!?])\s+", question)
                    if not re.match(r"\s*(?:do not|don't|never|avoid)\b", part, re.I))


def quantity_text(question):
    text = request_text(question)
    directives = list(re.finditer(r"\b(?:determine|compute|calculate|choose|select|estimate|measure|what is|how many)\b", text, re.I))
    if not directives:
        return ""
    # A source locator can mention other metrics. The requested action supplies
    # the operation, rather than accidental terms in a preceding source clause.
    last = directives[-1]
    return text[last.end():]


def leaf(reference):
    return terms(reference.rsplit(".", 1)[-1])


def prefix(reference):
    return reference.rsplit(".", 1)[0] if "." in reference else ""


def disjoint_asserted(question, assumptions):
    text = request_text(question) + " " + assumptions
    text = re.sub(r"\bnon[- ]?overlapping\b", "disjoint", text, flags=re.I)
    if re.search(r"\b(?:not\s+(?:necessarily\s+)?disjoint|may\s+overlap|might\s+overlap|overlap\s+is\s+unknown|unknown\s+whether|overlapping\s+runs|overlapping\s+batches)\b", text, re.I):
        return False
    return bool(re.search(r"\b(?:disjoint|do not overlap|no overlap)\b", text, re.I))


def distinct_run_roles(a, b):
    first, second = terms(prefix(a)), terms(prefix(b))
    for ordinal_a, ordinal_b in (("first", "second"), ("one", "two"), ("a", "b")):
        if ordinal_a in first and ordinal_b in second and tuple(x for x in first if x != ordinal_a) == tuple(x for x in second if x != ordinal_b):
            return True
        if ordinal_b in first and ordinal_a in second and tuple(x for x in first if x != ordinal_b) == tuple(x for x in second if x != ordinal_a):
            return True
    return False


def quantity_matches(question, query, metric, names):
    # A metric may be named in the source-locator clause followed by a purely
    # referential quantity request. Explicit competing quantity words cannot
    # borrow authority from a uniquely shaped but unrelated pair of facts.
    signature = metric[:-1] if len(metric) > 1 and metric[-1] == "count" else metric
    if set(query) & {"and", "or", "also", "each"} or contains(query, ("as", "well", "as")):
        return False
    # The qualified single-quantity forms do not admit another named metric,
    # even when the requested operand pair itself is valid.
    for other in {leaf(name) for name in names} - {metric}:
        other_signature = other[:-1] if len(other) > 1 and other[-1] == "count" else other
        if other_signature != signature and contains(query, other_signature):
            return False
    if contains(query, signature):
        return True
    referential = {"the", "a", "an", "in", "from", "to", "by", "before", "after", "if", "possible",
                   "increase", "additional", "rise", "decrease", "reduction", "decline", "combined", "sum",
                   "total", "add", "count", "number", "of", "two", "distinct", "disjoint", "nonoverlapping",
                   "run", "snapshot", "only", "when", "their", "mode", "admit", "that", "event"}
    return set(query) <= referential and (contains(terms(request_text(question)), signature)
                                          or contains(query, ("that", "event")))


@dataclass(frozen=True)
class Intent:
    operation: str
    pair: tuple[str, str] | None
    kind: str
    observations: tuple[tuple[str, ...], ...]


def observation_intent(packet):
    fixture = packet["fixture"]
    question = packet["review_proposal"]["question"]
    query = terms(quantity_text(question))
    query_set = set(query)
    if not query:
        return None
    names = [fact["reference"] for fact in fixture["facts"]] + fixture["unavailable_fact_ids"]
    if len(names) != len(set(names)):
        return None

    if query_set & {"percentage", "ratio", "average", "divide", "division"}:
        # A ratio/percentage request cannot be satisfied by a single add/sub.
        return Intent("no_fit", None, "unsupported_ratio", tuple(leaf(name) for name in names))

    rising = bool(query_set & {"increase", "additional", "rise"})
    falling = bool(query_set & {"decrease", "reduction", "decline"})
    directional_terms = {"increase", "additional", "rise", "decrease", "reduction", "decline"}
    negated_direction = any(query[i] in ("not", "without", "except") and any(word in directional_terms for word in query[i + 1:i + 4])
                            for i in range(len(query)))
    if (rising and falling) or negated_direction:
        return None
    if rising or falling:
        pairs = [(a, b) for a in names for b in names
                 if prefix(a) == "after" and prefix(b) == "before" and leaf(a) == leaf(b)]
        if len(pairs) == 1:
            after, before = pairs[0]
            if not quantity_matches(question, query, leaf(after), names):
                return None
            if (rising and contains(query, ("before", "minus", "after"))) or (falling and contains(query, ("after", "minus", "before"))):
                return None
            return Intent("difference", (after, before) if rising else (before, after),
                          "ordered_snapshot_change", (leaf(after),))
        return None

    if "pass" in query_set and ("fail" in query_set or "total" in query_set):
        complements = [(a, b) for a in names for b in names if prefix(a) == prefix(b)
                       and leaf(a)[:1] == ("total",) and leaf(b)[:1] == ("fail",)
                       and leaf(a)[1:] == leaf(b)[1:] and len(leaf(a)) > 1]
        if len(complements) == 1:
            a, b = complements[0]
            if contains(query, leaf(a)[1:]):
                return Intent("difference", (a, b), "reported_complement", (leaf(a), leaf(b)))

    combined = bool(query_set & {"combined", "sum", "total", "add"})
    disjoint = disjoint_asserted(question, fixture["assumptions"])
    if not combined or not disjoint:
        return None
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]
             if prefix(a) and prefix(b) and prefix(a) != prefix(b) and leaf(a) == leaf(b) and distinct_run_roles(a, b)]
    if len(pairs) == 1:
        a, b = pairs[0]
        if sum(leaf(name) == leaf(a) for name in names) != 2 or not quantity_matches(question, query, leaf(a), names):
            return None
        return Intent("sum", (a, b), "disjoint_observation_sum", (leaf(a),))
    if pairs:
        return None
    named = []
    for name in names:
        signature = tuple(word for word in leaf(name) if word not in GENERIC_FIELDS)
        if len(signature) >= 2 and contains(query, signature):
            named.append(name)
    if len(named) == 2 and prefix(named[0]) == prefix(named[1]):
        return Intent("sum", tuple(named), "explicit_component_sum", tuple(leaf(name) for name in named))
    return None


@dataclass(frozen=True)
class Declaration:
    start: int
    end: int
    node: ast.AST | None


@dataclass(frozen=True)
class Branch:
    start: int
    end: int
    first: tuple[int, int]
    second: tuple[int, int]
    key: str
    mode: str
    negated: bool


def python_declarations(lines):
    try:
        module = ast.parse("\n".join(lines))
    except SyntaxError:
        return []
    return [Declaration(node.lineno, node.end_lineno, node) for node in module.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def brace_delta(line):
    line = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', line)
    line = line.split("//", 1)[0]
    return line.count("{"), line.count("}")


def brace_end(lines, start):
    depth = 0
    opened = False
    for index in range(start - 1, len(lines)):
        # Recognize standalone balanced brace declarations, ignoring quoted
        # literal values. Arbitrary macros/comments are outside this grammar.
        opens, closes = brace_delta(lines[index])
        if opens:
            opened = True
        depth += opens - closes
        if opened and depth == 0:
            return index + 1
        if depth < 0:
            return None
    return None


def declarations(path, lines):
    if path.endswith(".py"):
        return python_declarations(lines)
    if path.endswith((".ts", ".rs")):
        found = []
        for i, line in enumerate(lines, 1):
            if re.match(r"^\s*(?:export\s+|pub\s+)?(?:function|fn)\s+\w+\s*\(", line) and "{" in line:
                end = brace_end(lines, i)
                if end is not None:
                    start = i - 1 if i > 1 and re.match(r"^\s*(?:type|(?:pub\s+)?struct)\s+\w+", lines[i - 2]) else i
                    found.append(Declaration(start, end, None))
        return found
    return []


def python_branches(block):
    function = block.node
    if function is None:
        return []
    parents = {child: parent for parent in ast.walk(function) for child in ast.iter_child_nodes(parent)}
    found = []
    for node in ast.walk(function):
        if not isinstance(node, ast.If) or not node.orelse:
            continue
        parent = parents.get(node)
        nested_condition = False
        while parent is not None and parent is not function:
            if isinstance(parent, (ast.If, ast.Try, ast.Match, ast.FunctionDef, ast.AsyncFunctionDef)):
                nested_condition = True
                break
            parent = parents.get(parent)
        if nested_condition:
            continue
        test = node.test
        if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and len(test.ops) == 1
                and isinstance(test.ops[0], (ast.Eq, ast.NotEq)) and isinstance(test.comparators[0], ast.Constant)
                and isinstance(test.comparators[0].value, str)):
            continue
        name = test.left.id
        stores = [item for item in ast.walk(function) if isinstance(item, ast.Name) and item.id == name and isinstance(item.ctx, ast.Store)]
        key = name if any(arg.arg == name for arg in function.args.args) and not stores else None
        for assignment in function.body:
            if (isinstance(assignment, ast.Assign) and len(assignment.targets) == 1
                    and isinstance(assignment.targets[0], ast.Name) and assignment.targets[0].id == name
                    and len(stores) == 1 and assignment.lineno < node.lineno
                    and isinstance(assignment.value, ast.Subscript) and isinstance(assignment.value.value, ast.Name)
                    and any(arg.arg == assignment.value.value.id for arg in function.args.args)
                    and isinstance(assignment.value.slice, ast.Constant) and isinstance(assignment.value.slice.value, str)):
                key = assignment.value.slice.value
        if key is not None:
            found.append(Branch(node.lineno, node.end_lineno, (node.body[0].lineno, node.body[-1].end_lineno),
                                (node.orelse[0].lineno, node.orelse[-1].end_lineno), key,
                                test.comparators[0].value, isinstance(test.ops[0], ast.NotEq)))
    return found


def brace_branches(block, lines):
    found = []
    depth = 0
    for i in range(block.start, block.end):
        outer_depth = depth
        opens, closes = brace_delta(lines[i - 1])
        depth += opens - closes
        if outer_depth != 1:
            continue
        match = re.fullmatch(r'\s*if\s*\(?\s*(\w+)\s*(===|==|!=|!==)\s*"([\w-]+)"\s*\)?\s*\{\s*', lines[i - 1])
        if not match or not re.search(r"\b" + re.escape(match[1]) + r"\s*:", lines[block.start - 1]):
            continue
        end = brace_end(lines, i)
        if end is None or end > block.end:
            continue
        split = [j for j in range(i + 1, end) if re.fullmatch(r"\s*\}\s*else\s*\{\s*", lines[j - 1])]
        if len(split) == 1:
            middle = split[0]
            found.append(Branch(i, end, (i + 1, middle - 1), (middle + 1, end - 1), match[1], match[3], "!" in match[2]))
    return found


def quoted_phrases(lines, start, end, block):
    if block.node is not None:
        outputs = [node for node in ast.walk(block.node) if isinstance(node, (ast.Return, ast.Call, ast.Dict))]
        return [terms(item.value) for output in outputs for item in ast.walk(output)
                if isinstance(item, ast.Constant) and isinstance(item.value, str) and start <= item.lineno <= end]
    return [terms(first or second) for line in lines[start - 1:end] if not line.lstrip().startswith("//")
            for first, second in re.findall(r'"([^"\n]+)"|\'([^\'\n]+)\'', line)]


def labels_match(labels, query, concepts):
    for label in labels:
        # Literal phrase support is tied to the observation, not generic mode
        # words. Two consecutive query terms and a named fact concept must meet.
        for pair in zip(label, label[1:]):
            if set(pair) <= GENERIC_FIELDS or not contains(query, tuple(pair)):
                continue
            if any(set(pair) & (set(concept) - GENERIC_FIELDS) for concept in concepts):
                return True
        # Exact named output keys (for example a boolean dirty field) can be
        # narrower than a caller's externally aggregated counter name.
        if len(label) == 1 and label[0] not in GENERIC_FIELDS and label[0] in query:
            if any(label[0] in concept for concept in concepts):
                return True
    return False


def declared_mode(branch, packet, intent, labels):
    assumptions = packet["fixture"]["assumptions"]
    uncertain = {"unknown", "unestablished", "unspecified"}
    if set(terms(assumptions)) & uncertain or contains(terms(assumptions), ("not", "been", "established")):
        return None
    values = set()
    for clause in re.split(r"[.;]", assumptions):
        explicit = list(re.finditer(r"\b" + re.escape(branch.key) + r"\s*=\s*['\"]?([A-Za-z][\w-]*)", clause))
        prose = list(re.finditer(r"\b(?:use|uses|are|operate in|run in|runs in)\s+(?:the\s+)?([A-Za-z][\w-]*)\s+mode\b", clause, re.I))
        for match in explicit + prose:
            before = set(terms(clause[:match.start()]))
            if before & {"not", "if", "unless", "unknown", "may", "might", "either", "possibly"}:
                return None
            after = set(terms(clause[match.end():]))
            if after & {"not", "if", "unless", "documentation", "may", "might", "possibly"}:
                return None
            values.add(match[1])
    if len(values) == 1:
        value = next(iter(values))
        return None if value.casefold() in ("unknown", "unspecified", "unavailable") else value
    if values or set(terms(assumptions)) & {"unknown", "unestablished", "unspecified"}:
        return None
    # A caller can supply named observed counters scoped by their mode, even
    # without a second separate configuration setting. Explicit conditions
    # always take precedence. Ambiguous or conditional requests stay unresolved.
    if intent.pair is not None:
        prefixes = {prefix(ref).casefold() for ref in intent.pair}
        modes = {left for label in labels for left, right in zip(label, label[1:]) if right == "mode"}
        inferred = prefixes & modes
        if len(prefixes) == 1 and len(inferred) == 1 and next(iter(inferred)) in terms(request_text(packet["review_proposal"]["question"])):
            return next(iter(inferred))
    query = terms(request_text(packet["review_proposal"]["question"]))
    if intent.kind == "ordered_snapshot_change" and branch.mode.casefold() in query and not contains(query, ("only", "when")):
        observed = {name.casefold() for name in re.findall(r"\b([A-Za-z][\w-]*)\s*=\s*(?:true|false)\b", assumptions, re.I)}
        if any(len(label) == 1 and label[0] in observed and label[0] in query
               and any(label[0] in concept for concept in intent.observations) for label in labels):
            return branch.mode.casefold()
    return None


def complement_evidence(block, intent):
    if block.node is None:
        return False
    noun = next((concept[1:] for concept in intent.observations if concept[:1] in (("total",), ("pass",)) and len(concept) > 1), None)
    if noun is None:
        return False
    # Prove the actual source reports total minus failed, rather than accepting
    # an arithmetic guess from the decision model.
    for node in (item for output in python_output_nodes(block) for item in ast.walk(output)):
        if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and isinstance(node.left, ast.Call)
                and isinstance(node.left.func, ast.Name) and node.left.func.id == "len" and len(node.left.args) == 1
                and isinstance(node.left.args[0], ast.Name) and isinstance(node.right, ast.Name)
                and terms(node.left.args[0].id) == noun and terms(node.right.id) in (("fail",), ("fail",) + noun)):
            return True
    return False


def observable_terms(block, lines):
    if block.node is not None:
        outputs = [ast.unparse(node) for node in python_output_nodes(block)]
        return terms(" ".join(outputs))
    # Bounded brace declarations: literal output field names must appear in
    # the declaration body, not only in a type or a comment preceding it.
    outputs = []
    depth = 0
    for i in range(block.start, block.end):
        line = lines[i - 1]
        if depth == 1 and re.match(r"\s*return\s*\{", line):
            end = brace_end(lines, i)
            if end is not None and end < block.end:
                outputs.extend(lines[i - 1:end])
        elif depth == 1 and i > block.start and re.fullmatch(r"\s*[A-Z]\w*\s*\{\s*", line):
            end = brace_end(lines, i)
            # Bounded Rust final record expression, which is the return value.
            if end == block.end - 1:
                outputs.extend(lines[i - 1:end])
        opens, closes = brace_delta(line)
        depth += opens - closes
    return terms(" ".join(line.split("//", 1)[0] for line in outputs))


def python_output_nodes(block):
    # Only direct returned/reported observations establish an unconditional
    # declaration. Conditional output must go through the scope witness.
    return [node for node in block.node.body if isinstance(node, ast.Return) or (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name) and node.value.func.id == "print")]


def public_source_witness(packet, path, lines, intent):
    query = terms(request_text(packet["review_proposal"]["question"]))
    blocks = declarations(path, lines)
    conditional = []
    for block in blocks:
        for branch in python_branches(block) if block.node is not None else brace_branches(block, lines):
            first = quoted_phrases(lines, *branch.first, block)
            second = quoted_phrases(lines, *branch.second, block)
            first_match = labels_match(first, query, intent.observations)
            second_match = labels_match(second, query, intent.observations)
            if intent.kind == "explicit_component_sum":
                # Each named missing component must be controlled by its own
                # explicit negative guard in this bounded Python form.
                component_names = [tuple(word for word in concept if word not in GENERIC_FIELDS | {"missing"})
                                   for concept in intent.observations]
                def all_components(span):
                    conditions = [terms(line) for line in lines[span[0] - 1:span[1]] if re.match(r"\s*if\s+not\s+", line)]
                    return all(any(contains(condition, component) for condition in conditions) for component in component_names)
                first_match = all_components(branch.first)
                second_match = all_components(branch.second)
            if first_match == second_match:
                continue
            wanted = "first" if first_match else "second"
            mode = declared_mode(branch, packet, intent, first + second)
            scope = "insufficient_evidence"
            if mode is not None:
                first_active = (mode == branch.mode) != branch.negated
                scope = "in_scope" if wanted == ("first" if first_active else "second") else "unsupported_scope"
            conditional.append({"kind": "literal_conditional_observation", "range": [branch.start, branch.end],
                                "scope": scope, "condition_key": branch.key, "condition_value": branch.mode,
                                "observed_mode": mode, "requested_branch": wanted})
    if len(conditional) == 1:
        return conditional[0]
    if conditional:
        return None
    if contains(query, ("only", "when")) and "mode" in query:
        # A mode-qualified observation cannot be established by an unrelated
        # snapshot declaration when its conditional source was not recognized.
        return None

    matches = []
    for block in blocks:
        branches = python_branches(block) if block.node is not None else brace_branches(block, lines)
        if branches:
            continue
        block_terms = observable_terms(block, lines)
        if intent.kind == "reported_complement" or any(concept[:1] == ("pass",) for concept in intent.observations):
            matched = complement_evidence(block, intent)
        else:
            evidence = [contains(block_terms, concept) for concept in intent.observations if len(concept) >= 2]
            matched = bool(evidence) and (all(evidence) if intent.operation != "no_fit" else any(evidence))
        if matched:
            matches.append(block)
    if len(matches) != 1:
        return None
    block = matches[0]
    return {"kind": "observable_declaration", "range": [block.start, block.end], "scope": "in_scope"}
