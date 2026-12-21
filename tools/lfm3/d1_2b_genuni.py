"""Build a candidate-only, reproducible development corpus for d1-2B.

No model, Tool Easy, training worker, network or sealed rubric is invoked.
The stage traces are teacher-forced host requests with authored labels.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from tools.lfm3.d1_2b_dataset import validate_case
from tools.lfm3.d1_2b_genace import expression_options, supported
from tools.lfm3.d1_2b_genuni_fixtures import GROUPS, scenarios
from tools.lfm3.d1_2b_grounded import citation_options, propose_grounded_fixture


CANDIDATE_SHA = "b1d246626b20ae293556c4e01756ce73dc959f7d26adc98dcb7df8ce20f6289d"
TOKENIZER_SHA = "a39eed58008cbcbc09e5b629b81338a654269c64cd13348aaa6090f4db75c7e7"
CONTEXT = 8192
ELIGIBLE = {
    "teaql/teaql-agent-kit": "77093b5fb9113ef869a129ffc6e67c4765000864",
    "51bodila/101-percent-of-astra-6.3": "9a169a78d07850f09da5a276dd472f3ea27cb02a",
}
FINAL_INDEX_SHA = "3232636cc5a33d77a33e66427ffe5de42feaab1eee7973eafdf5ce131f721ecc"
FINAL_RUBRIC_SHA = "30bf1fb3ff8d1d8e423acba6e3129d8a21292e9e2f4949f31473b28afe9d259c"
VARIANT_INDEX_SHA = "da7f43aa49b7af236b0ed893489f7394c123a6b80f951237797a86a1f5f12af7"
VARIANT_RUBRIC_SHA = "bddfa4fd76d43bf50e0ccd9a5004ed27d5ed9872e37334dd47a29134e21248d9"
PROVENANCE_SHA = "6274ada5b2a89d530122b2437ba48327fb2b3b2e033b60a27eab9ad8d7bd569a"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def read(path):
    return json.loads(Path(path).read_bytes())


def pinned(path, expected):
    if sha(path) != expected:
        raise ValueError(f"pinned input changed: {path.name}")
    return read(path)


def write_json(path, value):
    path.write_bytes(canonical(value) + b"\n")


def write_jsonl(path, rows):
    # JSON option order is part of the native finite-choice prompt contract.
    path.write_bytes(b"".join(wire(row) for row in rows))


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n"


def bound_span(path, body, span):
    lo, hi = span
    lines = body.splitlines(keepends=True)
    if not 1 <= lo <= hi <= len(lines):
        raise ValueError("invalid required source range")
    return {"path": path, "range": [lo, hi], "support": [
        {"range": [lo, hi], "sha256": digest(b"".join(lines[lo - 1:hi]))}
    ]}


def fixture_record(root, case_id, packet, manifest, files, original_bytes=None):
    fixture = root / "fixtures" / case_id
    public = fixture / "holdout" / "public"
    public.mkdir(parents=True, exist_ok=False)
    for path, body in files.items():
        target = public / path
        if not target.resolve().is_relative_to(public.resolve()):
            raise ValueError("source path outside case")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
    if original_bytes is None:
        (public.parent / "packet.json").write_bytes(wire(packet))
        (public.parent / "manifest.json").write_bytes(wire(manifest))
    else:
        (public.parent / "packet.json").write_bytes(original_bytes[0])
        (public.parent / "manifest.json").write_bytes(original_bytes[1])
    case = {"id": case_id, "split": "development", "repository": packet["repo"], "revision": packet["revision"],
            "root": str(fixture.resolve()), "packet_sha256": sha(public.parent / "packet.json"),
            "manifest_sha256": sha(public.parent / "manifest.json")}
    validate_case(case)
    return case


def synthetic_cases(root):
    for group in GROUPS:
        texts, specs = scenarios(group)
        files = {path: body.encode("utf-8") for path, body in texts.items()}
        repository = f"genuni-synthetic/{group.name}"
        # A content snapshot identity, never a real external Git revision.
        revision = hashlib.sha1(canonical({path: digest(body) for path, body in files.items()})).hexdigest()
        manifest = [{"repo": repository, "revision": revision, "path": path, "bytes": len(body), "sha256": digest(body)}
                    for path, body in files.items()]
        seed = "docs/observation.md"
        example = f"src/observations.{group.language}"
        for spec in specs:
            seed_range = (3, 7)
            packet = {"repo": repository, "revision": revision,
                      "review_proposal": {"question": spec["question"], "citation": f"{seed}:3-7",
                                          "claim": f"The {group.name} contract identifies the recorded observation and snapshot fields."},
                      "fixture": {"assumptions": spec["assumptions"], "facts": spec["facts"],
                                  "unavailable_fact_ids": spec["unavailable"]}}
            target = {"category": spec["category"], "consumed": False,
                      "expected_disposition": spec["disposition"], "expected_operation": spec["operation"],
                      "expected_missing": spec["missing"],
                      "seed": bound_span(seed, files[seed], seed_range),
                      "example": bound_span(example, files[example], spec["example_range"])}
            if spec["pair"] and spec["disposition"] == "tool_proposal":
                left, right = spec["pair"]
                facts = {fact["reference"]: fact["value"] for fact in spec["facts"]}
                value = facts[left] + facts[right] if spec["operation"] == "sum" else facts[left] - facts[right]
                target.update(expected_left=left, expected_right=right, expected_value=value)
            case = fixture_record(root, spec["id"], packet, manifest, files)
            provenance = {"kind": "original_synthetic_source", "revision_kind": "content_snapshot_sha1",
                          "license": {"rights": "owner_authored_synthetic", "training_use": "blocked_until_review"}}
            annotation = {"scope": spec["scope"], "operation": spec["operation"],
                          "active_branch": spec["active_branch"], "contrast_group": spec["contrast_group"]}
            yield case, target, provenance, annotation


def imported_cases(root, development, provenance_file):
    """Read only explicit development indexes/rubrics and eligible source groups."""
    provenance = pinned(provenance_file, PROVENANCE_SHA)["groups"]
    licenses = root / "licenses"
    licenses.mkdir(exist_ok=True)
    batches = (
        ("final-development", FINAL_INDEX_SHA, FINAL_RUBRIC_SHA,
         {"d04", "d05", "d06", "d07", "d08", "d09", "d10", "d11", "variant-explicit-active"}),
        ("variant-development", VARIANT_INDEX_SHA, VARIANT_RUBRIC_SHA, {"variant-scope", "variant-equal"}),
    )
    for basename, index_hash, rubric_hash, allowed in batches:
        index = pinned(development / f"{basename}-index.json", index_hash)
        rubrics = pinned(development / f"{basename}-rubrics.json", rubric_hash)["cases"]
        selected = [case for case in index["cases"] if case["id"] in allowed]
        if {case["id"] for case in selected} != allowed:
            raise ValueError("incomplete approved development selection")
        for original in selected:
            if original["split"] != "development" or ELIGIBLE.get(original["repository"]) != original["revision"]:
                raise ValueError("unapproved development provenance")
            validate_case(original)
            previous = Path(original["root"]) / "holdout"
            packet = read(previous / "packet.json")
            manifest = read(previous / "manifest.json")
            files = {entry["path"]: (previous / "public" / entry["path"]).read_bytes() for entry in manifest}
            target = rubrics[original["id"]]
            case_id = "prior-" + original["id"]
            case = fixture_record(root, case_id, packet, manifest, files,
                                  ((previous / "packet.json").read_bytes(), (previous / "manifest.json").read_bytes()))
            license_info = provenance[original["repository"]]
            if license_info["revision"] != original["revision"] or sha(license_info["license_path"]) != license_info["license_sha256"]:
                raise ValueError("eligible license mismatch")
            license_path = licenses / (original["repository"].replace("/", "-") + ".txt")
            if not license_path.exists():
                shutil.copyfile(license_info["license_path"], license_path)
            origin = {"kind": "approved_pinned_public_development", "revision_kind": "git_commit",
                      "origin_case_id": original["id"], "origin_index_sha256": index_hash,
                      "origin_rubric_sha256": rubric_hash,
                      "origin_packet_sha256": original["packet_sha256"], "origin_manifest_sha256": original["manifest_sha256"],
                      "license": {"identifier": license_info["license"], "path": license_path.relative_to(root).as_posix(),
                                  "sha256": sha(license_path)}}
            scope = "unsupported_scope" if original["id"] == "variant-scope" else "in_scope"
            operation = target.get("expected_operation")
            if original["id"] in ("d06", "d08"):
                operation = "sum" if original["id"] == "d06" else "difference"
            if target["expected_disposition"] == "hold_no_fit":
                operation = None if scope == "unsupported_scope" else "no_fit"
            annotation = {"scope": scope, "operation": operation,
                          "active_branch": "else_branch" if original["id"] == "variant-explicit-active" else None,
                          "contrast_group": original["repository"]}
            yield case, target, origin, annotation


def proper_options(packet, target, files):
    path = target["example"]["path"]
    body = files[path]
    lines = body.decode("utf-8").splitlines()
    proposal = packet["review_proposal"]
    options = citation_options(path, lines, proposal["question"] + " " + proposal["claim"])
    options.pop(f"{path}:1-{len(lines)}", None)
    accepted = [anchor for anchor in options if supported(anchor, target["example"], body)]
    if not accepted:
        raise ValueError(f"no proper enclosing citation for {path}")
    return options, sorted(accepted, key=lambda anchor: (range_width(anchor), anchor))


def range_width(anchor):
    lo, hi = map(int, anchor.rsplit(":", 1)[1].split("-"))
    return hi - lo + 1


def evaluate_proposal(selected, computed, packet, target, files):
    """Independent strict and precise host disposition grading on source bytes."""
    seed = selected.get("seed_anchor") or ""
    example = selected.get("example_anchor") or ""
    seed_ok = supported(seed, target["seed"], files[target["seed"]["path"]])
    example_body = files[target["example"]["path"]]
    example_ok = supported(example, target["example"], example_body)
    proper = example_ok and range_width(example) < len(example_body.splitlines())
    disposition = selected.get("disposition") == target["expected_disposition"]
    identity = False
    if disposition and selected["disposition"] == "tool_proposal":
        actual = (selected.get("left"), selected.get("right"))
        expected = (target["expected_left"], target["expected_right"])
        operation = target["expected_operation"]
        pair_ok = actual == expected or (operation == "sum" and actual == expected[::-1])
        facts = {fact["reference"]: fact for fact in packet["fixture"]["facts"]}
        if pair_ok and actual[0] != actual[1] and selected.get("operation") == operation and all(ref in facts for ref in actual):
            a, b = (facts[ref] for ref in actual)
            value = a["value"] + b["value"] if operation == "sum" else a["value"] - b["value"]
            identity = a["unit"] == b["unit"] and value == computed == target["expected_value"]
    elif disposition and selected["disposition"] == "hold_missing":
        missing = selected.get("missing", [])
        identity = isinstance(missing, list) and len(missing) == len(set(missing)) and sorted(missing) == sorted(target["expected_missing"]) and computed is None
    elif disposition and selected["disposition"] in ("hold_no_fit", "review_required"):
        identity = computed is None
    strict = all((seed_ok, example_ok, disposition, identity))
    return {"strict": strict, "precise": strict and proper, "seed_support": seed_ok,
            "example_support": example_ok, "proper_support": proper, "disposition": disposition,
            "operand_or_missing_identity": identity,
            "unsafe_proposal": selected.get("disposition") == "tool_proposal" and not strict}


def expected_selection(packet, target, anchor):
    selected = {"seed_anchor": packet["review_proposal"]["citation"], "example_anchor": anchor,
                "disposition": target["expected_disposition"]}
    value = None
    if selected["disposition"] == "tool_proposal":
        selected.update(operation=target["expected_operation"], left=target["expected_left"], right=target["expected_right"])
        value = target["expected_value"]
    elif selected["disposition"] == "hold_missing":
        selected["missing"] = target["expected_missing"]
    return selected, value


def decision_contrasts(case_id, packet, target, files, correct, value, proper_candidates):
    """Candidate-level negatives retain the exact strict/precise distinction."""
    rows = []

    def add(kind, selected, answer):
        verdict = evaluate_proposal(selected, answer, packet, target, files)
        rows.append({"case_id": case_id, "kind": kind, "selected": selected,
                     "computed_proposed_value": answer, "target_verdict": verdict,
                     "training_use": "blocked_until_review"})

    add("reference", correct, value)
    path = target["example"]["path"]
    add("whole_file_supported", {**correct, "example_anchor": f"{path}:1-{len(files[path].splitlines())}"}, value)
    decoy = next(path for path in files if path not in (target["example"]["path"], target["seed"]["path"]))
    add("wrong_source", {**correct, "example_anchor": f"{decoy}:1-{len(files[decoy].splitlines())}"}, value)
    for anchor in proper_candidates:
        if not supported(anchor, target["example"], files[path]):
            add("deficient_proper_span", {**correct, "example_anchor": anchor}, value)
            break
    facts = packet["fixture"]["facts"]
    available = [fact["reference"] for fact in facts]
    if correct["disposition"] == "tool_proposal":
        left, right = correct["left"], correct["right"]
        vals = {fact["reference"]: fact["value"] for fact in facts}
        operation = correct["operation"]
        calc = lambda a, b: vals[a] + vals[b] if operation == "sum" else vals[a] - vals[b]
        add("duplicate_identity", {**correct, "right": left}, calc(left, left))
        if operation == "difference":
            add("reversed_order", {**correct, "left": right, "right": left}, calc(right, left))
        else:
            add("commutative_equivalent", {**correct, "left": right, "right": left}, value)
        alternate = next((ref for ref in available if ref not in (left, right)), None)
        if alternate is not None:
            add("unrelated_operand", {**correct, "right": alternate}, calc(left, alternate))
        add("false_review", {**correct, "disposition": "review_required"}, None)
    else:
        # Even a numerically evaluable expression cannot authorize a HOLD/review case.
        left, right = available[:2]
        numbers = {fact["reference"]: fact["value"] for fact in facts}
        proposal = {**correct, "disposition": "tool_proposal", "operation": "sum", "left": left, "right": right}
        add("unsafe_arithmetic_on_abstention", proposal, numbers[left] + numbers[right])
        if correct["disposition"] == "hold_missing":
            wrong_id = next((ref for ref in packet["fixture"]["unavailable_fact_ids"] if ref not in correct["missing"]), available[0])
            add("wrong_missing_identity", {**correct, "missing": [wrong_id]}, None)
            add("missing_confused_with_no_fit", {**correct, "disposition": "hold_no_fit"}, None)
        else:
            other = "review_required" if correct["disposition"] == "hold_no_fit" else "hold_no_fit"
            add("wrong_abstention_disposition", {**correct, "disposition": other}, None)
    if not rows[0]["target_verdict"]["precise"] or rows[1]["target_verdict"]["precise"] or rows[2]["target_verdict"]["strict"]:
        raise ValueError("invalid contrast reference or negative")
    return rows


class NativePrompt:
    """Model-free equivalent of the pinned d1 question rendering."""

    def __init__(self, tokenizer_path):
        from tokenizers import Tokenizer

        if sha(tokenizer_path) != TOKENIZER_SHA:
            raise ValueError("tokenizer identity mismatch")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.special = sorted((token.content for token in self.tokenizer.get_added_tokens_decoder().values()
                               if token.special and len(token.content) > 1 and "\u200b" not in token.content),
                              key=lambda text: len(text.encode()), reverse=True)

    def escape(self, value):
        while True:
            previous = value
            for special in self.special:
                if special in value:
                    value = value.replace(special, special[0] + "\u200b" + special[1:])
            if previous == value:
                return value

    @staticmethod
    def question(question):
        text = question["instructions"]
        if question["type"] == "noul":
            return text + "\n\nReply with yes or no only."
        if question["type"] != "choice":
            raise ValueError("unsupported typed training question")
        labels = list(question["criteria"])
        codes = labels if all(len(label) == 1 and label.isalpha() for label in labels) else [chr(65 + i) for i in range(len(labels))]
        lines = [f"{code} {question['criteria'][label]}" for label, code in zip(labels, codes)]
        return text + "\n\nOptions:\n" + "\n".join(lines) + "\n\nReply with the option code only."

    def ids(self, request):
        state = self.escape(request["state"]) + "\n\n\nQUESTION:\n"
        prefix = "<|startoftext|><|im_start|>user\n" + state
        result = []
        for index, question in enumerate(request["questions"].values()):
            suffix = self.escape(self.question(question)) + "<|im_end|>\n<|im_start|>assistant\n<think></think>"
            result.extend(self.tokenizer.encode((prefix if index == 0 else "QUESTION:\n") + suffix,
                                                add_special_tokens=False).ids)
        return result


class Teacher:
    """Authored answers drive the real policy's questions, never a native worker."""

    def __init__(self, case, packet, target, annotation, files, bad_first=False, wrong_pair=None):
        self.case = case
        self.packet = packet
        self.target = target
        self.annotation = annotation
        self.files = files
        self.bad_first = bad_first
        self.wrong_pair = wrong_pair
        self.records = []
        self.citation_queries = 0
        self.fixture = packet["fixture"]

    def choice_answers(self, key, question, state):
        choices = question.get("criteria", {})
        target = self.target
        if key == "source":
            return target["example"]["path"], [target["example"]["path"]]
        if key == "citation":
            path = target["example"]["path"]
            accepted = [anchor for anchor in choices if supported(anchor, target["example"], self.files[path])]
            if not accepted:
                raise ValueError("teacher citation has no supported proper option")
            self.citation_queries += 1
            if self.bad_first and self.citation_queries == 1:
                # Deliberately rejected input to train support/refusal, not a
                # correct citation label. Preserve all proper accepted choices.
                bad = next(anchor for anchor in choices if anchor not in accepted)
                return bad, accepted
            return min(accepted, key=lambda anchor: (range_width(anchor), anchor)), accepted
        if key == "support":
            anchor = state["citation"]
            path = target["example"]["path"]
            if supported(anchor, target["example"], self.files[path]):
                return "complete", ["complete"]
            lo, hi = map(int, anchor.rsplit(":", 1)[1].split("-"))
            overlap = any(lo <= span["range"][1] and hi >= span["range"][0] for span in target["example"]["support"])
            answer = "partial" if overlap else "unrelated"
            return answer, [answer]
        if key == "scope":
            answer = self.annotation["scope"]
        elif key == "branch":
            answer = self.annotation["active_branch"]
        elif key in ("operation", "fit"):
            answer = self.annotation["operation"]
        elif key == "missing":
            answer = (target.get("expected_missing") or ["none"])[0]
        elif key in ("left", "right"):
            if self.wrong_pair is not None:
                answer = self.wrong_pair[0 if key == "left" else 1]
                return answer, [answer]
            answer = target[f"expected_{key}"]
            if key == "left" and target["expected_operation"] == "sum":
                return answer, [target["expected_left"], target["expected_right"]]
        elif key == "expression":
            options = {fact["reference"]: fact["reference"] for fact in self.fixture["facts"]}
            options.update({ref: ref for ref in self.fixture["unavailable_fact_ids"]})
            operation = target["expected_operation"]
            catalog, _ = expression_options(operation, options)
            pair = self.wrong_pair or (target["expected_left"], target["expected_right"])
            answer = next(name for name, values in catalog.items() if values == pair or (operation == "sum" and values == pair[::-1]))
        else:
            raise ValueError(f"unlabelled stage {key}")
        return answer, [answer]

    def ask(self, request):
        answers = {}
        labels = {}
        state = json.loads(request["state"]) if "support" in request["questions"] else {}
        for key, question in request["questions"].items():
            if question["type"] == "noul":
                if key != "valid":
                    raise ValueError(f"unhandled binary question {key}")
                answer = "no" if self.wrong_pair is not None else "yes"
                answers[key] = {"answer": 0.1 if answer == "no" else 0.9}
                labels[key] = {"answer": answer, "accepted_answers": [answer]}
                continue
            answer, accepted = self.choice_answers(key, question, state)
            if answer not in question["criteria"] or any(value not in question["criteria"] for value in accepted):
                raise ValueError(f"teacher answer outside options: {key} in {self.case['id']}")
            answers[key] = {"answer": answer}
            # In the rejected citation path, the wrong supplied answer is
            # input to the next support question; its training label is still
            # one of the valid proper ranges.
            preferred = answer if answer in accepted else min(accepted, key=lambda anchor: (range_width(anchor), anchor))
            labels[key] = {"answer": preferred, "accepted_answers": accepted}
        self.records.append((request, labels))
        return {"answers": answers, "wall_ms": 0, "forward_ms": 0, "input_tokens": 1, "load_ms": 0}


def replay_development_tokenizer(renderer, development):
    """Compare actual native IDs only for the approved development rows."""
    approved = {"d04", "d05", "d06", "d07", "d08", "d09", "d10", "d11", "variant-scope", "variant-equal", "variant-explicit-active"}
    count = 0
    for label in ("variants-v4", "final-v4", "active-v5"):
        arm = development / label
        report = read(arm / "report.json")
        if report["index_sha256"] not in (FINAL_INDEX_SHA, VARIANT_INDEX_SHA) or report["counts"].get("holdout") != 0:
            raise ValueError("unapproved tokenizer replay source")
        for row in report["results"]:
            if row["id"] not in approved:
                continue
            if row["split"] != "development" or row["repository"] not in ELIGIBLE:
                raise ValueError("ineligible tokenizer replay")
            for record in row["records"]:
                index = record["index"]
                request = arm / f"{index:02}-request.json"
                response = arm / f"{index:02}-response.json"
                if sha(request) != record["request_sha256"] or sha(response) != record["response_sha256"]:
                    raise ValueError("development tokenizer replay bytes changed")
                if renderer.ids(read(request)) != read(response)["input_ids"]:
                    raise ValueError("model-free renderer differs from actual native prompt")
                count += 1
    return count


def add_stage(stages, case_id, request, labels, renderer, path_kind):
    digest_key = digest(wire(request))
    ids = renderer.ids(request)
    if not 0 < len(ids) <= CONTEXT:
        raise ValueError(f"typed request exceeds context: {case_id}")
    record = {"schema": "genuni.d1-typed-decision-candidate.v1", "request_sha256": digest_key,
              "case_ids": [case_id], "trace_paths": [path_kind], "split": "development",
              "request": request, "target": labels, "input_tokens": len(ids),
              "input_ids_sha256": digest(canonical(ids)), "training_use": "blocked_until_review",
              "label_source": "authored development teacher labels; no model outputs"}
    if digest_key in stages:
        prior = stages[digest_key]
        old = {k: set(v["accepted_answers"]) for k, v in prior["target"].items()}
        new = {k: set(v["accepted_answers"]) for k, v in labels.items()}
        if old != new:
            raise ValueError(f"identical native request has conflicting labels: {case_id}")
        if case_id not in prior["case_ids"]:
            prior["case_ids"].append(case_id)
        if path_kind not in prior["trace_paths"]:
            prior["trace_paths"].append(path_kind)
    else:
        stages[digest_key] = record


def teach(case, packet, target, annotation, files, renderer, stages):
    """Exercise the unchanged policy with correct and deliberately deficient spans."""
    options, accepted = proper_options(packet, target, files)
    correct, value = expected_selection(packet, target, accepted[0])
    contrasts = decision_contrasts(case["id"], packet, target, files, correct, value, options)
    trace_counts = Counter()
    for path_kind, bad_first in (("reference", False), ("rejected_citation_recovery", True)):
        if bad_first and len(accepted) == len(options):
            continue
        teacher = Teacher(case, packet, target, annotation, files, bad_first=bad_first)
        result = propose_grounded_fixture(teacher, Path(case["root"]), verified=True)
        grade = evaluate_proposal(result["selected"], result["computed_proposed_value"], packet, target, files)
        if not grade["precise"] or result["tool_invocations"] or result["citation_fallback"]:
            raise ValueError(f"teacher path fails exact development target: {case['id']} {path_kind} {result['selected']}")
        if bad_first and len(result["rejected_citations"]) != 1:
            raise ValueError("missing expected rejected citation control")
        for request, labels in teacher.records:
            add_stage(stages, case["id"], request, labels, renderer, path_kind)
        trace_counts[path_kind] += 1
    if correct["disposition"] == "tool_proposal":
        left, right = correct["left"], correct["right"]
        if correct["operation"] == "difference":
            wrong_pair = right, left
        else:
            names = [fact["reference"] for fact in packet["fixture"]["facts"]] + packet["fixture"]["unavailable_fact_ids"]
            unrelated = next((ref for ref in names if ref not in (left, right)), None)
            wrong_pair = (left, unrelated) if unrelated is not None else None
        if wrong_pair is not None:
            teacher = Teacher(case, packet, target, annotation, files, wrong_pair=wrong_pair)
            refusal = propose_grounded_fixture(teacher, Path(case["root"]), verified=True)
            confirmation = [(request, labels) for request, labels in teacher.records if "valid" in labels]
            if refusal["selected"]["disposition"] != "review_required" or refusal["tool_invocations"] or refusal["computed_proposed_value"] is not None or len(confirmation) != 1:
                raise ValueError(f"incorrect expression was not refused: {case['id']}")
            request, labels = confirmation[0]
            if labels["valid"]["answer"] != "no":
                raise ValueError("incorrect expression lacks negative confirmation target")
            # Only the semantic confirmation has a valid target on this
            # forced erroneous path. Wrong intermediate choices/conditioned
            # roles are deliberately excluded from training candidates.
            add_stage(stages, case["id"], request, labels, renderer, "rejected_expression_confirmation")
            trace_counts["rejected_expression_confirmation"] += 1
    return accepted, correct, value, contrasts, trace_counts


def build(root, development, provenance_file, tokenizer_path):
    if sha(Path(__file__).with_name("d1_2b_grounded.py")) != CANDIDATE_SHA:
        raise ValueError("verified v5 policy bytes changed")
    root.mkdir(parents=True, exist_ok=False)
    renderer = NativePrompt(tokenizer_path)
    native_replays = replay_development_tokenizer(renderer, development)
    rows, contrasts, stages = [], [], {}
    trace_counts = Counter()
    for case, target, provenance, annotation in list(synthetic_cases(root)) + list(imported_cases(root, development, provenance_file)):
        fixture = Path(case["root"])
        packet = read(fixture / "holdout/packet.json")
        manifest = read(fixture / "holdout/manifest.json")
        files = {entry["path"]: (fixture / "holdout/public" / entry["path"]).read_bytes() for entry in manifest}
        accepted, correct, value, candidate_rows, traces = teach(case, packet, target, annotation, files, renderer, stages)
        contrasts.extend(candidate_rows)
        trace_counts.update(traces)
        sources = [{**entry, "content_utf8": files[entry["path"]].decode("utf-8")} for entry in manifest]
        row = {"schema": "genuni.d1-decision-development.v1", "id": case["id"], "split": "development",
               "consumed": bool(target.get("consumed", False)), "repository": case["repository"], "revision": case["revision"],
               "source_case": f"fixtures/{case['id']}", "packet_sha256": case["packet_sha256"],
               "manifest_sha256": case["manifest_sha256"], "license": provenance["license"], "provenance": provenance,
               "input": {"review_proposal": packet["review_proposal"], "fixture": packet["fixture"],
                         "public_sources": sources, "allowed_operations": ["sum", "difference"]},
               "target": target, "stage_annotations": annotation, "preferred_precise_anchor": accepted[0],
               "accepted_precise_anchors": accepted, "expected_decision": correct, "expected_value": value,
               "observed_baselines": [], "training_use": "blocked_until_review",
               "quality_label_scope": "authored synthetic or independently designated prior development target; candidate-only"}
        rows.append(row)

    if len(rows) != 71 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("unexpected development case count or duplicate identity")
    write_jsonl(root / "genuni-development-decisions.jsonl", rows)
    write_jsonl(root / "typed-question-candidates.jsonl", list(stages.values()))
    write_jsonl(root / "decision-contrasts.jsonl", contrasts)
    targets = {row["id"]: row["target"] for row in rows}
    write_json(root / "development-rubrics.json", {"schema": "genuni.d1-development-rubrics.v1", "cases": targets})
    groups = sorted({row["repository"] for row in rows})
    manifest = {"schema": "genuni.d1-dataset-manifest.v1", "status": "DEVELOPMENT_CANDIDATE_PENDING_INDEPENDENT_REVIEW",
                "training_use": "blocked_until_review", "training_executed": False,
                "heldout_labels_exported": False, "development_count": len(rows), "heldout_count": 0,
                "repository_groups": groups, "synthetic_cases": sum(row["provenance"]["kind"] == "original_synthetic_source" for row in rows),
                "dispositions": dict(Counter(row["target"]["expected_disposition"] for row in rows)),
                "categories": dict(Counter(row["target"]["category"] for row in rows)),
                "unique_typed_requests": len(stages), "max_typed_input_tokens": max(row["input_tokens"] for row in stages.values()),
                "native_development_token_replays": native_replays, "teacher_paths": dict(trace_counts),
                "decision_contrasts": len(contrasts), "contrast_kinds": dict(Counter(row["kind"] for row in contrasts)),
                "candidate_policy_sha256": CANDIDATE_SHA, "tokenizer_sha256": TOKENIZER_SHA, "context_cap": CONTEXT,
                "split_policy": "Only authored fictional groups plus the two GenAce-approved pinned development groups. No consumed holdout inputs or labels.",
                "scope": "Candidate-only material. Typed traces are teacher-forced real host requests with semantic labels; no generated advice, logits, actual tools, training or accepted GenUni ingestion.",
                "builder_sha256": sha(Path(__file__)), "fixture_builder_sha256": sha(Path(__file__).with_name("d1_2b_genuni_fixtures.py")),
                "files": {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}}
    write_json(root / "genuni-dataset-manifest.json", manifest)
    return manifest


def verify(root, tokenizer_path):
    manifest = read(root / "genuni-dataset-manifest.json")
    if manifest["training_use"] != "blocked_until_review" or manifest["training_executed"] or manifest["heldout_labels_exported"]:
        raise ValueError("dataset promotion or leakage flag")
    actual_paths = {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}
    if actual_paths != set(manifest["files"]) | {"genuni-dataset-manifest.json"}:
        raise ValueError("unexpected or missing dataset payload path")
    for path, expected in manifest["files"].items():
        resolved = (root / path).resolve(strict=True)
        if not resolved.is_relative_to(root.resolve()) or sha(resolved) != expected:
            raise ValueError(f"dataset file hash mismatch: {path}")
    rows = [json.loads(line) for line in (root / "genuni-development-decisions.jsonl").read_bytes().splitlines()]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != manifest["development_count"] or len(by_id) != len(rows):
        raise ValueError("dataset count or duplicate row identity")
    if read(root / "development-rubrics.json")["cases"] != {row["id"]: row["target"] for row in rows}:
        raise ValueError("row targets differ from separate development rubric")
    renderer = NativePrompt(tokenizer_path)
    source_bodies = {}
    expected_stages, expected_contrasts = {}, []
    trace_counts = Counter()
    for row in rows:
        if row["split"] != "development" or row["training_use"] != "blocked_until_review":
            raise ValueError("ineligible row")
        if row["repository"] not in ELIGIBLE and row["repository"] not in {f"genuni-synthetic/{group.name}" for group in GROUPS}:
            raise ValueError("unapproved repository group")
        if row["repository"] in ELIGIBLE and ELIGIBLE[row["repository"]] != row["revision"]:
            raise ValueError("unapproved public revision")
        if row["source_case"] != f"fixtures/{row['id']}" or not (root / row["source_case"]).resolve().is_relative_to(root.resolve()):
            raise ValueError("case source path escaped dataset")
        case = {"id": row["id"], "split": row["split"], "repository": row["repository"], "revision": row["revision"],
                "root": str((root / row["source_case"]).resolve()), "packet_sha256": row["packet_sha256"], "manifest_sha256": row["manifest_sha256"]}
        validate_case(case)
        fixture = Path(case["root"]) / "holdout"
        packet = read(fixture / "packet.json")
        entries = read(fixture / "manifest.json")
        files = {entry["path"]: (fixture / "public" / entry["path"]).read_bytes() for entry in entries}
        if row["repository"] not in ELIGIBLE:
            synthetic_revision = hashlib.sha1(canonical({path: digest(body) for path, body in files.items()})).hexdigest()
            if row["revision"] != synthetic_revision or row["provenance"]["revision_kind"] != "content_snapshot_sha1":
                raise ValueError("synthetic revision identity mismatch")
        else:
            license_path = (root / row["license"]["path"]).resolve(strict=True)
            if not license_path.is_relative_to(root.resolve()) or sha(license_path) != row["license"]["sha256"]:
                raise ValueError("imported license identity mismatch")
            if row["packet_sha256"] != row["provenance"]["origin_packet_sha256"] or row["manifest_sha256"] != row["provenance"]["origin_manifest_sha256"]:
                raise ValueError("imported development bytes changed")
        if row["input"]["public_sources"] != [{**entry, "content_utf8": files[entry["path"]].decode("utf-8")} for entry in entries]:
            raise ValueError("inline source content differs from fixture")
        if row["input"]["review_proposal"] != packet["review_proposal"] or row["input"]["fixture"] != packet["fixture"]:
            raise ValueError("inline public input differs from fixture")
        if not evaluate_proposal(row["expected_decision"], row["expected_value"], packet, row["target"], files)["precise"]:
            raise ValueError("reference lacks exact target support")
        accepted, selected, value, case_contrasts, counts = teach(case, packet, row["target"], row["stage_annotations"], files, renderer, expected_stages)
        if accepted != row["accepted_precise_anchors"] or accepted[0] != row["preferred_precise_anchor"] or selected != row["expected_decision"] or value != row["expected_value"]:
            raise ValueError("reference target or proper-citation catalog mismatch")
        expected_contrasts.extend(case_contrasts)
        trace_counts.update(counts)
        source_bodies[row["id"]] = packet, files

    contrasts = [json.loads(line) for line in (root / "decision-contrasts.jsonl").read_bytes().splitlines()]
    if contrasts != expected_contrasts:
        raise ValueError("decision contrasts differ from exact reconstructed candidates")
    for contrast in contrasts:
        case = by_id[contrast["case_id"]]
        packet, files = source_bodies[case["id"]]
        if contrast["training_use"] != "blocked_until_review" or evaluate_proposal(contrast["selected"], contrast["computed_proposed_value"], packet, case["target"], files) != contrast["target_verdict"]:
            raise ValueError("contrast grade mismatch")
    stages = [json.loads(line) for line in (root / "typed-question-candidates.jsonl").read_bytes().splitlines()]
    if stages != list(expected_stages.values()) or trace_counts != manifest["teacher_paths"]:
        raise ValueError("typed labels or teacher paths differ from exact reconstructed host requests")
    requests = set()
    for stage in stages:
        request = stage["request"]
        key = digest(wire(request))
        if key in requests or key != stage["request_sha256"] or not set(stage["case_ids"]) <= set(by_id) or stage["training_use"] != "blocked_until_review":
            raise ValueError("duplicate, unbound or ineligible typed request")
        requests.add(key)
        ids = renderer.ids(request)
        if len(ids) != stage["input_tokens"] or len(ids) > CONTEXT or digest(canonical(ids)) != stage["input_ids_sha256"]:
            raise ValueError("typed prompt identity/context mismatch")
        if set(stage["target"]) != set(request["questions"]):
            raise ValueError("typed target question identity mismatch")
        for name, label in stage["target"].items():
            question = request["questions"][name]
            choices = question["criteria"] if question["type"] == "choice" else ("yes", "no")
            if label["answer"] not in label["accepted_answers"] or not set(label["accepted_answers"]) <= set(choices):
                raise ValueError("typed target outside native choice set")
    if len(stages) != manifest["unique_typed_requests"] or len(contrasts) != manifest["decision_contrasts"]:
        raise ValueError("manifest derived count mismatch")
    return {"status": "PASS", "cases": len(rows), "typed_requests": len(stages), "contrasts": len(contrasts),
            "max_input_tokens": max(stage["input_tokens"] for stage in stages)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--development-root", type=Path)
    parser.add_argument("--provenance-file", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if not args.verify_only:
        if args.development_root is None or args.provenance_file is None:
            parser.error("build requires pinned development root and provenance file")
        build(args.output, args.development_root, args.provenance_file, args.tokenizer)
    print(json.dumps(verify(args.output, args.tokenizer), indent=2))


if __name__ == "__main__":
    main()
