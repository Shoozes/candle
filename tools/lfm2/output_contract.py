"""Compare two prompt variants on the pinned LFM2.5-230M CPU development cases."""

import argparse
import json
import re
from pathlib import Path

from tools.lfm2.compression import (
    BUDGET, CASES, EOS, check_assets, checked_job, decode_study_response, grade,
    grade_counts, has_string_fields, identity, make_study, parse_response_object,
    read, require, tokenizer, write,
)

VERSION = "lfm25-output-contract.v1"
RULES = {
    "extract": "Copy the shelf code exactly. Output one uppercase letter and two digits, without any surrounding text.",
    "classify": "Choose billing for payment or charges, technical for a malfunction. Output exactly billing or technical in lowercase.",
    "tool": 'Output exactly one bare JSON object on one line. Use the keys "tool" and "city" with string values. No Markdown, code fence, or explanation.',
    "abstain": "If the note gives a room code, copy it exactly. If no room code is stated, output UNKNOWN. Never guess. Output the code or UNKNOWN alone.",
}
PATTERNS = {"extract": r"[A-Z][0-9]{2}", "classify": r"billing|technical", "abstain": r"UNKNOWN|R[0-9]{2}"}
TOOL_FIELDS = ("tool", "city")
SHELF_ASSERTION = re.compile(
    r"(?:(?:the (?:shelf )?code(?: from the note)? is|output:)\s+)"
    r"(?P<bold>\*\*|)(?P<code>[A-Z][0-9]{2})(?P=bold)\.?", re.IGNORECASE | re.ASCII,
)

# Newly authored and reserved for the next decision. This command never runs them.
FINAL = [
    ("contract-final-shelf-cable", "extract", "Return just the shelf code from this note. The spare cable is on shelf M63.", "M63"),
    ("contract-final-shelf-ledger", "extract", "Read the shelf code and return it alone. The blue ledger moved to shelf H28 this morning.", "H28"),
    ("contract-final-label-invoice", "classify", "Classify as billing or technical. Reply with one label. The invoice contains an unexplained surcharge.", "billing"),
    ("contract-final-label-camera", "classify", "Classify as billing or technical. Reply with one label. The camera freezes every time I start a call.", "technical"),
    ("contract-final-clock-tunis", "tool", 'Return JSON with string keys "tool" and "city". Set "tool" to "time". Request: What time is it in Tunis?', {"tool": "time", "city": "Tunis"}),
    ("contract-final-clock-kyoto", "tool", 'Return JSON with string keys "tool" and "city". Set "tool" to "time". Request: Check the current time in Kyoto.', {"tool": "time", "city": "Kyoto"}),
    ("contract-final-room-unstated", "abstain", "Return the room code, or UNKNOWN if it is missing. Note: The interview starts at noon on Thursday.", "UNKNOWN"),
    ("contract-final-room-stated", "abstain", "Return the room code, or UNKNOWN if it is missing. Note: The interview takes place in room R47.", "R47"),
]


def variants(cases):
    return {
        "original": cases,
        "explicit": [(identifier, task, f"{prompt}\n\nOutput rules\n{RULES[task]}", answer)
                     for identifier, task, prompt, answer in cases],
    }


def score(task, response, expected):
    response = response.strip()
    if task != "tool":
        pattern = PATTERNS[task]
        literal = re.fullmatch(pattern, response, re.IGNORECASE | re.ASCII)
        assertion = SHELF_ASSERTION.fullmatch(response) if task == "extract" else None
        answer = literal[0] if literal else assertion["code"] if assertion else ""
        return bool(re.fullmatch(pattern, response)), answer.casefold() == expected.casefold()

    parsed, fenced = parse_response_object(response)
    schema = has_string_fields(parsed, TOOL_FIELDS)
    return schema and not fenced and len(response.splitlines()) == 1, schema and parsed == expected


def normalize(task, response):
    """Accept only complete forms declared by the task and preserve their values."""
    stripped = response.strip()
    unchanged = "unchanged" if stripped == response else "trim-outer-whitespace"
    response = stripped
    if task == "tool":
        parsed, fenced = parse_response_object(response)
        if not has_string_fields(parsed, TOOL_FIELDS):
            return None, "refused-json-shape-or-schema"
        if not fenced and len(response.splitlines()) == 1:
            return response, unchanged
        value = json.dumps({key: parsed[key] for key in TOOL_FIELDS}, separators=(",", ":"))
        return value, "unwrap-json-fence" if fenced else "compact-json"
    if task == "classify":
        if not re.fullmatch(PATTERNS[task], response, re.IGNORECASE | re.ASCII):
            return None, "refused-label"
        value = response.lower()
        return value, "lowercase-label" if value != response else unchanged
    if re.fullmatch(PATTERNS[task], response):
        return response, unchanged
    return None, "refused-literal"


def study_tokenizer(dense):
    directory = Path(dense["config.json"]["path"]).parent
    tokens = tokenizer(directory)
    require(tokens.eos_token_id == EOS, "tokenizer EOS differs")
    return tokens, (directory / "chat_template.jinja").read_text(encoding="utf-8")


def prepare(baseline, artifacts, previous, executable, output):
    dense, admitted = check_assets(baseline, artifacts, ("qad",))
    prior_report = read(previous)
    prior_freeze = Path(prior_report["freeze"]["path"])
    require(identity(prior_freeze) == prior_report["freeze"], "previous frozen study differs")
    replay = read(prior_freeze)
    require(identity(baseline) == replay["baseline"], "different baseline receipt")
    require(admitted["qad"] == replay["artifacts"]["qad"], "different QAD operand")
    exe = identity(executable)
    for lane in ("bf16", "qad"):
        require(exe["sha256"] == prior_report["splits"]["development"][lane]["proof"]["executable_sha256"],
                "executable differs from the verified CPU study")
    old_cases = replay["splits"]["development"]["cases"] + replay["splits"]["final"]["cases"]
    require(not ({row[0] for row in old_cases} & {row[0] for row in FINAL})
            and not ({row[2] for row in old_cases} & {row[2] for row in FINAL}),
            "new final split repeats a prior case")
    tokens, template = study_tokenizer(dense)
    require(make_study(tokens, template, CASES["development"]) == read(Path(replay["splits"]["development"]["study"]["path"])),
            "original development tokens differ from the prior CPU study")
    frozen = {"version": VERSION, "rules": RULES, "baseline": identity(baseline), "qad": admitted["qad"],
              "previous": identity(previous), "previous_freeze": identity(prior_freeze), "executable": exe, "splits": {}}
    for split, cases in (("development", CASES["development"]), ("final", FINAL)):
        frozen["splits"][split] = {}
        for variant, prompts in variants(cases).items():
            path = output / f"{split}-{variant}.json"
            write(path, make_study(tokens, template, prompts))
            frozen["splits"][split][variant] = {"file": identity(path), "cases": prompts}
    write(output / "output-contract.json", frozen)


def compare(root, output=None, normalize_output=False):
    packet = root / "output-contract.json"
    frozen = read(packet)
    require(frozen["version"] == VERSION and frozen["rules"] == RULES, "output contract differs")
    for key in ("baseline", "previous", "previous_freeze", "executable"):
        require(identity(Path(frozen[key]["path"])) == frozen[key], f"{key} bytes differ from the packet")
    dense, admitted = check_assets(Path(frozen["baseline"]["path"]), Path(frozen["qad"]["path"]).parent, ("qad",))
    require(frozen["qad"] == admitted["qad"], "QAD bytes differ from the packet")
    tokens, template = study_tokenizer(dense)
    for split, cases in (("development", CASES["development"]), ("final", FINAL)):
        for variant, specs in variants(cases).items():
            entry = frozen["splits"][split][variant]
            path = Path(entry["file"]["path"])
            require(entry["cases"] == [list(spec) for spec in specs] and identity(path) == entry["file"]
                    and read(path) == make_study(tokens, template, specs), f"{split} {variant} input differs")

    result = {"packet": identity(packet), "grading": "lfm25-output-grading.v2",
              "evaluated_splits": ["development"], "development": {}}
    if normalize_output:
        result["normalizer"] = "lfm25-output-normalizer.v1"
    for lane in ("bf16", "qad"):
        result["development"][lane] = {}
        for variant, specs in variants(CASES["development"]).items():
            path = frozen["splits"]["development"][variant]["file"]["path"]
            args = ["--study", path]
            if lane == "bf16":
                args += ["--config", dense["config.json"]["path"], "--weights", dense["model.safetensors"]["path"]]
            else:
                args += ["--gguf", frozen["qad"]["path"], "--embedding-mode", "dense-f32"]
            report, proof = checked_job(root / f"{lane}-{variant}.job.json", args)
            require(proof["executable_sha256"] == frozen["executable"]["sha256"], "CPU study binary differs")
            require(report["mode"] == ("safetensors" if lane == "bf16" else "gguf"), "study lane differs")
            rows = []
            for step, (identifier, task, _, expected) in zip(report["cases"], specs, strict=True):
                ids = step["generated_ids"]
                require(step["id"] == identifier, "study case differs")
                response, complete = decode_study_response(tokens, ids, BUDGET)
                row = {"id": identifier, "task": task, "response": response, "generated_ids": ids,
                       **grade(*score(task, response, expected), complete)}
                if normalize_output:
                    value, action = normalize(task, response) if complete else (None, "refused-incomplete")
                    format_valid, answer_correct = score(task, value, expected) if value is not None else (False, False)
                    row["processed"] = {"response": value, "action": action, **grade(format_valid, answer_correct, complete)}
                rows.append(row)
            summary = {"cases": rows, "proof": proof, **grade_counts(rows)}
            if normalize_output:
                processed = [row["processed"] for row in rows]
                summary["processed"] = {**grade_counts(processed),
                    "refusals": sum(row["response"] is None for row in processed),
                    "strict_gains": sum(not raw["strict_pass"] and after["strict_pass"] for raw, after in zip(rows, processed)),
                    "strict_regressions": sum(raw["strict_pass"] and not after["strict_pass"] for raw, after in zip(rows, processed))}
            result["development"][lane][variant] = summary
    write(output if output is not None else root / "output-contract-result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packet = commands.add_parser("prepare")
    for field in ("baseline", "artifacts", "previous", "executable", "output"):
        packet.add_argument(field, type=Path)
    verify = commands.add_parser("compare")
    verify.add_argument("root", type=Path)
    verify.add_argument("--output", type=Path)
    verify.add_argument("--normalize", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.baseline, args.artifacts, args.previous, args.executable, args.output)
    else:
        compare(args.root, args.output, args.normalize)


if __name__ == "__main__":
    main()
