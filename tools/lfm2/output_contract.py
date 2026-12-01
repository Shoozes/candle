"""Compare two prompt variants on the pinned LFM2.5-230M CPU development cases."""

import argparse
import json
import re
from pathlib import Path

from tools.lfm2.compression import (
    BUDGET, CASES, EOS, check_assets, checked_job, identity, make_study,
    no_duplicate_keys, read, require, tokenizer, write,
)

VERSION = "lfm25-output-contract.v1"
RULES = {
    "extract": "Copy the shelf code exactly. Output one uppercase letter and two digits, without any surrounding text.",
    "classify": "Choose billing for payment or charges, technical for a malfunction. Output exactly billing or technical in lowercase.",
    "tool": 'Output exactly one bare JSON object on one line. Use the keys "tool" and "city" with string values. No Markdown, code fence, or explanation.',
    "abstain": "If the note gives a room code, copy it exactly. If no room code is stated, output UNKNOWN. Never guess. Output the code or UNKNOWN alone.",
}
PATTERNS = {"extract": r"[A-Z][0-9]{2}", "classify": r"billing|technical", "abstain": r"UNKNOWN|R[0-9]{2}"}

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
        matches = re.findall(rf"\b(?:{pattern})\b", response, re.IGNORECASE | re.ASCII)
        answer_correct = {value.casefold() for value in matches} == {expected.casefold()}
        return bool(re.fullmatch(pattern, response)), answer_correct

    fenced = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", response, re.IGNORECASE | re.DOTALL)
    try:
        parsed = json.loads(fenced[1] if fenced else response, object_pairs_hook=no_duplicate_keys)
    except ValueError:
        return False, False
    if not isinstance(parsed, dict):
        return False, False
    format_valid = (fenced is None and len(response.splitlines()) == 1
                    and parsed.keys() == expected.keys() and all(isinstance(v, str) for v in parsed.values()))
    answer_correct = all(parsed.get(key) == value for key, value in expected.items())
    return format_valid, answer_correct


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


def compare(root):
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

    result = {"packet": identity(packet), "final_runs": 0, "development": {}}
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
                require(step["id"] == identifier and 0 < len(ids) <= BUDGET and EOS not in ids[:-1],
                        "study case or generated sequence differs")
                complete = ids[-1] == EOS
                require(complete or len(ids) == BUDGET, "generation lacks EOS or a budget stop")
                response = tokens.decode(ids[:-1] if complete else ids, skip_special_tokens=False)
                format_valid, answer_correct = score(task, response, expected)
                rows.append({"id": identifier, "task": task, "response": response, "generated_ids": ids,
                             "format_valid": format_valid, "answer_correct": answer_correct,
                             "truncated": not complete, "strict_pass": complete and format_valid and answer_correct})
            result["development"][lane][variant] = {"cases": rows, "proof": proof,
                **{field: sum(row[field] for row in rows) for field in
                   ("format_valid", "answer_correct", "truncated", "strict_pass")}}
    write(root / "output-contract-result.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    packet = commands.add_parser("prepare")
    for field in ("baseline", "artifacts", "previous", "executable", "output"):
        packet.add_argument(field, type=Path)
    commands.add_parser("compare").add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.baseline, args.artifacts, args.previous, args.executable, args.output)
    else:
        compare(args.root)


if __name__ == "__main__":
    main()
