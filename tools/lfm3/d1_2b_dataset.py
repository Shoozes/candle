"""Blind, hash-bound replay of the frozen d1 staged policy on a public split."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import time

from tools.lfm3.d1_2b_genace import Worker, load, propose_fixture, sha


SCHEMA = "candle.d1-decision-dataset.v1"


def pinned_file(path, expected):
    if sha(path) != expected:
        raise ValueError(f"hash mismatch: {path}")


def validate_case(case):
    root = Path(case["root"])
    if not root.is_absolute():
        raise ValueError("fixture root must be absolute")
    holdout = root / "holdout"
    public = (holdout / "public").resolve(strict=True)
    packet_path, manifest_path = holdout / "packet.json", holdout / "manifest.json"
    pinned_file(packet_path, case["packet_sha256"])
    pinned_file(manifest_path, case["manifest_sha256"])
    packet, manifest = load(packet_path), load(manifest_path)
    revision = case["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("case must identify a full Git revision")
    if packet["repo"].casefold() != case["repository"].casefold() or packet["revision"] != revision:
        raise ValueError("packet repository/revision mismatch")
    paths = set()
    for entry in manifest:
        name = entry["path"]
        path = (public / name).resolve(strict=True)
        if not path.is_relative_to(public) or Path(name).is_absolute() or name in paths:
            raise ValueError(f"invalid or repeated source path: {name}")
        if entry["revision"] != revision or entry.get("repo", case["repository"]).casefold() != case["repository"].casefold():
            raise ValueError(f"unbound source revision: {name}")
        body = path.read_bytes()
        if len(body) != entry["bytes"] or hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise ValueError(f"source bytes mismatch: {name}")
        if "git_blob_sha1" in entry:
            blob = hashlib.sha1(f"blob {len(body)}\0".encode() + body).hexdigest()
            if blob != entry["git_blob_sha1"]:
                raise ValueError(f"Git blob mismatch: {name}")
        body.decode("utf-8")
        paths.add(name)
    proposed = packet["review_proposal"]
    seed = proposed["citation"].rsplit(":", 1)[0]
    if seed not in paths or not 3 <= len(paths) <= 27:
        raise ValueError("fixture requires a seed and 2–26 separate source candidates")
    if set(proposed) != {"question", "citation", "claim"}:
        raise ValueError("unexpected proposal fields in public packet")
    fixture = packet["fixture"]
    if set(fixture) != {"assumptions", "facts", "unavailable_fact_ids"}:
        raise ValueError("unexpected public fixture fields")
    facts = fixture["facts"]
    missing = fixture["unavailable_fact_ids"]
    if any(set(fact) != {"reference", "value", "unit"} or type(fact["value"]) is not int for fact in facts):
        raise ValueError("facts require named signed integers with units")
    ids = [fact["reference"] for fact in facts] + missing
    if not 2 <= len(ids) <= 5 or len(set(ids)) != len(ids) or any(not isinstance(ref, str) or not ref for ref in ids):
        raise ValueError("fixture requires 2–5 distinct available or unavailable fact identities")
    return root


def validate_split(cases, split="all"):
    ids, roots = set(), set()
    groups = {"development": set(), "holdout": set()}
    counts = {split: 0 for split in groups}
    for case in cases:
        if set(case) != {"id", "split", "repository", "revision", "root", "packet_sha256", "manifest_sha256"}:
            raise ValueError("public index case contains unexpected fields")
        case_id = case["id"]
        root = Path(case["root"]).resolve()
        case_split = case["split"]
        if not isinstance(case_id, str) or not case_id or case_id in ids or root in roots or case_split not in groups:
            raise ValueError("duplicate or invalid case identity/split")
        ids.add(case_id)
        roots.add(root)
        groups[case_split].add(case["repository"].casefold())
        counts[case_split] += 1
    development_valid = 8 <= counts["development"] <= 12 if split in ("all", "development") else counts["development"] == 0
    holdout_valid = counts["holdout"] == 24 if split in ("all", "holdout") else counts["holdout"] == 0
    if split not in ("all", "development", "holdout") or not development_valid or not holdout_valid:
        raise ValueError(f"expected 8–12 development and 24 holdout cases, got {counts}")
    if groups["development"] & groups["holdout"]:
        raise ValueError("repository group crosses development/holdout boundary")
    return counts


def validate_index(index, digest, split="all"):
    pinned_file(index, digest)
    dataset = load(index)
    if dataset["schema"] != SCHEMA or set(dataset) != {"schema", "cases"}:
        raise ValueError("unexpected public dataset schema")
    cases = dataset["cases"]
    counts = validate_split(cases, split)
    for case in cases:
        validate_case(case)
    return cases, counts


class BlindWorker(Worker):
    def __init__(self, args, output):
        self.precision = "bf16" if args.bf16 else "f32"
        super().__init__(args, output)

    def ask(self, request):
        response = super().ask(request)
        if (response.get("precision") != self.precision or response.get("reset_verified") is not True
                or response.get("language_forwards") != 2):
            raise ValueError("native precision or independent reset witness mismatch")
        return response


def run(args, cases, counts):
    pinned_file(args.exe, args.exe_sha256)
    worker = BlindWorker(args, args.output)
    results = []
    try:
        for case in cases:
            root = validate_case(case)
            start = worker.index
            before = time.perf_counter()
            if args.policy in ("grounded-guarded", "grounded-guarded-generalized"):
                from tools.lfm3.d1_2b_guarded import propose_guarded_fixture
                proposal = propose_guarded_fixture(worker, root, generalized=args.policy == "grounded-guarded-generalized")
            elif args.policy in ("grounded", "grounded-verified"):
                from tools.lfm3.d1_2b_grounded import propose_grounded_fixture
                proposal = propose_grounded_fixture(worker, root, verified=args.policy == "grounded-verified")
            else:
                proposal = propose_fixture(worker, root, "staged")
            records = [{"index": i, "request_sha256": sha(args.output / f"{i:02}-request.json"),
                        "response_sha256": sha(args.output / f"{i:02}-response.json")}
                       for i in range(start, worker.index)]
            results.append({"id": case["id"], "split": case["split"], "repository": case["repository"],
                            "revision": case["revision"], **proposal, "records": records,
                            "wall_ms": (time.perf_counter() - before) * 1000})
            print(json.dumps({"id": case["id"], "precision": worker.precision, "completed": len(results),
                              "total": len(cases), "requests": worker.index}), flush=True)
    finally:
        cleanup = worker.close()
        (args.output / "cleanup.json").write_text(json.dumps(cleanup, indent=2) + "\n", encoding="utf-8")
    if cleanup["exit"] != 0 or len(results) != len(cases):
        raise RuntimeError("native worker did not finish all frozen cases cleanly")
    pinned_file(args.exe, args.exe_sha256)
    validate_index(args.index, args.index_sha256, args.split)
    report = {"status": "COMPLETE_UNGRADED", "schema": SCHEMA, "index_sha256": args.index_sha256,
              "binary_sha256": args.exe_sha256, "results": results, "counts": counts,
              "precision": worker.precision, "policy": args.policy, "cleanup": cleanup,
              "tool_invocations": 0, "reset_verified": True}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--split", choices=("all", "development", "holdout"), default="all")
    parser.add_argument("--policy", choices=("staged", "grounded", "grounded-verified", "grounded-guarded", "grounded-guarded-generalized"), default="staged")
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--exe-sha256")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--context", type=int, default=6144)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()
    cases, counts = validate_index(args.index, args.index_sha256, args.split)
    if args.validate_only:
        print(json.dumps({"status": "PASS", "counts": counts, "index_sha256": args.index_sha256}))
        return
    if not all((args.exe, args.exe_sha256, args.model_dir, args.output)):
        parser.error("run requires executable identity, model directory and fresh output directory")
    args.verify_reset = True
    run(args, cases, counts)


if __name__ == "__main__":
    main()
