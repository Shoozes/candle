"""Freeze and measure the CPU text quality of the retained LFM3 layer 0 w3 pilot."""

import argparse
from collections import Counter
from itertools import takewhile
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

from .compare_probes import read_object
from .ffn_q4_compare import CHECKPOINT, NoRedirect
from .ffn_sensitivity import CONFIG_SHA, TOKENIZER_SHA, WEIGHTS, load_model, projection_artifact
from .reference_probe import verify_inputs
from .ternary.contract import identity, write_json

LAYER = "model.layers.0.feed_forward.w3"
PACKED = {"bytes": 3440640, "sha256": "fcd3bcc537afc496a5eb053c600caa6f28a407834fca1d2ab5058411f8e726f3"}
TEMPLATE_SHA = "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
TOKENIZER_CONFIG_SHA = "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457"
INPUT_SCHEMA = "candle.lfm3.ffn-chat-cases.v1"
LOCK_SCHEMA = "candle.lfm3.ffn-chat-inputs.v1"
REPORT_SCHEMA = "candle.lfm3.ffn-chat-report.v1"
FAMILIES = ("abstention", "parsing", "tool-arguments", "tool-result")
CONTEXT = 256
LIMIT = 48
EOS = 124900


def require_sha(path, digest):
    if identity(path)["sha256"] != digest:
        raise ValueError(f"pinned input changed: {path}")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def schema(value):
    if isinstance(value, dict):
        return {key: schema(item) for key, item in value.items()}
    if isinstance(value, list):
        return [schema(item) for item in value]
    return type(value).__name__


def freeze(args):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template

    require_sha(args.tokenizer, TOKENIZER_SHA)
    require_sha(args.template, TEMPLATE_SHA)
    require_sha(args.tokenizer_config, TOKENIZER_CONFIG_SHA)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    template = args.template.read_text(encoding="utf-8")
    config, _ = read_object(args.tokenizer_config)
    if tokenizer.token_to_id(config["eos_token"]) != EOS:
        raise ValueError("chat stop token does not match the official generation config")
    raw, _ = read_object(args.cases)
    if raw["schema"] != INPUT_SCHEMA:
        raise ValueError("unrecognized chat quality case schema")
    result = {"schema": LOCK_SCHEMA, "cases": identity(args.cases), "tokenizer": identity(args.tokenizer),
              "template": identity(args.template), "tokenizer_config": identity(args.tokenizer_config),
              "eos_token": EOS, "generation_limit": LIMIT}
    seen_ids, seen_prompts = set(), set()
    for split, count in (("development", 2), ("held_out", 6)):
        if Counter(row["family"] for row in raw[split]) != {name: count for name in FAMILIES}:
            raise ValueError(f"{split} family coverage changed")
        result[split] = []
        for case in raw[split]:
            name, prompt = case["id"], case["prompt"]
            if not name or not prompt or name in seen_ids or prompt in seen_prompts:
                raise ValueError(f"missing or repeated case: {name}")
            seen_ids.add(name)
            seen_prompts.add(prompt)
            expected, alternative = case["expected"], case["alternative"]
            if not expected or not isinstance(expected, dict) or expected == alternative:
                raise ValueError(f"expected distinct JSON objects: {name}")
            if set(expected) != set(alternative):
                raise ValueError(f"answer and alternative require the same keys: {name}")
            rendered, _ = render_jinja_template(
                conversations=[[{"role": "user", "content": prompt}]],
                chat_template=template, bos_token=config["bos_token"], eos_token=config["eos_token"],
                add_generation_prompt=True, enable_thinking=False,
            )
            text = rendered[0]
            ids = tokenizer.encode(text, add_special_tokens=False).ids
            branches = [tokenizer.encode(text + compact(value), add_special_tokens=False).ids
                        for value in (expected, alternative)]
            if any(branch[:len(ids)] != ids for branch in branches) or len(ids) + LIMIT > CONTEXT:
                raise ValueError(f"prompt token boundary or context differs: {name}")
            boundary = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(*branches)))
            if boundary == min(map(len, branches)):
                raise ValueError(f"alternatives have no discriminating token: {name}")
            result[split].append({"id": name, "family": case["family"], "rendered": text, "ids": ids,
                                  "expected": expected, "prefix": branches[0][len(ids):boundary],
                                  "answer_ids": branches[0][len(ids):],
                                  "choice_ids": [branch[boundary] for branch in branches]})
    return result


def pairs_as_object(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate JSON key")
    return value


def finite_constant(value):
    raise ValueError(f"unexpected JSON constant: {value}")


def outcome(case, text, stopped):
    if not stopped:
        return "truncated"
    try:
        value = json.loads(text, object_pairs_hook=pairs_as_object, parse_constant=finite_constant)
    except ValueError:
        return "malformed"
    if schema(value) != schema(case["expected"]):
        return "schema_mismatch"
    return "exact" if value == case["expected"] else "wrong_value"


def grade(case, logits, tokens, stopped, tokenizer):
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    margin = logits[0] - logits[1]
    if not math.isfinite(margin):
        raise ValueError(f"nonfinite choice score: {case['id']}")
    return {"id": case["id"], "family": case["family"], "tokens": tokens, "text": text,
            "outcome": outcome(case, text, stopped), "ended_on_eos": stopped, "margin": margin,
            "choice_nll": max(0, -margin) + math.log1p(math.exp(-abs(margin)))}


def checked_lock(args):
    lock, _ = read_object(args.lock)
    require_sha(args.tokenizer, TOKENIZER_SHA)
    if lock["schema"] != LOCK_SCHEMA or lock["tokenizer"] != identity(args.tokenizer):
        raise ValueError("chat input lock or tokenizer differs")
    return lock


def generate_reference(torch, model, ids):
    def forward(ids, cache=None):
        return model(input_ids=torch.tensor([ids]), use_cache=True, past_key_values=cache, logits_to_keep=1)

    step = forward(ids)
    generated = []
    for i in range(LIMIT):
        token = step.logits[0, -1].argmax().item()
        if token == EOS:
            return generated, True
        generated.append(token)
        if i + 1 < LIMIT:
            step = forward([token], step.past_key_values)
    return generated, False


def measure_reference(torch, model, case, tokenizer):
    ids = case["ids"]
    choice = model(input_ids=torch.tensor([ids + case["prefix"]]), use_cache=True, logits_to_keep=1)
    scores = choice.logits[0, -1, case["choice_ids"]].tolist()
    del choice
    generated, stopped = generate_reference(torch, model, ids)
    return grade(case, scores, generated, stopped, tokenizer)


def reference(args):
    import numpy as np
    import torch
    from tokenizers import Tokenizer

    required = [args.lock, args.config, args.weights, args.tokenizer, args.packed, Path(sys.executable),
                Path(__file__), args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    verify_inputs(args.bindings, required)
    require_sha(args.config, CONFIG_SHA)
    if identity(args.weights) != WEIGHTS or identity(args.packed) != PACKED:
        raise ValueError("teacher checkpoint or retained w3 payload differs")
    lock = checked_lock(args)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    torch.set_num_threads(6)

    with torch.inference_mode():
        model = load_model(torch, args, torch.device("cpu"))
        print(f"Scoring {args.split} BF16 teacher", file=sys.stderr, flush=True)
        teacher = [measure_reference(torch, model, case, tokenizer) for case in lock[args.split]]
        module = model.get_submodule(LAYER)
        if tuple(module.weight.shape) != (7680, 2048):
            raise ValueError("retained projection shape differs")
        projection_artifact(torch, np, module, None, args.packed, compress=False)
        print(f"Scoring {args.split} layer 0 w3", file=sys.stderr, flush=True)
        candidate = [measure_reference(torch, model, case, tokenizer) for case in lock[args.split]]
    return {"schema": REPORT_SCHEMA, "split": args.split, "input_lock": identity(args.lock),
            "weights": WEIGHTS, "candidate_payload": PACKED, "teacher": teacher, "candidate": candidate}


def q4_choices(completion, ids, choice_ids, vocab_size):
    """Return Q4 log probabilities for the locked choice tokens."""
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise ValueError("Q4 vocabulary size must be positive")
    sizes = []
    for size in (128, 2048, 16384, vocab_size):
        size = min(size, vocab_size)
        if size not in sizes:
            sizes.append(size)
    for size in sizes:
        result = completion(ids, 1, size)
        if result["truncated"] or result["tokens_evaluated"] != len(ids):
            raise ValueError("Q4 changed or truncated the bound token sequence")
        probabilities = result["completion_probabilities"]
        if len(probabilities) != 1:
            raise ValueError("Q4 returned an unexpected probability row count")
        items = probabilities[0]["top_logprobs"]
        scores = {item["id"]: item["logprob"] for item in items}
        if all(choice in scores for choice in choice_ids):
            return [scores[choice] for choice in choice_ids]
    raise ValueError("Q4 omitted a choice token")


def q4_generation(completion, ids, case, tokenizer):
    """Generate and validate one bounded Q4 answer using existing checks."""
    result = completion(ids, LIMIT)
    generated = result["tokens"]
    stopped = result["stop_type"] == "eos"
    if generated and generated[-1] == EOS:
        generated = generated[:-1]
    if result["stop_type"] not in ("eos", "limit") or len(generated) > LIMIT:
        raise ValueError(f"unknown Q4 stop: {case['id']}")
    if tokenizer.decode(generated, skip_special_tokens=False) != result["content"]:
        raise ValueError(f"Q4 returned different token IDs and text: {case['id']}")
    return generated, stopped


def q4(args, *, cases=None, measure_case=None):
    from tokenizers import Tokenizer

    if identity(args.model) != CHECKPOINT:
        raise ValueError("official Q4 checkpoint differs")
    lock = checked_lock(args)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    def request(route, payload=None, timeout=30):
        data = None if payload is None else compact(payload).encode("utf-8")
        req = Request(f"http://127.0.0.1:{port}{route}", data=data, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            body = response.read(24_000_001)
        if len(body) > 24_000_000:
            raise ValueError("Q4 loopback response exceeds limit")
        return json.loads(body)

    def completion(ids, count, probs=0):
        result = request("/completion", {"prompt": ids, "n_predict": count, "n_probs": probs,
                         "cache_prompt": False, "temperature": -1, "post_sampling_probs": False,
                         "return_tokens": True, "stream": False})
        if result["truncated"] or result["tokens_evaluated"] != len(ids):
            raise ValueError("Q4 changed or truncated the bound token sequence")
        return result

    def measure(case):
        q4_ids = request("/tokenize", {"content": case["rendered"], "add_special": False,
                                       "parse_special": True})["tokens"]
        if q4_ids != case["ids"]:
            raise ValueError(f"Q4 tokenizer produced different chat IDs: {case['id']}")
        if measure_case is not None:
            return measure_case(case, completion, tokenizer)
        try:
            scores = q4_choices(completion, q4_ids + case["prefix"], case["choice_ids"],
                                tokenizer.get_vocab_size())
        except ValueError as exc:
            if str(exc) == "Q4 omitted a choice token":
                raise ValueError(f"Q4 omitted a choice token: {case['id']}") from exc
            raise
        generated, stopped = q4_generation(completion, q4_ids, case, tokenizer)
        return grade(case, scores, generated, stopped, tokenizer)

    argv = [str(args.server), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "0", "--device", "none", "--no-op-offload", "-c", str(CONTEXT), "-b", "128",
            "-ub", "128", "-np", "1", "-t", "6", "-tb", "6", "--no-webui", "--no-warmup"]
    with args.server_log.open("xb") as log:
        owner = subprocess.Popen(argv, cwd=args.server.parent, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if owner.poll() is not None:
                    raise ValueError(f"Q4 server stopped before readiness: {owner.returncode}")
                try:
                    if request("/health", timeout=1).get("status") == "ok":
                        break
                except URLError:
                    pass
                time.sleep(0.25)
            else:
                raise ValueError("Q4 server did not become ready in 90 seconds")
            selected = lock[args.split] if cases is None else cases
            locked_by_id = {case["id"]: case for case in lock[args.split]}
            selected_ids = set()
            for case in selected:
                locked = locked_by_id.get(case.get("id"))
                if locked is None or any(case.get(key) != locked.get(key) for key in
                                         ("family", "rendered", "ids", "prefix", "choice_ids")):
                    raise ValueError(f"custom Q4 case differs from parent lock: {case.get('id')}")
                if case["id"] in selected_ids:
                    raise ValueError(f"duplicate custom Q4 case: {case['id']}")
                selected_ids.add(case["id"])
            rows = [measure(case) for case in selected]
        finally:
            if owner.poll() is None:
                owner.terminate()
            owner.wait(timeout=10)
    return {"schema": REPORT_SCHEMA, "split": args.split, "input_lock": identity(args.lock), "q4": rows,
            "weights": CHECKPOINT, "server": identity(args.server), "server_pid": owner.pid,
            "server_port": port, "server_exit": owner.returncode, "server_argv": argv}


def check_case_rows(cases, rows, label):
    if [(row["id"], row["family"]) for row in rows] != [(case["id"], case["family"]) for case in cases]:
        raise ValueError(f"incomplete or reordered cases: {label}")


def compare(args):
    lock, _ = read_object(args.lock)
    seal = identity(args.lock)
    if lock["schema"] != LOCK_SCHEMA:
        raise ValueError("unrecognized chat input lock")

    def report(path, weights):
        data, _ = read_object(path)
        if data["schema"] != REPORT_SCHEMA or data["split"] != "held_out" or data["input_lock"] != seal:
            raise ValueError(f"report belongs to different evaluation inputs: {path}")
        if data["weights"] != weights:
            raise ValueError(f"report used different evaluation weights: {path}")
        return data

    reference = report(args.reference, WEIGHTS)
    reference_repeat = report(args.reference_repeat, WEIGHTS)
    q4 = report(args.q4, CHECKPOINT)
    q4_repeat = report(args.q4_repeat, CHECKPOINT)
    payload = reference["candidate_payload"]
    if payload["bytes"] != PACKED["bytes"] or payload != reference_repeat["candidate_payload"]:
        raise ValueError("reference repeat used a different or invalid w3 payload")
    if q4["server"] != q4_repeat["server"]:
        raise ValueError("Q4 repeat used a different server binary")
    results = {"teacher": reference["teacher"], "candidate": reference["candidate"], "q4": q4["q4"]}
    repeat = {"teacher": reference_repeat["teacher"], "candidate": reference_repeat["candidate"], "q4": q4_repeat["q4"]}
    if results != repeat:
        raise ValueError("repeat did not reproduce tokens, exact grades and choice logits")
    for name, rows in results.items():
        check_case_rows(lock["held_out"], rows, name)

    def metrics(rows):
        outcomes = Counter(row["outcome"] for row in rows)
        return {"cases": len(rows), "exact": outcomes["exact"], "malformed": outcomes["malformed"],
                "schema_mismatch": outcomes["schema_mismatch"], "truncated": outcomes["truncated"],
                "wrong_value": outcomes["wrong_value"],
                "mean_choice_nll": sum(row["choice_nll"] for row in rows) / len(rows)}

    aggregate = {name: metrics(rows) for name, rows in results.items()}
    families = {family: {name: metrics([row for row in rows if row["family"] == family])
                         for name, rows in results.items()} for family in FAMILIES}
    regressions = {}
    for base in ("teacher", "q4"):
        pairs = list(zip(results[base], results["candidate"], strict=True))
        regressions[base] = [{"id": a["id"], "family": a["family"], "candidate": b["outcome"]}
                             for a, b in pairs if a["outcome"] == "exact" and b["outcome"] != "exact"]
    choice_regressions = {base: [family for family in FAMILIES
                                 if families[family]["candidate"]["mean_choice_nll"] > families[family][base]["mean_choice_nll"]]
                          for base in ("teacher", "q4")}
    structural = ("malformed", "schema_mismatch", "truncated")
    candidate = aggregate["candidate"]
    worse = {base: [key for key in structural if candidate[key] > aggregate[base][key]]
             for base in ("teacher", "q4")}
    keep = all(not regressions[base] and not worse[base] and candidate["mean_choice_nll"] <= aggregate[base]["mean_choice_nll"]
               for base in ("teacher", "q4"))
    return {"schema": "candle.lfm3.ffn-chat-decision.v1", "input_lock": seal,
            "decision": "advance-layer0-w3" if keep else "retain-baseline-precision",
            "rule": "Advance only with no paired exact losses or added malformed, schema-mismatched or truncated output, and no increase in overall mean choice NLL against either baseline.",
            "case_regressions": regressions, "choice_regression_families": choice_regressions,
            "structural_regressions": worse, "aggregate": aggregate, "families": families,
            "repeat_exact": True, "source_projection_bytes": 7680 * 2048 * 2,
            "candidate_projection_bytes": PACKED["bytes"],
            "reports": [identity(path) for path in (args.reference, args.q4, args.reference_repeat, args.q4_repeat)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    options = {
        "freeze": (freeze, ("cases", "template", "tokenizer-config")),
        "reference": (reference, ("lock", "bindings", "packed", "weights", "config", "model-code", "transformers-src")),
        "q4": (q4, ("lock", "server", "model", "server-log")),
        "compare": (compare, ("lock", "reference", "q4", "reference-repeat", "q4-repeat")),
    }
    for name, (run, paths) in options.items():
        sub = modes.add_parser(name)
        inputs = (*paths, "output") if name == "compare" else (*paths, "tokenizer", "output")
        for path in inputs:
            sub.add_argument("--" + path, type=Path, required=True)
        if name in ("reference", "q4"):
            sub.add_argument("--split", choices=("development", "held_out"), required=True)
        sub.set_defaults(run=run)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        result = args.run(args)
        write_json(args.output, result)
        print(compact({"mode": args.mode, "report": identity(args.output)}))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
