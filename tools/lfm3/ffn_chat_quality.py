"""Freeze and measure the CPU text quality of the retained LFM3 layer 0 w3 pilot."""

import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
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
from .ternary.contract import ROOT, canonical, identity, output_run, write_json

LAYER = "model.layers.0.feed_forward.w3"
PACKED = {"bytes": 3440640, "sha256": "fcd3bcc537afc496a5eb053c600caa6f28a407834fca1d2ab5058411f8e726f3"}
TEMPLATE_SHA = "f45005c50cd2a97329722bf3a2dee9f16c04cdf825a589b280fb7e99e6827818"
TOKENIZER_CONFIG_SHA = "bf028f813efc6137bc07ed045cafe71820df9a5e26a38e39954706ed1e30a457"
INPUT_SCHEMA = "candle.lfm3.ffn-chat-cases.v1"
LOCK_SCHEMA = "candle.lfm3.ffn-chat-inputs.v1"
REPORT_SCHEMA = "candle.lfm3.ffn-chat-report.v1"
COMPARISON_SCHEMA = "candle.lfm3.ffn-comparison-inputs.v2"
REFERENCE_PATHS = ("lock", "bindings", "packed", "weights", "config", "model-code", "transformers-src")
Q4_PATHS = ("lock", "server", "model", "server-log")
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
            "choice_nll": choice_loss(margin)}


def choice_loss(margin):
    return max(0, -margin) + math.log1p(math.exp(-abs(margin)))


def validate_rows(cases, rows, label, tokenizer, *, scored=True):
    check_case_rows(cases, rows, label)
    vocab_size = tokenizer.get_vocab_size()
    for case, row in zip(cases, rows, strict=True):
        tokens = row.get("tokens")
        stopped = row.get("ended_on_eos")
        if (type(stopped) is not bool or not isinstance(tokens, list) or len(tokens) > LIMIT
                or (not stopped and len(tokens) != LIMIT)
                or any(type(i) is not int or not 0 <= i < vocab_size or i == EOS for i in tokens)):
            raise ValueError(f"invalid generation tokens or stop: {label}/{case['id']}")
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        if row.get("text") != text or row.get("outcome") != outcome(case, text, stopped):
            raise ValueError(f"recorded generation or outcome differs: {label}/{case['id']}")
        if scored:
            margin, loss = row.get("margin"), row.get("choice_nll")
            if (type(margin) not in (int, float) or type(loss) not in (int, float)
                    or not -sys.float_info.max <= margin <= sys.float_info.max
                    or not 0 <= loss <= sys.float_info.max
                    or not math.isclose(loss, choice_loss(margin), rel_tol=1e-12, abs_tol=1e-12)):
                raise ValueError(f"recorded choice loss differs: {label}/{case['id']}")


def load_tokenizer(path):
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(path))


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
    required = [args.lock, args.config, args.weights, args.tokenizer, args.packed, Path(sys.executable),
                Path(__file__), args.transformers_src / "transformers/__init__.py"]
    required.extend(args.model_code / name for name in ("modeling_lfm3.py", "configuration_lfm3.py", "lfm3_conv.py"))
    verify_inputs(args.bindings, required)
    require_sha(args.config, CONFIG_SHA)
    if identity(args.weights) != WEIGHTS or identity(args.packed) != PACKED:
        raise ValueError("teacher checkpoint or retained w3 payload differs")
    lock = checked_lock(args)
    tokenizer = load_tokenizer(args.tokenizer)

    import numpy as np
    import torch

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
    if identity(args.model) != CHECKPOINT:
        raise ValueError("official Q4 checkpoint differs")
    server_identity = identity(args.server)
    lock = checked_lock(args)
    tokenizer = load_tokenizer(args.tokenizer)
    selected = lock[args.split] if cases is None else cases
    locked_by_id = {case["id"]: case for case in lock[args.split]}
    if not selected or len(locked_by_id) != len(lock[args.split]):
        raise ValueError("Q4 requires unique locked cases")
    selected_ids = set()
    for case in selected:
        locked = locked_by_id.get(case.get("id"))
        if locked is None or any(case.get(key) != locked.get(key) for key in
                                 ("family", "rendered", "ids", "prefix", "choice_ids")):
            raise ValueError(f"custom Q4 case differs from parent lock: {case.get('id')}")
        if case["id"] in selected_ids:
            raise ValueError(f"duplicate custom Q4 case: {case['id']}")
        selected_ids.add(case["id"])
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
            rows = [measure(case) for case in selected]
        finally:
            if owner.poll() is None:
                owner.terminate()
            owner.wait(timeout=10)
    if identity(args.server) != server_identity:
        raise ValueError("Q4 server changed during evaluation")
    return {"schema": REPORT_SCHEMA, "split": args.split, "input_lock": identity(args.lock), "q4": rows,
            "weights": CHECKPOINT, "server": server_identity, "server_pid": owner.pid,
            "server_port": port, "server_exit": owner.returncode, "server_argv": argv}


def check_case_rows(cases, rows, label):
    expected = [(case["id"], case["family"]) for case in cases]
    if (not isinstance(rows, list) or not expected or len({name for name, _ in expected}) != len(expected)
            or any(not isinstance(row, dict) for row in rows)
            or [(row.get("id"), row.get("family")) for row in rows] != expected):
        raise ValueError(f"incomplete or reordered cases: {label}")


def argument_path(job, flag):
    argv = job["arguments"]
    if argv.count(flag) != 1 or argv.index(flag) + 1 == len(argv):
        raise ValueError(f"bounded terminal is missing a unique {flag} argument")
    return (Path(job["working_directory"]) / argv[argv.index(flag) + 1]).resolve()


def checked_terminal(path, report_path):
    terminal, _ = read_object(path)
    start = datetime.fromisoformat(terminal["started_at_utc"])
    end = datetime.fromisoformat(terminal["ended_at_utc"])
    if (terminal["contract"] != "candle-lfm2-vl-bounded-oracle-v1"
            or type(terminal.get("pid")) is not int or terminal["pid"] <= 0
            or type(terminal.get("child_exit_code")) is not int or terminal["child_exit_code"] != 0
            or terminal["termination_reason"] != "exited" or not start.tzinfo or not end.tzinfo or end <= start
            or "error" not in terminal or terminal["error"] is not None
            or any(terminal.get(field) is not True for field in
                   ("job_assigned", "assigned_before_resume", "resumed", "pid_absent_after_cleanup"))
            or argument_path(terminal, "--output") != report_path.resolve()):
        raise ValueError(f"expected a successful bounded terminal for {report_path}")
    log_path = Path(terminal["combined_log_path"])
    log = identity(log_path)
    if log != {"bytes": terminal["combined_log_bytes"], "sha256": terminal["combined_log_sha256"]}:
        raise ValueError(f"bounded terminal log differs: {path}")
    result = identity(report_path)
    with log_path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            if line.startswith("{"):
                try:
                    if json.loads(line).get("report") == result:
                        return terminal
                except (ValueError, AttributeError):
                    continue
    raise ValueError(f"bounded terminal did not record the completed report: {report_path}")


def evaluation_entry_point(argv, lane):
    """Identify the supported Python command and check all required CLI options."""
    if not isinstance(argv, list) or any(not isinstance(arg, str) for arg in argv) or argv.count("-m") != 1:
        raise ValueError("expected a runnable evaluator module command")
    module = argv.index("-m")
    if argv[:module] not in ([], ["-B"], ["-X", "faulthandler"], ["-B", "-X", "faulthandler"]):
        raise ValueError("unexpected Python options for evaluator command")

    command = argv[module + 1:]
    if command[:2] == ["tools.lfm3.ffn_chat_quality", lane]:
        paths = REFERENCE_PATHS if lane == "reference" else Q4_PATHS
        options = command[2:]
        source = "ffn_chat_quality.py"
        payload_flag = "--packed" if lane == "reference" else None
    elif lane == "reference" and command[:1] == ["tools.lfm3.ffn_w3_recovery"]:
        paths = (*REFERENCE_PATHS, "development", "development-terminal", "retuned")
        options = command[1:]
        source, payload_flag = "ffn_w3_recovery.py", "--retuned"
    else:
        raise ValueError(f"unexpected evaluator module or subcommand for {lane}")

    flags, values = options[::2], options[1::2]
    expected = {f"--{name}" for name in (*paths, "tokenizer", "output", "split")}
    if (len(flags) != len(values) or len(flags) != len(expected) or set(flags) != expected
            or any(not value or value.startswith("--") for value in values)):
        raise ValueError(f"missing, duplicate or unexpected evaluator options for {lane}")
    if values[flags.index("--split")] != "held_out":
        raise ValueError(f"launch did not use the held-out decoding command: {lane}")
    return source, payload_flag


def check_launches(args, lock_identity, reference, q4_report):
    manifest, _ = read_object(args.candidate_manifest)
    if manifest.get("schema") != COMPARISON_SCHEMA:
        raise ValueError("comparison requires a v2 manifest with approved launch commands and limits")
    if (manifest["input_lock"] != lock_identity
            or manifest["candidate_payload"] != reference["candidate_payload"]
            or manifest["q4_server"] != q4_report["server"]):
        raise ValueError("comparison reports differ from the intended candidate manifest")
    names = ("reference", "reference_repeat", "q4", "q4_repeat")
    if set(manifest["launches"]) != set(names):
        raise ValueError("comparison requires four distinct launch receipts")
    limits = manifest.get("launch_limits")
    limit_keys = ("timeout_seconds", "max_job_memory_bytes")
    if (not isinstance(limits, dict) or set(limits) != {"reference", "q4"}
            or any(not isinstance(profile, dict) or set(profile) != set(limit_keys) for profile in limits.values())
            or any(type(value) is not int or value <= 0 for profile in limits.values() for value in profile.values())):
        raise ValueError("comparison requires approved timeout and Job memory limits for each lane")
    seen, reports = set(), set()
    commands = {}
    for name in names:
        lane = name.removesuffix("_repeat")
        entry = manifest["launches"][name]
        report_path = getattr(args, name)
        resolved_report = report_path.resolve()
        if resolved_report in reports:
            raise ValueError("comparison requires distinct report files and bounded launches")
        reports.add(resolved_report)
        path = args.candidate_manifest.parent / entry["terminal"]
        bindings_path = args.candidate_manifest.parent / entry["bindings"]
        if identity(report_path) != entry["report"] or identity(path) != entry["terminal_identity"]:
            raise ValueError(f"launch does not bind the supplied report: {name}")
        job = checked_terminal(path, report_path)
        if any(type(job.get(key)) is not int or job[key] != limits[lane][key] for key in limit_keys):
            raise ValueError(f"launch used different or missing approved Job limits: {name}")
        approved_dir = entry.get("working_directory")
        actual_dir = Path(job["working_directory"])
        if (job.get("arguments_redacted") is not False or entry.get("arguments") != job["arguments"]
                or not isinstance(approved_dir, str) or not Path(approved_dir).is_absolute()
                or not actual_dir.is_absolute() or Path(approved_dir).resolve() != actual_dir.resolve()):
            raise ValueError(f"launch did not match the approved evaluator command and directory: {name}")
        if actual_dir.resolve() != ROOT:
            raise ValueError(f"evaluator module must run from the verifying Candle checkout: {name}")
        source, payload_flag = evaluation_entry_point(job["arguments"], lane)
        launch = (job["pid"], datetime.fromisoformat(job["started_at_utc"]))
        if launch in seen:
            raise ValueError("comparison requires distinct bounded launches")
        seen.add(launch)
        if argument_path(job, "--lock") != args.lock.resolve() or argument_path(job, "--tokenizer") != args.tokenizer.resolve():
            raise ValueError(f"launch used different prompt inputs: {name}")
        bindings, _ = read_object(bindings_path)
        if (bindings["schema"] != "candle.lfm3.reference-inputs.v1"
                or sha256(canonical(bindings["files"])).hexdigest() != manifest["bindings_sha256"][lane]):
            raise ValueError(f"launch source and runtime bindings differ: {name}")
        files = {(bindings_path.parent / key).resolve(): value for key, value in bindings["files"].items()}
        runtime = Path(job["executable_path"]).resolve()
        executable = {"bytes": job["executable_bytes"], "sha256": job["executable_sha256"]}
        source_files = (Path(__file__), Path(__file__).with_name(
            "ffn_sensitivity.py" if lane == "reference" else "ffn_q4_compare.py"))
        if source == "ffn_w3_recovery.py":
            source_files += (Path(__file__).with_name(source),)
        if (len(files) != len(bindings["files"]) or files.get(runtime) != executable
                or any(files.get(source.resolve()) != identity(source) for source in source_files)):
            raise ValueError(f"bound evaluator or interpreter bytes differ: {name}")
        expected = {"--lock": lock_identity, "--tokenizer": identity(args.tokenizer)}
        if lane == "reference":
            expected.update({payload_flag: manifest["candidate_payload"], "--weights": WEIGHTS})
            if argument_path(job, "--bindings") != bindings_path.resolve():
                raise ValueError(f"launcher did not consume the reference bindings: {name}")
            if payload_flag == "--retuned" and any(argument_path(job, option) not in files
                                                    for option in ("--development", "--development-terminal")):
                raise ValueError(f"recovery launch is missing bound development evidence: {name}")
        else:
            expected.update({"--server": manifest["q4_server"], "--model": CHECKPOINT})
        if any(files.get(argument_path(job, flag)) != bound for flag, bound in expected.items()):
            raise ValueError(f"launch model, transform or prompt identity differs: {name}")
        argv = list(job["arguments"])
        for flag in ("--output", "--server-log", "--bindings"):
            if flag in argv:
                index = argv.index(flag)
                del argv[index:index + 2]
        command = (job["executable_sha256"], actual_dir.resolve(), argv)
        if commands.setdefault(lane, command) != command:
            raise ValueError(f"repeat changed its runtime or decoding options: {name}")
    return manifest["candidate_payload"]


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
    require_sha(args.tokenizer, TOKENIZER_SHA)
    if lock["tokenizer"] != identity(args.tokenizer):
        raise ValueError("chat input lock or tokenizer differs")
    selected = check_launches(args, seal, reference, q4)
    tokenizer = load_tokenizer(args.tokenizer)
    payload = reference["candidate_payload"]
    if payload["bytes"] != PACKED["bytes"] or payload != reference_repeat["candidate_payload"] or payload != selected:
        raise ValueError("reference repeat used a different or invalid w3 payload")
    if q4["server"] != q4_repeat["server"]:
        raise ValueError("Q4 repeat used a different server binary")
    results = {"teacher": reference["teacher"], "candidate": reference["candidate"], "q4": q4["q4"]}
    repeat = {"teacher": reference_repeat["teacher"], "candidate": reference_repeat["candidate"], "q4": q4_repeat["q4"]}
    if results != repeat:
        raise ValueError("repeat did not reproduce tokens, exact grades and choice logits")
    for name, rows in results.items():
        validate_rows(lock["held_out"], rows, name, tokenizer)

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
            "candidate_manifest": identity(args.candidate_manifest),
            "reports": [identity(path) for path in (args.reference, args.q4, args.reference_repeat, args.q4_repeat)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    options = {
        "freeze": (freeze, ("cases", "template", "tokenizer-config")),
        "reference": (reference, REFERENCE_PATHS),
        "q4": (q4, Q4_PATHS),
        "compare": (compare, ("lock", "reference", "q4", "reference-repeat", "q4-repeat", "candidate-manifest")),
    }
    for name, (run, paths) in options.items():
        sub = modes.add_parser(name)
        inputs = (*paths, "tokenizer", "output")
        for path in inputs:
            sub.add_argument("--" + path, type=Path, required=True)
        if name in ("reference", "q4"):
            sub.add_argument("--split", choices=("development", "held_out"), required=True)
        sub.set_defaults(run=run)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        output = args.output
        destinations = (args.server_log, output) if args.mode == "q4" else (output,)
        with output_run(*destinations) as staged:
            if args.mode == "q4":
                args.server_log = staged[args.server_log]
            write_json(staged[output], args.run(args))
        print(compact({"mode": args.mode, "report": identity(output)}))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
