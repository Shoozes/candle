"""Score the frozen FFN pilot cases with the official LFM3 Q4_K_M."""

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from tools.lfm3.compare_probes import read_object
from tools.lfm3.ffn_sensitivity import report_choices
from tools.lfm3.ternary.contract import identity, write_json

CHECKPOINT = {"bytes": 1099627808, "sha256": "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        return None


def score_cases(request, cases, frozen):
    choice_ids = cases["choice_ids"]
    if len(choice_ids) != 2 or choice_ids[0] == choice_ids[1]:
        raise ValueError("expected two distinct bound choice token IDs")
    for choice, expected in enumerate(choice_ids, start=1):
        actual = request("/tokenize", {"content": str(choice), "add_special": False})["tokens"]
        if actual != [expected]:
            raise ValueError(f"Q4 token ID differs for choice {choice}")
    scores = []
    readbacks = []
    for pinned, raw in zip(cases["held_out"], frozen["held_out"], strict=True):
        if pinned["id"] != raw["id"] or pinned["answer"] != raw["answer"]:
            raise ValueError("Q4 case identity differs")
        prompt = raw["prompt"] + "\nAnswer (1 or 2):"
        ids = request("/tokenize", {"content": prompt, "add_special": False})["tokens"]
        if ids != pinned["ids"] or len(ids) > 128:
            raise ValueError(f"Q4 tokenizer or prompt length differs for {pinned['id']}")
        for top_count in (64, 512, 4096):
            result = request("/completion", {
                "prompt": ids, "n_predict": 1, "n_probs": top_count, "post_sampling_probs": False,
                "temperature": -1, "stream": False, "cache_prompt": False, "return_tokens": True,
            })
            probabilities = result["completion_probabilities"]
            if result["truncated"] or result["tokens_evaluated"] != len(ids) or len(probabilities) != 1:
                raise ValueError(f"Q4 evaluation context differs for {pinned['id']}")
            logprobs = {token["id"]: token["logprob"] for token in probabilities[0]["top_logprobs"]}
            if all(token in logprobs for token in choice_ids):
                break
        else:
            raise ValueError(f"Q4 top 4096 missing a required choice for {pinned['id']}")
        logits = [logprobs[token] for token in choice_ids]
        scores.append(logits)
        readbacks.append({"id": pinned["id"], "prompt_tokens": len(ids), "top_count": top_count,
                          "unmasked_choice_logprobs": logits})
    return report_choices(cases["held_out"], scores), readbacks


@contextmanager
def gpu_sampling(args):
    if args.device == "cpu":
        yield
        return
    if args.nvidia_smi is None:
        raise ValueError("CUDA comparison requires NVIDIA memory telemetry")
    with (args.output / "gpu.csv").open("xb") as log:
        monitor = subprocess.Popen([str(args.nvidia_smi), "-i", "0", "--query-gpu=memory.used",
                                    "--format=csv,noheader,nounits", "-lms", "100"],
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(0.5)
            if monitor.poll() is not None:
                raise ValueError(f"CUDA telemetry exited: {monitor.returncode}")
            yield
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait(timeout=10)


def gpu_readback(args):
    if args.device == "cpu":
        return None
    with (args.output / "gpu.csv").open(newline="") as log:
        memory = [int(used) for (used,) in csv.reader(log)]
    if len(memory) < 5 or max(memory) <= memory[0]:
        raise ValueError("CUDA Q4 run lacks GPU memory samples")
    return {"idle_mib": memory[0], "peak_host_gpu_used_mib": max(memory), "samples": len(memory)}


def run(args):
    if identity(args.model) != CHECKPOINT:
        raise ValueError("the supplied GGUF is not the bound official Q4_K_M")
    cases, _ = read_object(args.token_cases)
    frozen, _ = read_object(args.cases)
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    def request(route, payload=None, timeout=20):
        raw = None if payload is None else json.dumps(payload).encode()
        req = Request(f"http://127.0.0.1:{port}{route}", data=raw, headers={"Content-Type": "application/json"})
        with opener.open(req, timeout=timeout) as response:
            contents = response.read(2_000_001)
        if len(contents) > 2_000_000:
            raise ValueError("Q4 loopback response exceeded its byte limit")
        return json.loads(contents)

    argv = [str(args.server), "-m", str(args.model), "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "0" if args.device == "cpu" else "all", "-c", "256", "-b", "128", "-ub", "128",
            "-np", "1", "-t", "6", "-tb", "6", "--no-webui", "--no-warmup"]
    if args.device == "cpu":
        argv += ["--device", "none", "--no-op-offload"]
    with gpu_sampling(args), (args.output / "server.log").open("xb") as log:
        owner = subprocess.Popen(argv, cwd=args.server.parent, stdout=log, stderr=subprocess.STDOUT)
        try:
            start = time.monotonic()
            while time.monotonic() - start < 90:
                if owner.poll() is not None:
                    raise ValueError(f"Q4 server exited before readiness: {owner.returncode}")
                try:
                    if request("/health", timeout=1).get("status") == "ok":
                        break
                except URLError:
                    pass
                time.sleep(0.25)
            else:
                raise ValueError("Q4 server did not become ready within 90 seconds")
            quality, readbacks = score_cases(request, cases, frozen)
        finally:
            if owner.poll() is None:
                owner.terminate()
            owner.wait(timeout=10)
    return {"schema": "candle.lfm3.ffn-q4-comparison.v1", "device": args.device, "model": CHECKPOINT,
            "token_cases": identity(args.token_cases), "cases": identity(args.cases), "server": identity(args.server),
            "server_pid": owner.pid, "server_exit_after_owner_stop": owner.returncode,
            "server_arguments": argv, "gpu_memory": gpu_readback(args), "quality": quality, "readbacks": readbacks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "token-cases", "cases", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--nvidia-smi", type=Path)
    args = parser.parse_args()
    try:
        args.output.mkdir()
        write_json(args.output / "report.json", run(args))
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
