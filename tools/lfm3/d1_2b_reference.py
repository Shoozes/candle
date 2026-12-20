"""Pinned d1-2B publisher text oracle. No native Candle inference or network calls."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import types


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    root = args.model_dir.resolve()
    metadata = json.loads(args.metadata.read_bytes())
    if metadata["revision"] != "8d1a2371d74692795ed438fef5c425f2978c80f0":
        raise ValueError("wrong d1 publisher revision")
    records = {row["path"]: row for row in metadata["files"]}
    for name, info in records.items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.stat().st_size != info["size"] or sha(path) != info["sha256"]:
            raise ValueError(f"publisher file changed: {name}")
    weights = root / "model.safetensors"
    if weights.stat().st_size != 3836417920 or sha(weights) != metadata["weight"]["lfs"]["sha256"]:
        raise ValueError("publisher weights changed")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch
    import transformers
    from safetensors import safe_open
    from transformers import PreTrainedTokenizerFast

    if transformers.__version__ != "5.19.0":
        raise ValueError("expected checkpoint's recorded Transformers 5.19.0")
    torch.set_num_threads(args.threads)
    package = types.ModuleType("d1_pinned")
    package.__path__ = [str(root)]
    sys.modules[package.__name__] = package
    model_code = importlib.import_module("d1_pinned.modeling_lfm3")
    attention = importlib.import_module("d1_pinned.attention")
    prompt = importlib.import_module("d1_pinned.prompt")
    calibration = importlib.import_module("d1_pinned.calibration").Calibration.load(root / "calibration.json")
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(root / "tokenizer.json"), bos_token="<|startoftext|>", eos_token="<|im_end|>", pad_token="<|pad|>")
    tokenizer.d1_codes = 2
    tokenizer.d1_numbers = True
    tokenizer.d1_prompt = 1
    config = model_code.Lfm3Config(**json.loads((root / "config.json").read_bytes())["text_config"])
    config._attn_implementation = "d1"
    config.use_cache = False
    start = time.perf_counter()
    with torch.inference_mode():
        model = model_code.Lfm3Model(config).cpu().float().eval()
        with safe_open(weights, framework="pt", device="cpu") as source:
            params = dict(model.named_parameters())
            prefix = "model.language_model."
            expected = {prefix + name for name in params}
            if expected != {name for name in source.keys() if name.startswith(prefix)}:
                raise ValueError("publisher language tensor inventory differs")
            for name, param in params.items():
                tensor = source.get_tensor(prefix + name)
                if tensor.dtype != torch.bfloat16 or tensor.shape != param.shape:
                    raise ValueError(f"unexpected tensor geometry: {name}")
                param.copy_(tensor)
        load_ms = (time.perf_counter() - start) * 1000
        for index, line in enumerate(args.requests.read_text(encoding="utf-8").splitlines()):
            req = json.loads(line)
            state = req["state"]
            names = list(req["questions"])
            questions = [prompt.as_question(req["questions"][name]) for name in names]
            prefix = prompt.prefix_text(tokenizer, state, tokenizer.bos_token)
            suffixes = [prompt.suffix_text(tokenizer, question, "<think></think>") for question in questions]
            ids, state_len, groups, ends = attention.pack_set(tokenizer, prefix, suffixes, prompt.question_header(tokenizer, state))
            slots = [end[-1] for end in ends]
            inputs = torch.tensor([ids])
            started = time.perf_counter()
            with attention.state_attention(model, torch.tensor([state_len]), torch.tensor([groups])):
                hidden = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).last_hidden_state
            logits = torch.nn.functional.linear(hidden[0, slots], model.embed_tokens.weight)
            elapsed = (time.perf_counter() - started) * 1000
            answers = {}
            for row, (name, question) in enumerate(zip(names, questions)):
                aliases = prompt.readout_ids(tokenizer, question)
                scores = [[float(logits[row, token]) for token in alias] for alias in aliases]
                probs = prompt.readout(tokenizer, question, logits[row].float(), calibration)
                answers[name] = {"alias_ids": aliases, "alias_logits": scores, "probabilities": probs}
            print(json.dumps({"request_index": index, "input_ids": ids, "answer_slots": slots, "answers": answers, "forward_ms": elapsed, "load_ms": load_ms if index == 0 else 0, "output_tokens": 0, "transformers": transformers.__version__}, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
