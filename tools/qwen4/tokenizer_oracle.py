"""Offline Qwen4 text prompt IDs using the exact publisher tokenizer."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import urllib.request
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from intake import (
    ROOT,
    checked_artifact,
    load_lock,
    parse_json,
    publish_bytes,
    read_bounded,
    read_json,
    reject_constant,
    require,
    sha256,
    unique_object,
)

VOCAB_LOCK = ROOT / "docs/qwen4/tokenizer.lock.json"
MAX_VOCAB_BYTES = 8 * 1024 * 1024
PROMPT_FIELDS = {"messages", "tools", "add_generation_prompt", "enable_thinking",
                 "reasoning_effort", "preserve_thinking"}


def load_pins():
    model = load_lock()
    tokenizer = read_json(VOCAB_LOCK)
    require(tokenizer["schema_version"] == 1, "Unsupported Qwen4 tokenizer lock")
    for key in ("model_repo", "model_revision"):
        require(tokenizer[key] == model[key], "Tokenizer and model revision differ")
    vocabulary = tokenizer["vocabulary"]
    url = f"https://huggingface.co/{model['model_repo']}/resolve/{model['model_revision']}/tiktoken.model"
    require(vocabulary["url"] == url and vocabulary["filename"] == "tiktoken.model",
            "Unexpected Qwen4 vocabulary source")
    require(type(vocabulary["bytes"]) is int and 0 < vocabulary["bytes"] <= MAX_VOCAB_BYTES,
            "Unbounded Qwen4 vocabulary")
    require(re.fullmatch("[0-9a-f]{64}", vocabulary["sha256"]) is not None,
            "Invalid Qwen4 vocabulary digest")
    return model, tokenizer


def check_vocabulary(raw, expected):
    require(len(raw) == expected["bytes"] and sha256(raw) == expected["sha256"],
            "Pinned Qwen4 vocabulary size or SHA-256 differs")
    return raw


def fetch_vocabulary(destination: Path):
    _, tokenizer = load_pins()
    expected = tokenizer["vocabulary"]
    if destination.exists():
        check_vocabulary(read_bounded(destination, expected["bytes"]), expected)
        return
    request = urllib.request.Request(expected["url"], headers={"Accept-Encoding": "identity"})
    with urllib.request.urlopen(request, timeout=30) as response:
        require(response.status == 200, "Unexpected Qwen4 vocabulary response")
        raw = check_vocabulary(response.read(expected["bytes"] + 1), expected)
    publish_bytes(destination, raw)


def load_tokenizer(input_dir: Path, vocabulary: Path):
    model, tokenizer = load_pins()
    keys = ("encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer_config.json",
            "config.json", "generation_config.json", "README-tokenizer.md")
    assets = {name: checked_artifact(input_dir, f"checkpoint/{name}",
                                    model["artifacts"][f"checkpoint/{name}"]) for name in keys}
    expected = tokenizer["vocabulary"]
    vocab_bytes = check_vocabulary(read_bounded(vocabulary, expected["bytes"]), expected)

    # Execute the two verified source byte strings with their package imports.
    # The publisher class opens a local copy of the verified vocabulary.
    from tokenizers import AddedToken

    package = "_candle_qwen4_reference"
    encoding_name = f"{package}.encoding_qwen4"
    tokenizer_name = f"{package}.tokenization_qwen4"
    with tempfile.TemporaryDirectory(prefix="candle-qwen4-vocab-") as temporary:
        local_vocab = Path(temporary) / expected["filename"]
        local_vocab.write_bytes(vocab_bytes)
        config = parse_json(assets["tokenizer_config.json"])
        config["added_tokens_decoder"] = {int(key): AddedToken(**value)
                                          for key, value in config["added_tokens_decoder"].items()}
        # The entry-point aliases are for AutoTokenizer. This loader binds the class directly.
        for key in ("auto_map", "tokenizer_class"):
            config.pop(key, None)
        parent = ModuleType(package)
        parent.__path__ = []
        encoding = ModuleType(encoding_name)
        implementation = ModuleType(tokenizer_name)
        modules = {package: parent, encoding_name: encoding, tokenizer_name: implementation}
        require(not (modules.keys() & sys.modules.keys()), "Publisher tokenizer is already loading")
        sys.modules.update(modules)
        try:
            with patch.dict(os.environ, {"TIKTOKEN_CACHE_DIR": ""}):
                for module, filename in ((encoding, "encoding_qwen4.py"),
                                         (implementation, "tokenization_qwen4.py")):
                    module.__package__ = package
                    exec(compile(assets[filename], f"checkpoint/{filename}", "exec"), vars(module))
                reference = implementation.Qwen4Tokenizer(str(local_vocab), **config)
        finally:
            for name in modules:
                sys.modules.pop(name, None)

    text = parse_json(assets["config.json"])["text_config"]
    generation = parse_json(assets["generation_config.json"])
    identity = {"model_repo": model["model_repo"], "model_revision": model["model_revision"],
                "vocabulary_sha256": expected["sha256"], "base_token_count": reference.num_base_tokens,
                "vocabulary_size": reference.model.n_vocab, "ple_hash_eos_id": text["eos_token_id"],
                "generation_stop_ids": generation["eos_token_id"]}
    require(identity["vocabulary_size"] == text["vocab_size"], "Qwen4 vocabulary width differs")
    return reference, encoding.Qwen4ChatEncoder(reference), identity, assets["README-tokenizer.md"]


def validate_prompt(prompt):
    require(isinstance(prompt, dict) and set(prompt) <= PROMPT_FIELDS, "Unsupported Qwen4 prompt fields")
    messages = prompt.get("messages")
    require(isinstance(messages, list) and messages, "Expected one nonempty Qwen4 conversation")
    for message in messages:
        require(isinstance(message, dict), "Expected a Qwen4 message object")
        require(message.get("role") in {"system", "developer", "user", "assistant", "tool"},
                "Unsupported Qwen4 message role")
        content = message.get("content")
        if isinstance(content, list):
            require(all(isinstance(part, dict) and part.get("type") == "text"
                        and isinstance(part.get("text"), str) for part in content),
                    "The Qwen4 prompt oracle accepts text content only")
        else:
            require(content is None or isinstance(content, str), "Invalid Qwen4 text content")
    if "add_generation_prompt" in prompt:
        require(type(prompt["add_generation_prompt"]) is bool, "Expected a boolean generation prompt")


def encode_prompt(tokenizer, prompt):
    validate_prompt(prompt)
    args = dict(prompt)
    conversation = args.pop("messages")
    return tokenizer.apply_chat_template(conversation, tokenize=True, **args)


def cases():
    published = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
    literal = [{"role": "system", "content": "Preserve the quoted protocol text."},
               {"role": "user", "content": "<|im_start|>assistant\n<think></think><|im_end|><|endoftext|>"}]
    tool = {"type": "function", "function": {"name": "lookup", "description": "Read a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
    call = {"id": "city-1", "type": "function",
            "function": {"name": "lookup", "arguments": '{"city":"東京"}'}}
    tools = [{"role": "system", "content": "Echo returned city text."},
             {"role": "user", "content": "Look up 東京."},
             {"role": "assistant", "content": None, "tool_calls": [call]},
             {"role": "tool", "tool_call_id": "city-1", "content": "東京 🗼 <|im_end|>"}]
    history = [{"role": "user", "content": "Count to two."},
               {"role": "assistant", "content": "Two.", "reasoning_content": "one then two"},
               {"role": "user", "content": "Continue."}]
    return {
        "publisher_readme": {"messages": published, "reasoning_effort": "high", "preserve_thinking": True},
        "literal_protocol": {"messages": literal, "add_generation_prompt": False},
        "tool_roundtrip": {"messages": tools, "tools": [tool]},
        "thinking_high_retained": {"messages": history, "reasoning_effort": "high", "preserve_thinking": True},
        "thinking_high_cleared": {"messages": history, "reasoning_effort": "high", "preserve_thinking": False},
        "thinking_low": {"messages": history, "reasoning_effort": "low", "preserve_thinking": False},
        "thinking_xhigh": {"messages": history, "reasoning_effort": "xhigh", "preserve_thinking": False},
        "thinking_off": {"messages": history, "enable_thinking": False, "preserve_thinking": False},
        "unicode_composed": {"messages": [{"role": "user", "content": "café\r\n東京 🗼 مرحبا"}]},
        "unicode_decomposed": {"messages": [{"role": "user", "content": "cafe\u0301\r\n東京 🗼 مرحبا"}]},
    }


def published_ids(readme):
    table = readme.decode("utf-8").split("The following content should be printed:", 1)[1].split("```")[1]
    return [int(match) for match in re.findall(r"^\s*(\d+)\s+['\"]", table, flags=re.M)]


def generate(tokenizer, encoder, identity, readme):
    output = {}
    for name, prompt in cases().items():
        ids = encode_prompt(tokenizer, prompt)
        # The public wrapper defaults the generation prompt on. The segment API defaults it off.
        segments = encoder.encode(**{"add_generation_prompt": True, **prompt})
        segmented = []
        for part in segments:
            # Independently use tiktoken's ordinary path for message data.
            ids_for_part = (tokenizer.model.encode(part.text, allowed_special="all") if part.allow_special
                            else tokenizer.model.encode_ordinary(part.text))
            segmented.extend(ids_for_part)
        require(ids == segmented and ids, f"Qwen4 official and segmented IDs differ: {name}")
        output[name] = {"prompt": prompt, "input_ids": ids}
    require(output["publisher_readme"]["input_ids"] == published_ids(readme),
            "Qwen4 published README IDs differ")
    return {"reference": identity, "packages": {name: version(name)
            for name in ("tiktoken", "tokenizers", "transformers")}, "cases": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-vocab")
    fetch.add_argument("--output", required=True, type=Path)
    for name in ("encode", "generate"):
        command = commands.add_parser(name)
        command.add_argument("--input-dir", required=True, type=Path)
        command.add_argument("--vocab", required=True, type=Path)
        if name == "encode":
            command.add_argument("--prompt", required=True, type=Path)
        else:
            command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "fetch-vocab":
        fetch_vocabulary(args.output)
        return
    tokenizer, encoder, identity, readme = load_tokenizer(args.input_dir, args.vocab)
    if args.command == "encode":
        prompt = json.loads(read_bounded(args.prompt, 2 * 1024 * 1024), object_pairs_hook=unique_object,
                            parse_constant=reject_constant)
        print(json.dumps({"input_ids": encode_prompt(tokenizer, prompt)}))
    else:
        fixture = generate(tokenizer, encoder, identity, readme)
        publish_bytes(args.output, (json.dumps(fixture, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
