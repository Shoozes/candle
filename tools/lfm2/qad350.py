"""Admit the 350M snapshots and compare the QAD conversion to its release."""

import argparse
from hashlib import sha1, sha256
from pathlib import Path

from tools.lfm2_vl.reference.inspect_gguf_header import inspect_gguf_header

from .compression import make_study, tokenizer
from .preservation import identity, require, write

CONVERTER = "74ade52741203e5c8f81eaf06a96cb1cfe15f2a3"
RELEASE = "9969000761ce34de907bf20017cbfc3d52d6eaf9"
RELEASE_BYTES = 219_312_832
RELEASE_SHA = "3d10b6ab8fc91a919534b9558e266255aca0bbc7f6d015963599aa9e74e05b1d"
TEMPLATE_SHA = "ba551d58630afa3190b1be3602e28301f3d2e9bbac978dfc49d6d825171648b6"
PROFILES = {
    "teacher": {
        "repo": "LiquidAI/LFM2.5-350M", "revision": "9921cd4d82c0e3986887aa4b376f9446729ef8a3",
        "dtype": "BF16", "bytes": 708_984_464,
        "sha256": "1c9c77a4471a7f590f85240f74ed1fc26df7fbde88c3006724e2f93ca993ea4e",
        "header": (16_528, "60bfee30eb7a9f5e581aa9e8e7a7bb6747cea4a06215d1db4a2bd26319825dcb"),
        "config.json": "9d07848aac929912fbfd24f93ea18d7cd9281728",
        "tokenizer_config.json": "12830994a198f53f17c9040af5856e446482d244",
    },
    "qad": {
        "repo": "LiquidAI/LFM2.5-350M-GGUF", "revision": "657e078c94084481950a2d555a941481f715536b",
        "dtype": "F32", "bytes": 1_417_952_352,
        "sha256": "1d90518482c4ec204bebb4820bbaee4f8a38c5a6df72256f86bcd21fe52ad079",
        "header": (16_480, "87667546b5255940d42fd3a74a6f7ed97444d136670be1b5157972d87ae9b5d9"),
        "config.json": "9f7ce76145bb32ecb7b32f78180a78de72eec9bb",
        "tokenizer_config.json": "93b7f2e1afe24967fd35fc777b33a231a4511c2e",
    },
}
SHARED_METADATA = {
    "tokenizer.json": "2e27bba0b0505b2b2124fa9225c9b5dda7531474",
    "chat_template.jinja": "4bba41b1eea86b9f3725ca30a89bb4656e17e25a",
    "generation_config.json": "ccb4c027399f74601d15f8a8cc6e176552f02f9f",
}


def admit(root, role):
    profile = PROFILES[role]
    weights = root / "model.safetensors"
    require(weights.stat().st_size == profile["bytes"], f"350M {role} requires {profile['dtype']} weights of the pinned size")
    with weights.open("rb") as stream:
        length, expected = profile["header"]
        require(sha256(stream.read(length)).hexdigest() == expected, f"350M {role} tensor header differs")
    params = identity(weights)
    require(params["sha256"] == profile["sha256"], f"350M {role} weights differ")
    metadata = {**SHARED_METADATA, **{name: profile[name] for name in ("config.json", "tokenizer_config.json")}}
    if role == "qad":
        metadata.update({"README.md": "be3c0c3f4c6b3316a0df37594e5ee0def3ca7635",
                         "provenance.json": "7d9a0c1f4e0eb47b936a2b6befaaa3c3f4fa93d8"})
    files = {"model.safetensors": params}
    for name, expected in metadata.items():
        path = root / name
        with path.open("rb") as stream:
            data = stream.read((16 << 20) + 1)
        require(len(data) <= 16 << 20 and sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected,
                f"350M {role} metadata differs for {name}")
        files[name] = {"path": str(path.resolve()), "bytes": len(data), "sha256": sha256(data).hexdigest()}
    return {"repo": profile["repo"], "revision": profile["revision"], "dtype": profile["dtype"],
            "tensor_count": 148, "header_sha256": profile["header"][1], "files": files}


def gguf_inventory(path):
    info = inspect_gguf_header(path, full_file=True)
    header = info["gguf"]
    require(info["file"]["matches_declared_file_size"] and header["tensor_count"] == 148
            and header["metadata"].get("general.architecture") == "lfm2", "expected complete 350M LFM2 GGUF")
    cursor = header["tensor_data_offset"]
    for tensor in sorted(header["tensors"].values(), key=lambda tensor: tensor["absolute_offset"]):
        start = tensor["absolute_offset"]
        require(start >= cursor and start % header["alignment"] == 0, "overlapping or unaligned GGUF tensor extent")
        cursor = start + tensor["nbytes"]
    return header


def payload_hash(stream, offset, size, assembled=None):
    stream.seek(offset)
    digest = sha256()
    while size:
        chunk = stream.read(min(size, 1 << 20))
        require(bool(chunk), "truncated GGUF tensor payload")
        digest.update(chunk)
        if assembled is not None:
            assembled.update(chunk)
        size -= len(chunk)
    return digest.hexdigest()


def compare_payloads(candidate, released, actual, expected):
    a, b = actual["tensors"], expected["tensors"]
    require(set(a) == set(b), "candidate and release tensor names differ")
    candidate_tensors = {}
    reconstructed = sha256()
    cursor = 0
    with candidate.open("rb") as source, released.open("rb") as target:
        for name, tensor in sorted(b.items(), key=lambda item: item[1]["absolute_offset"]):
            observed = a[name]
            for field in ("shape", "dtype", "nbytes"):
                require(observed[field] == tensor[field], f"{name} {field} differs")
            offset, size = tensor["absolute_offset"], tensor["nbytes"]
            payload_hash(target, cursor, offset - cursor, reconstructed)
            digest = payload_hash(source, observed["absolute_offset"], size, reconstructed)
            match = digest == payload_hash(target, offset, size)
            candidate_tensors[name] = {"sha256": digest, "bytes": size, "matches_release": match}
            cursor = offset + size
    return candidate_tensors, reconstructed.hexdigest()


def admit_release(path):
    reference = identity(path)
    require((reference["bytes"], reference["sha256"]) == (RELEASE_BYTES, RELEASE_SHA), "reference is not the pinned QAD Q4_0 release")
    return reference, gguf_inventory(path)


def compare(candidate, released, output):
    reference, expected = admit_release(released)
    actual, observed = identity(candidate), gguf_inventory(candidate)
    tensors, reconstructed = compare_payloads(candidate, released, observed, expected)
    fields = set(expected["metadata"]) | set(observed["metadata"])
    different = [name for name in sorted(fields) if expected["metadata"].get(name) != observed["metadata"].get(name)]
    passed = all(row["matches_release"] for row in tensors.values()) and reconstructed == RELEASE_SHA
    write(output, {"recipe_converter_revision": CONVERTER, "release_revision": RELEASE, "passed": passed,
                   "release": reference, "candidate": actual, "tensors": tensors,
                   "raw_whole_file_matches": actual["sha256"] == RELEASE_SHA,
                   "sha256_in_release_layout": reconstructed, "different_metadata_keys": different})
    require(passed, "candidate tensors or reconstructed release digest differ")


def prepare_study(teacher, released, output):
    source = admit(teacher, "teacher")
    reference, header = admit_release(released)
    template = (teacher / "chat_template.jinja").read_text(encoding="utf-8")
    metadata = header["metadata"]
    tokens = tokenizer(teacher)
    require(template == metadata["tokenizer.chat_template"] and sha256(template.encode()).hexdigest() == TEMPLATE_SHA,
            "350M teacher and QAD release chat templates differ")
    vocab = tokens.get_vocab()
    stored, kinds = metadata["tokenizer.ggml.tokens"], metadata["tokenizer.ggml.token_type"]
    require(tokens.eos_token_id == metadata["tokenizer.ggml.eos_token_id"] == 7
            and len(stored) == len(kinds) == 65_536 and len(vocab) == 64_402
            and set(vocab.values()) == set(range(len(vocab))), "350M tokenizer IDs or dimensions differ")
    require(all(stored[index] == token for token, index in vocab.items()), "350M tokenizer entries differ at a shared ID")
    require(all(stored[index] == f"[PAD{index}]" and kinds[index] == 5 for index in range(len(vocab), len(stored))),
            "350M QAD release has unexpected padded tokenizer entries")
    study = make_study(tokens, template, [
        ("350m-invoice", "extraction", "Write just the invoice code from 'Invoice N48 was paid Friday'.", "N48"),
        ("350m-count", "arithmetic", "Six birds sit on a wire and two leave. Reply with just the number remaining.", "4"),
        ("350m-delivery", "classification", "Choose exactly 'delivery' or 'payment': My shipment arrived late.", "delivery"),
        ("350m-order", "reasoning", "Rui arrived before Mae. Write just the name of the person who arrived first.", "Rui"),
    ])
    path = output / "study.json"
    write(path, study)
    write(output / "study-inputs.json", {"teacher": source, "released_qad": reference,
                                       "tokenizer": {"matched_ids": len(vocab), "unused_padding_ids": len(stored) - len(vocab)},
                                       "template_sha256": TEMPLATE_SHA, "study": identity(path)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    admission = commands.add_parser("admit")
    admission.add_argument("role", choices=PROFILES)
    admission.add_argument("snapshot", type=Path)
    admission.add_argument("output", type=Path)
    comparison = commands.add_parser("compare")
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("released", type=Path)
    comparison.add_argument("output", type=Path)
    study = commands.add_parser("prepare-study")
    study.add_argument("teacher", type=Path)
    study.add_argument("released", type=Path)
    study.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "admit":
        write(args.output, admit(args.snapshot, args.role))
    elif args.command == "compare":
        compare(args.candidate, args.released, args.output)
    else:
        prepare_study(args.teacher, args.released, args.output)


if __name__ == "__main__":
    main()
