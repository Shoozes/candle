"""Export the pinned single-w3 checkpoint without copying its replaced tensor."""

from hashlib import sha256
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from tools.lfm3.compare_probes import read_object

from .admit import SCHEMA, SOURCE_ROLE
from .contract import bind, canonical, identity, write_json
from .source import scan_shard

CANDIDATE_SHA256 = "06d7f8b112f007991a9dc9f12a179b908ce43367ea8a6d92c07ae5927e46b343"
ASSETS = {
    "config": "config.json",
    "packed": "w3.ptq1",
    "packed_manifest": "packed-manifest.json",
    "tokenizer": "tokenizer.json",
    "tokenizer_config": "tokenizer_config.json",
    "chat_template": "chat_template.jinja",
    "generation_config": "generation_config.json",
}
DENSE = "dense.bf16"
ADMISSION = "admission.json"


def export(admission, destination):
    admitted, _ = read_object(admission)
    candidate = admitted["candidate"]
    if (admitted["schema"] != SCHEMA or admitted["inputs_verified"] is not True
            or admitted["candidate_sha256"] != CANDIDATE_SHA256
            or sha256(canonical(candidate)).hexdigest() != CANDIDATE_SHA256):
        raise ValueError("expected the verified LFM3 single-w3 checkpoint admission")
    if destination.exists():
        raise ValueError(f"bundle destination already exists: {destination}")

    paths = admitted["input_paths"]
    replacement = candidate["replaced_tensor"]
    with TemporaryDirectory(dir=destination.parent, prefix=".lfm3-real-export-") as scratch:
        bundle = Path(scratch) / "bundle"
        bundle.mkdir()
        for role, name in ASSETS.items():
            source_path = Path(paths[role])
            if (source_path.is_symlink() or not source_path.is_file()
                    or source_path.stat().st_size != candidate["assets"][role]["bytes"]):
                raise ValueError(f"export asset size differs from the admission: {role}")
            shutil.copyfile(source_path, bundle / name)
            if identity(bundle / name) != candidate["assets"][role]:
                raise ValueError(f"export asset differs from the admission: {role}")
        with (bundle / DENSE).open("xb") as output:
            source = scan_shard(Path(paths["weights"]), expected=candidate["source_shard"],
                                slice_tensor=SOURCE_ROLE, retained_output=output)
            dense_bytes = output.tell()
        expected_bytes = source["file"]["bytes"] - source["header"]["bytes"] - replacement["source"]["bytes"]
        if (source["header"] != candidate["source_header"] or source["tensors"] != candidate["tensors"]
                or replacement["role"] != SOURCE_ROLE or source["slice_sha256"] != replacement["source"]["sha256"]
                or dense_bytes != expected_bytes):
            raise ValueError("source header, omitted w3 extent or retained dense bytes differ from the admission")
        write_json(bundle / ADMISSION, {
            "schema": SCHEMA, "candidate": candidate, "candidate_sha256": CANDIDATE_SHA256, "inputs_verified": True,
        })
        files = bind(bundle, (*ASSETS.values(), DENSE, ADMISSION))
        bundle.rename(destination)
    return {"bundle": str(destination.resolve()), "candidate_sha256": CANDIDATE_SHA256,
            "artifact_bytes": sum(record["bytes"] for record in files.values()), "files": files}
