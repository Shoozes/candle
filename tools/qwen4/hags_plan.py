"""Freeze or verify two pending Windows scheduling controls. No launch path."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import UUID

import build_dma_observer as builder
import dma_copy as dma
from eval_packet import json_value
from intake import require
from wddm_sensor import digest


ROOT = Path(__file__).resolve().parent
ARMS = ("hags-on", "hags-off")
PENDING = "PENDING_SEPARATE_APPROVAL_NO_EXECUTION"
THRESHOLDS = dict(warm_ttft_ms=20000, native_median_decode_tps=30, max_peak_job_bytes=20 << 30,
                  min_free_mib=2048, max_cleanup_s=15, expected_cases=12, decisions=91, launches=3)
LIMITS = dict(model=False, activation=False, attempts_spent=0, if_approved_max_attempts=1,
              repetitions=0, retries=0, max_worker_seconds=45, max_worker_members=1,
              host_min_bytes=22 << 30, before_free_mib=21504, min_free_mib=2048, max_job_bytes=20 << 30,
              max_release_ms=15000, after_free_strictly_above_before_minus_mib=1024,
              unrelated_work_unchanged=True, quiet_window=False, settings_changes=False,
              benchmark_timing_credit=False)
# The old host only seals nine files and cannot acknowledge this checkpoint.
REPLACED = {"trace.exe", "trace.cpp", "queue.h", "pending_native.py"}
SOURCES = (*builder.SOURCES, "dma_copy.py", "hags_plan.py", "hags_compare.py",
           "test_hags_compare.py", "test_dma_observer.py", "test_dma_copy.py")
PROTOCOL = dict(
    evidence=list(dma.FILES), prefix="P before dispatch, X then drain and join",
    outer_seal="comparison-seal.json", reader_seal="seal.json",
    fresh_binding=["os", "driver", "gpu", "physical", "luid", "engines", "capabilities", "nonce"],
    checkpoint=["dxg.jsonl", "supplement.jsonl", "dma.jsonl"],
    control="one isolated first HtoD, DtoH for integrity only", bytes=dma.cuda.SIZE,
    normal_activities=12, query_attempts=1, clock_ms=30, max_clock_reads=65536,
    windows_rounds=2049, windows_round_trip_bytes=256 << 10,
    order=list(ARMS), capture_authorized=False, independent_gpu_timing_required=True,
    approval="Require a reviewed supervisor and fresh explicit approval bound to the exact arm "
             "and pair digests before any capture. Do not reuse the nine-file launcher.",
    stop="Stop on admission, identity, control, loss, drain or release failure, or if the on "
         "arm supplies the execution witness. No retries.",
    off_condition="Only after a complete on control lacks CUDA execution evidence and a separately "
                  "approved setting change and restart. Recheck the effective mode and session.",
    rollback="Record the original effective mode. After any change, including on failure, release "
             "owned resources, restore the original setting, restart, verify adapter, driver, "
             "effective flag and desktop. Hold if restoration is unverified.")


def wire(value):
    """Keep booleans and integer tags distinct throughout the freeze."""
    return (json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()


def read_pin(path, expected):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"changed {path.name}")
    return json_value(raw)


def _dependencies(template, receipt, folder):
    base = read_pin(*template)
    proof = read_pin(*receipt)
    require(base["schema"] == "candle.qwen4.paired-copy.proposal.v1" and base["state"] == PENDING
            and Path(base["root"]) == ROOT.parents[1] == Path(proof["root"])
            and proof["result"] == "PASS_OFFLINE_OBSERVER_ONLY"
            and proof["repo"] == "Shoozes/candle", "wrong comparison inputs")
    control = base["control"]
    spec, caps = control["wddm"], control["capabilities"]
    require(control["mode"] == "cuda-copy-13.3" and control["driver"] == "621.47"
            and control["inference"] is control["formal_authorized"] is False
            and wire(control["retries"]) == wire(0) and "activation" not in control
            and base["qualification"]["required"] == THRESHOLDS["launches"]
            and base["qualification"]["eligible_launches"] == 0
            and wire(control["paired"]) == wire(dict(target="first-HtoD", node=4, version=1))
            and wire(base["limits"]) == wire(LIMITS) and wire(control["thresholds"]) == wire(THRESHOLDS)
            and wire(caps) == wire(dict(wddm=3200, capabilities=11, hardware_scheduling_supported=True,
                                       hardware_scheduling_enabled=True))
            and control["gpu"] == "GPU-" + str(UUID(control["gpu"].removeprefix("GPU-")))
            and spec["physical"] == 0 and len(spec["engines"]) == 15 and spec["engines"][4] == "copy"
            and Path(control["probe"]).name == "cuda_copy_probe.exe"
            and Path(control["cupti"]).name == "cupti64_2026.2.0.dll", "changed control or LTS limits")
    require(base["environment"]["version"] == sys.version
            and Path(base["environment"]["python"]) == Path(sys.executable), "changed Python")
    pins = control["pins"]
    require(len(pins) == 46 and {Path(p).name for p in pins} >= REPLACED and
            Path(spec["observer"]).name == "trace.exe", "wrong predecessor inventory")
    for path, value in pins.items():
        require(digest(path) == value, f"changed predecessor {Path(path).name}")
    pins = {p: h for p, h in pins.items() if Path(p).name not in REPLACED}
    control["pins"] = pins
    require(all(str(Path(p)) in pins for p in (control["runner"], control["cupti"], control["probe"],
            control["clock"], control["bookend"], spec["nvml"], *control["windows_images"])),
            "unbound worker dependency")

    directory = receipt[0].parent / "native"
    build = directory / "build.json"
    require(Path(proof["build"]["path"]) == build, "wrong observer root")
    meta = read_pin(build, proof["build"]["sha256"])
    require(meta["schema"] == "candle.qwen4.dma-observer.v1"
            and meta["common_object"] == proof["object_sha256"]
            and proof["native"]["executed_link"] == "inert.exe"
            and proof["native"]["hardware_fixture"]["match"] is True
            and meta["binaries"] == proof["binaries"] and set(meta["sources"]) == set(builder.SOURCES)
            and meta["filter_ids"] == list(builder.EVENTS) and meta["keywords"] == dma.pair.KEYWORDS
            and meta["capture_authorized"] is meta["timing_valid"] is False, "wrong observer build")
    for name, functions in (("dma_observer.exe", list(builder.ETW)), ("inert.exe", [])):
        binary = meta["binaries"][name]
        require(binary["trace_imports"] == functions and digest(directory / name) == binary["sha256"],
                "wrong observer binary or link")
    spec["observer"] = str(directory / "dma_observer.exe")
    pins[spec["observer"]] = meta["binaries"]["dma_observer.exe"]["sha256"]
    pins[str(build)] = proof["build"]["sha256"]
    for name in SOURCES:
        path = ROOT / name
        value = digest(path)
        if name in builder.SOURCES:
            require(value == meta["sources"][name], f"observer source drift {name}")
        if name in ("dma_copy.py", "test_dma_observer.py"):
            require(value == proof["source_sha256"]["tools/qwen4/" + name], "DMA source drift")
        pins[str(path)] = value
    provider = proof["metadata_only"]["original"]
    os_version = read_pin(Path(provider["path"]), provider["sha256"])["os"]
    require(os_version == ".".join(map(str, (*sys.getwindowsversion()[:3], 0))), "changed Windows build")
    # The observed LUID belongs to the old boot. Neither arm inherits a session.
    spec["luid"] = None
    # Preserve the exact isolated transfer and bookends, without the old
    # activation path or its hardware-only evidence instructions.
    worker_steps = base["steps"][4:6]
    require(len(worker_steps) == 2 and "128 MiB async HtoD" in worker_steps[0]
            and "normal CUPTI flush" in worker_steps[1], "missing isolated transfer protocol")
    arms = {}
    for arm in ARMS:
        profile = deepcopy(control)
        if arm == "hags-off":
            profile["paired"]["version"] = 2
            profile["capabilities"].update(hardware_scheduling_enabled=False,
                                           capabilities=caps["capabilities"] & ~2)
        output = folder.with_name(folder.name + "-" + arm + "-capture")
        arms[arm] = dict(schema="candle.qwen4.hags-plan.v1", arm=arm, state=PENDING,
                         source_base=proof["head"], predecessor=template[1], observer_receipt=receipt[1],
                         os=os_version, environment=dict(base["environment"]), control=profile,
                         worker_steps=list(worker_steps), qualification=dict(base["qualification"]),
                         limits=dict(LIMITS), protocol=deepcopy(PROTOCOL), future_output=str(output))
    return arms


def _index(template, receipt, arms):
    return dict(schema="candle.qwen4.hags-pair.v1", state=PENDING,
                template=[str(template[0]), template[1]], receipt=[str(receipt[0]), receipt[1]],
                plans={arm: sha256(wire(arms[arm])).hexdigest() for arm in ARMS})


def freeze(folder, template, receipt):
    """Write once, with the pair index last. Never reuse a partial freeze."""
    arms = _dependencies(template, receipt, folder)
    require(not any(Path(plan["future_output"]).exists() for plan in arms.values()), "occupied output")
    index = _index(template, receipt, arms)
    folder.mkdir()
    for arm in ARMS:
        with (folder / (arm + ".pending.json")).open("xb") as f:
            f.write(wire(arms[arm]))
    with (folder / "pair.json").open("xb") as f:
        f.write(wire(index))
    return sha256(wire(index)).hexdigest()


def check(folder, expected):
    """Independently reconstruct both proposals from the pinned inputs."""
    index = read_pin(folder / "pair.json", expected)
    for arm in ARMS:
        read_pin(folder / (arm + ".pending.json"), index["plans"][arm])
    template, receipt = [(Path(index[key][0]), index[key][1]) for key in ("template", "receipt")]
    arms = _dependencies(template, receipt, folder)
    require(wire(index) == wire(_index(template, receipt, arms)), "changed comparison index")
    for name, plan in arms.items():
        require((folder / (name + ".pending.json")).read_bytes() == wire(plan), "changed " + name)
    return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("freeze")
    verify = sub.add_parser("check")
    for opt in (make, verify):
        opt.add_argument("folder", type=Path)
    for name in ("template", "receipt"):
        make.add_argument("--" + name, type=Path, required=True)
        make.add_argument("--" + name + "-sha256", required=True)
    verify.add_argument("--pair-sha256", required=True)
    args = parser.parse_args()
    path = args.folder.resolve()
    try:
        if args.action == "freeze":
            pin = freeze(path, (args.template.resolve(), args.template_sha256),
                         (args.receipt.resolve(), args.receipt_sha256))
        else:
            pin = args.pair_sha256
        proposals = check(path, pin)
        print(json.dumps(dict(pair=pin, state=PENDING, plans={a: sha256(wire(p)).hexdigest()
                         for a, p in proposals.items()}, pins=len(proposals[ARMS[0]]["control"]["pins"]))))
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        parser.error(f"freeze refused ({exc})")
