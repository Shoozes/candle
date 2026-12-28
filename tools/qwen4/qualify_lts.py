"""Qualify one frozen GSQ-RCO worker at a time on a reviewed Windows RTX 4090.

Usage and immutable input manifest are documented in docs/qwen4/RESIDENT_CUDA.md.
Only a completed launch with clean postflight can deliver a result.
"""

import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import threading
import time

import psutil

import resident_experts as check
import wddm_timing
from eval_packet import json_value
from intake import require, sha256
from lts_worker import NativeWorker
from single_worker import Busy, job_runner
from wddm_sensor import DedicatedMemory, nvml_sampler, pair_identity


PHASES = ("cancel", "recovery", "suite1", "suite2", "suite3", wddm_timing.DIAGNOSTIC)
FLAGS = check.resident_flags("combined1024", "candidate")
HOST_MIN = 22 << 30
GPU_MIN = 21504
WALL_LIMIT = 3600
PACKET = "699eab854689e2a464edabc8facfe54271a17f523ee082a357d9a7276cb15328"


def save(path, record):
    with path.open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def gpu_info(uuid):
    command = ["nvidia-smi", "-i", uuid, "--query-gpu=uuid,name,driver_version,utilization.gpu",
               "--format=csv,noheader,nounits"]
    result = subprocess.check_output(command, timeout=3, text=True)
    identity, name, driver, utilization = result.strip().split(", ")
    require(identity == uuid and name == "NVIDIA GeForce RTX 4090", "wrong GPU")
    return driver, int(utilization)


def _observed_processes(ids, before, reviewed, bound, *, pair=None, history=None, accepted=None,
                        windows=None):
    """Bracket the NVIDIA sample and image lookups with native creation times."""
    observed = wddm_timing.process_times()
    specific = {Path(row["path"]) for row in bound}
    pinned_pids = {row["pid"] for row in bound}
    candidates = {}
    for pid in sorted(ids):
        row = dict(pid=pid, before=before.get(pid), born=observed.get(pid))
        candidates[pid] = row
        try:
            proc = psutil.Process(pid)
            path = Path(proc.exe())
            row.update(path=str(path), created=proc.create_time())
            if pair and path == Path(pair):
                row.update(pair_identity(proc, str(path), observed))
                row["parent_before"] = before.get(row["parent"])
                continue
            if pair and pid in history:
                row["error"] = "Playwright PID changed image"
                continue
            if path in reviewed and path not in specific and pid not in pinned_pids:
                continue
            parent = proc.ppid()
            row.update(parent=parent, parent_before=before.get(parent), parent_born=observed.get(parent))
            row["parent_path"] = psutil.Process(parent).exe()
            if not path.is_absolute() or not Path(row["parent_path"]).is_absolute():
                row["error"] = "missing image"
        except (psutil.Error, OSError) as exc:
            row["error"] = type(exc).__name__

    # Snapshot all identities before hashing any unreviewed image.
    after = wddm_timing.process_times()
    desktop, refused = {}, []
    for pid, row in candidates.items():
        row["after"] = after.get(pid)
        stable = bool(row["born"]) and row["before"] == row["born"] == row["after"]
        approved = False
        if "parent" in row:
            row["parent_after"] = after.get(row["parent"])
            stable = (stable and bool(row["parent_born"]) and row["parent_born"] < row["born"]
                      and row["parent_before"] == row["parent_born"] == row["parent_after"])
            if pair and Path(row["path"]) == Path(pair):
                approved = (stable and "error" not in row and pid not in pinned_pids
                            and wddm_timing.match_pair(row, pair, history))
                if approved:
                    accepted.append(row)
            else:
                approved = "error" not in row and stable and any(
                    all(row[key] == item[key] for key in ("pid", "born", "parent", "parent_born"))
                    and all(Path(row[key]) == Path(item[key]) for key in ("path", "parent_path"))
                    for item in bound)
                if approved and windows is not None:
                    windows.append(row)
        elif "error" not in row:
            approved = stable and Path(row["path"]) in reviewed
        if approved:
            desktop[pid] = [row["path"], row["created"]]
        else:
            row["stable"] = stable and "error" not in row
            refused.append(row)
    return desktop, refused


def _save_refusal(directory, samples, rows, sampler):
    """File hashes are for subsequent review only. They cannot admit a PID."""
    for row in rows:
        if not row["stable"]:
            continue
        for key in ("path", "parent_path"):
            try:
                row[key + "_sha256"] = digest(row[key])
            except OSError as exc:
                row[key + "_error"] = type(exc).__name__
    final = wddm_timing.process_times()
    for row in rows:
        if row["stable"]:
            row.update(final=final.get(row["pid"]), parent_final=final.get(row["parent"]))
            row["stable"] = (row["final"] == row["born"] and row["parent_final"] == row["parent_born"]
                             and "path_sha256" in row and "parent_path_sha256" in row)
    save(directory / "admission-processes.json",
         dict(owner=digest(directory / "owner.json"), sample_index=len(samples) - 1,
              refusal=digest(directory / "admission-refused.json"), processes=rows, sampler=sampler.binding))


def admit(plan, directory, sampler):
    """Recheck the exact desktop executables and freeze current identities per launch."""
    reviewed = {Path(row["path"]): row["sha"] for row in plan["desktop"]}
    for path, expected in reviewed.items():
        require(digest(path) == expected, f"desktop identity changed {path}")
    shared = wddm_timing.diagnostic(plan, directory.name)
    clients = wddm_timing.windows_clients(plan, shared)
    bound = plan["wddm"].get("instances", []) if shared else clients
    for row in bound:
        for key in ("path", "parent_path"):
            path = row[key]
            require(Path(path).is_absolute() and digest(path) == plan["pins"].get(path),
                    "unbound desktop process")
    start = time.monotonic()
    marker = None
    samples = []
    capture = shared != wddm_timing.SHARED_V2
    pair = plan["wddm"].get("playwright_pair") if shared == wddm_timing.SHARED else None
    if pair:
        require(digest(pair) == wddm_timing.PLAYWRIGHT_SHA256, "changed Playwright image")
    pair_samples, history, observations = [], {}, []
    refused = []
    while time.monotonic() - start < 240:
        driver, utilization = sampler.info()
        require(driver == plan["driver"], "NVIDIA driver changed")
        before = wddm_timing.process_times() if capture else None
        free, ids = sampler.sample()
        if capture:
            accepted, windows = [], []
            desktop, refused = _observed_processes(ids, before, reviewed, bound, pair=pair,
                                                   history=history, accepted=accepted,
                                                   windows=windows if clients else None)
            pair_samples.append(accepted)
            if clients:
                observations.append(windows)
        else:
            desktop = {}
            births = wddm_timing.process_times() if bound else {}
            for pid in ids:
                try:
                    proc = psutil.Process(pid)
                    path = Path(proc.exe())
                    if path in reviewed or any(
                        row["pid"] == pid and Path(row["path"]) == path and births.get(pid) == row["born"]
                        and proc.ppid() == row["parent"] and births.get(row["parent"]) == row["parent_born"]
                        and Path(psutil.Process(row["parent"]).exe()) == Path(row["parent_path"]) for row in bound
                    ):
                        desktop[pid] = [str(path), proc.create_time()]
                except psutil.Error:
                    pass
        ram = psutil.virtual_memory().available
        now = time.monotonic()
        unknown = sorted(ids - desktop.keys())
        samples.append([now - start, free, utilization, ram, unknown])
        if not wddm_timing.admitted_sample(free, utilization, ram, unknown, shared):
            break  # One continuous observation, never search for a quieter interval.
        if clients:
            if len(windows) != len(clients):
                break
            wddm_timing.check_windows_sample(clients, windows)
        if marker is None:
            marker = now
        elif now - marker >= 15:
            report = dict(samples=samples, driver=driver, desktop=desktop, sampler=sampler.binding)
            if clients:
                report["windows_clients"] = observations
            if pair:
                report["pairs"] = pair_samples
            report["observation_s" if shared else "quiet_s"] = now - marker
            save(directory / "admission.json", report)
            return free, desktop
        time.sleep(1)
    save(directory / "admission-refused.json", samples)
    if clients:
        save(directory / "admission-windows.json",
             dict(windows_clients=observations, refusal=digest(directory / "admission-refused.json")))
    if refused:
        _save_refusal(directory, samples, refused, sampler)
    raise RuntimeError("RTX 4090 admission refused" if shared else "no clean 15-second RTX 4090 admission")


class Monitor:
    def __init__(self, worker, before, desktop, memory=None, *, sampler=None, clients=None):
        self.worker = worker
        self.before = before
        self.desktop = desktop
        self.memory = memory
        self.sampler = sampler
        self.clients = clients
        self.observations = []
        if memory:
            self.charge = dict(pid=worker.process.pid, luid=memory.luid, physical=memory.physical, readings=[])
        self.samples = []
        self.errors = set()
        self.done = threading.Event()
        self.last = time.monotonic()

    def sample(self):
        if self.clients:
            before = wddm_timing.process_times()
        free, pids = (self.sampler.sample() if self.sampler is not None
                      else check.gpu_sample(self.worker.slot))
        if self.clients:
            windows = []
            _observed_processes(pids.intersection(row["pid"] for row in self.clients),
                                before, {}, self.clients, windows=windows)
            self.observations.append(windows)
            try:
                wddm_timing.check_windows_sample(self.clients, windows)
            except ValueError:
                self.errors.add("Windows client identity changed")
        if self.memory:
            reading = []
            if "error" not in self.charge:
                try:
                    reading = self.memory.sample(self.worker.process.pid)
                except (OSError, TypeError, ValueError) as exc:
                    # Keep the independent reserve monitor running on sensor failure.
                    self.charge["error"] = str(exc)
                    self.errors.add("missing worker memory telemetry")
        now = time.monotonic()
        if self.memory:
            self.charge["readings"].append([now, *reading])
        if now - self.last > 5:
            self.errors.add("GPU sampling gap")
        self.last = now
        for pid in pids.intersection(self.desktop):
            try:
                if psutil.Process(pid).create_time() != self.desktop[pid][1]:
                    self.errors.add("desktop PID recycled")
            except psutil.Error:
                self.errors.add("desktop identity lost")
        self.samples.append([now, free, sorted(pids - self.desktop.keys())])
        return free, pids

    def watch(self):
        while not self.done.is_set():
            try:
                free, _ = self.sample()
                if free < 2048 or time.monotonic() > self.worker.deadline:
                    self.errors.add("running reserve or deadline violated")
                    self.worker.api.TerminateJobObject(self.worker.job, self.worker.runner.JOB_TIMEOUT_EXIT_CODE)
                    return
            except (ValueError, OSError, subprocess.SubprocessError):
                self.errors.add("missing GPU telemetry")
            self.done.wait(0.9)

    @contextmanager
    def observe(self):
        thread = threading.Thread(target=self.watch)
        thread.start()
        try:
            yield
        finally:
            self.done.set()
            thread.join()

    def postflight(self, job=None, spec=None):
        worker = self.worker
        pid = worker.process.pid
        count = len(self.samples)
        while True:
            free, ids = self.sample()
            if pid not in ids and free > self.before - 1024:
                break
            if time.monotonic() - worker.closing >= worker.runner.CLEANUP_WAIT_SECONDS:
                break
            time.sleep(0.1)
        elapsed = time.monotonic() - worker.closing
        self.errors.update(check.gpu_timing_errors(self.before, self.samples, count, {pid}))
        released = (elapsed <= worker.runner.CLEANUP_WAIT_SECONDS and pid not in ids
                    and free > self.before - 1024)
        if not released:
            self.errors.add("GPU release unverified")
        # owned_release is the historical combined gate, including board headroom.
        timing = dict(before_mib=self.before, after_mib=free, owned_release=released,
                      samples=self.samples, count=count,
                      minimum_free_mib=min(s[1] for s in self.samples), release_ms=1000*elapsed,
                      timing_valid=not self.errors, reasons=sorted(self.errors))
        if self.sampler is not None:
            timing["sampler"] = self.sampler.binding
        if self.clients:
            timing["windows_clients"] = self.observations
        if self.memory:
            timing["worker_memory"] = self.charge
            if count and job and job.get("cleanup"):
                try:
                    timing["release"] = wddm_timing.release_evidence(job, timing, spec)
                except (KeyError, TypeError, ValueError) as exc:
                    # Preserve the raw observations even when the binding fails.
                    timing["release_error"] = str(exc)
            if not timing.get("release", {}).get("worker_vram", {}).get("verified"):
                self.errors.add("worker VRAM release unverified")
                timing.update(timing_valid=False, reasons=sorted(self.errors))
        return timing


def checked_inputs(folder, plan):
    for path, expected in plan["pins"].items():
        require(digest(path) == expected, f"input changed {path}")
    for path, record in plan["assets"].items():
        stat = Path(path).stat()
        require(stat.st_size == record["size"] and stat.st_mtime_ns == record["modified_ns"],
                f"asset changed {path}")
    # Native open authenticates both complete GGUFs on every fresh launch.
    for key in ("vocab", "config", "runner"):
        path = Path(plan[key])
        require(digest(path) == plan["assets"][path.as_posix()]["sha256"], f"wrong {key}")
    refs = list(check.reference(Path(plan["cpu"])))
    raw = check.requests(refs)
    require(len(refs) == 12 and sha256(raw) == PACKET and raw == (folder / "requests.jsonl").read_bytes(),
            "wrong CPU references or packet")
    return refs


def check_expert_graph(row, previous):
    """The frozen prompts have no one-row prefill tails. Count only decode."""
    fields = {"primers", "captures", "launches", "replays", "setup_us"}
    graph = row.get("expert_graph")
    require(isinstance(graph, dict) and set(graph) == {"before", "first", "total"},
            "missing expert graph snapshots")
    for stats in graph.values():
        require(isinstance(stats, dict) and set(stats) == fields
                and all(type(v) is int and v >= 0 for v in stats.values()), "invalid graph counters")
    before = graph["before"]
    require(before == (previous if previous is not None else dict.fromkeys(fields, 0)),
            "discontinuous graph counters")
    steps = len(row["generated_token_ids"])
    require(steps >= 3, "insufficient graph coverage")
    for stage in ("first", "total"):
        end = graph[stage]
        layers = 40 if previous is None and stage == "first" else 0
        launches = 40 * steps - layers
        require(end["primers"] - before["primers"] == end["captures"] - before["captures"] == layers
                and end["launches"] - before["launches"] == launches
                and end["replays"] - before["replays"] == launches - layers
                and (end["setup_us"] > 0 if layers else end["setup_us"] == before["setup_us"]),
                f"expert graph work differs at {stage}")
        before = end
    return graph["total"]


def operation(worker, packet, refs, cancel, recording=None, *, slots=None, after_reply=None, graph=False):
    previous = None
    rows = []
    for index, (name, case, cpu, _) in enumerate(refs):
        def read(index=index):
            raw = packet.read_bytes()
            require(sha256(raw) == PACKET, "packet changed")
            return raw.splitlines(keepends=True)[slots[index] if slots else index]

        if recording:
            recording.mark("request", index=index, wire=sha256(read()), ids=case["ids"])
        ticket = worker.begin(read, case["ids"])
        expected = cpu["generated_token_ids"] + [cpu["stop_token"]]
        if cancel:
            try:
                worker.begin(lambda: require(False, "busy request was read"), case["ids"])
            except Busy:
                worker.events.append("busy_rejected")
            else:
                raise RuntimeError("second request admitted")
        first = worker.first_token(ticket)
        if cancel:
            require(first == expected[0] and worker.process.poll() is None, "no live first token")
            worker.abort(ticket)
            require([event["token_id"] for event in worker.sequence[1:]] ==
                    expected[:len(worker.sequence)-1], "unbound provisional decisions")
            try:
                worker.finish(ticket, len(expected), lambda _: True)
            except ValueError as exc:
                require(str(exc) == "stale or cancelled result", "unexpected cancellation failure")
                worker.events.append("late_delivery_rejected")
            else:
                raise RuntimeError("cancelled delivery accepted")
            return rows

        def validate(row):
            nonlocal previous
            counts = check.check_request(case, cpu, row, flags=FLAGS)
            previous = check.check_dispatch(row, previous, counts)
            if graph:
                check_expert_graph(row, rows[-1]["expert_graph"]["total"] if rows else None)
            else:
                require("expert_graph" not in row, "unrequested expert graph")
            return (row["shard_authentication_ms"] > 0) == (index == 0)

        row = worker.finish(ticket, len(expected), validate)
        if recording:
            recording.mark("validated", trace=worker.traces[-1])
        if after_reply:
            after_reply()
        rows.append(row)
        print(f"{name} verified {len(expected)} decisions, TTFT {worker.traces[-1]['ttft_ms']:.1f} ms, "
              f"decode {row['long_context']['decode_tokens_per_second']:.2f} tok/s", flush=True)
    worker.shutdown()
    return rows


def score(rows, traces):
    """Cold launch is separate. The frozen throughput gate uses native decode steps."""
    require(len(rows) == len(traces) == 12 and all(t["ttft_ms"] > 0 for t in traces),
            "incomplete timing suite")
    warm = median(t["ttft_ms"] for t in traces[1:])
    rate = median(row["long_context"]["decode_tokens_per_second"] for row in rows)
    return dict(cold_launch_ms=traces[0]["from_launch_ms"], cold_request_ms=traces[0]["ttft_ms"],
                median_warm_ms=warm, median_decode_tps=rate,
                median_instrumented_tps=median(t["decode_wall_tps"] for t in traces),
                within_targets=warm <= 20000 and rate >= 30)


def command(plan):
    graph = []
    if "expert_graph" in plan:
        require(plan["expert_graph"] is True and plan.get("diagnostic") == wddm_timing.SHARED
                and "cupti_copy" not in plan, "expert graph requires an unprofiled shared diagnostic")
        graph = ["--gguf-expert-graph"]
    return [plan["exe"], *FLAGS, *graph, "--inputs", str(Path(plan["config"]).parent.parent),
            "--vocab", plan["vocab"], "--requests-jsonl", "-", "--gguf-dir", plan["weights"],
            "--gguf-gsq-rco", "--gguf-context", "6144", "--gguf-long", "--max-new-tokens", "32",
            "--verify-reset", "--trace-request-context", "--trace-request-events"]


def run(folder, plan_sha, phase):
    raw = (folder / "plan.json").read_bytes()
    require(sha256(raw) == plan_sha, "plan changed")
    plan = json_value(raw)
    shared = wddm_timing.diagnostic(plan, phase)
    require("cupti_copy" not in plan or shared, "profiling cannot qualify an LTS launch")
    previous = None
    for earlier in (() if shared else PHASES[:PHASES.index(phase)]):
        output = folder / earlier / "result.json"
        report = json_value(output.read_bytes())
        require(report["phase"] == earlier and report["plan"] == plan_sha
                and report["previous"] == previous and report["cleanup_verified"] is True
                and report["functional"] is True, "prior phase failed or stale")
        for filename, expected in report["evidence"].items():
            require(digest(output.parent / filename) == expected, "prior evidence changed")
        previous = digest(output)
    refs = checked_inputs(folder, plan)
    require(digest(plan["exe"]) == plan["exe_sha256"], "wrong native build")
    runner = job_runner(plan["runner"])
    directory = folder / phase
    directory.mkdir()
    measured = shared or phase.startswith("suite")
    if shared:
        refs = [refs[i] for i in wddm_timing.SLOTS]
        for i, reference in zip(wddm_timing.SLOTS, refs, strict=True):
            name, case, cpu, _ = reference
            entry = plan["cases"][i]
            require(entry["name"] == name and entry["tokens"] == case["n"] and entry["ids"] == case["ids"]
                    and entry["decisions"] == len(cpu["logits_sha256"])
                    and entry["wire"] == sha256(check.requests([reference])),
                    "diagnostic CPU reference changed")
        require(plan["argv"] == command(plan), "diagnostic command changed")
    elif not measured:
        refs = refs[:1]
    cancel = phase == "cancel"
    cli = command(plan)
    overrides = dict(CUDA_VISIBLE_DEVICES=plan["gpu"], HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                     RAYON_NUM_THREADS="8", RUST_TEST_THREADS="1")
    worker = NativeWorker(runner, plan["gpu"], directory)
    job = dict(owner_pid=os.getpid(), owner_created=psutil.Process().create_time(),
               owner_executable=psutil.Process().exe(), command=cli, env=overrides, plan=plan_sha,
               phase=phase, output=str(directory), endpoints=[], started=runner.utc_now(),
               timeout_seconds=WALL_LIMIT, shutdown="stdin EOF, bounded owned Job termination",
               track_worker_memory=True)
    save(directory / "owner.json", job)
    require(plan.get("wddm"), "a bound WDDM adapter is required for worker memory")
    capture = wddm_timing.recorder(directory, plan) if measured else nullcontext()
    with DedicatedMemory(plan["gpu"], plan["wddm"]) as memory, capture as recording, \
            nvml_sampler(plan, recording) as sampler:
        rows, timing = launch_job(plan, job, worker, refs, cancel, recording, sampler, memory)
    if measured:
        try:
            proof = wddm_timing.verify(directory, plan, job, timing)
        except (ValueError, KeyError, OSError, TypeError, StopIteration, IndexError, OverflowError) as exc:
            # A timing exclusion never changes the numerical result.
            proof = dict(timing_valid=False, reasons=sorted(set(timing["reasons"]) |
                                                           {f"incomplete WDDM evidence: {exc}"}))
        save(directory / "wddm.json", proof)
        timing.update(timing_valid=proof["timing_valid"], reasons=proof["reasons"])
        save(directory / "timing.json", timing)
        if shared:
            require("dxg" in proof and not proof["timing_valid"], "incomplete shared diagnostic evidence")
            if "cupti_copy" in plan:
                from cupti_worker import verify

                activity = verify(directory, plan, job, proof, timing["before_mib"])
                save(directory / "cupti.json", activity)
    finish_phase(folder, plan, plan_sha, phase, previous, worker, job, rows, refs, timing)


def launch_job(plan, job, worker, refs, cancel, recording, sampler, memory=None):
    directory = worker.directory
    runner = worker.runner
    cli, overrides = job["command"], job["env"]
    profile = "cupti_copy" in plan
    after_reply = None
    if profile:
        import cupti_worker

        require(recording is not None and not cancel, "missing copy observer")
        cupti_worker.environment(plan, job, directory)

        def after_reply():
            images = cupti_worker.loaded(worker.process.pid, plan)
            require(job.setdefault("cupti_loaded", images) == images
                    and all(plan["pins"][p] == h for p, h in images.items()), "profiler changed")

    monitor = None
    try:
        with worker:
            before, desktop = admit(plan, directory, sampler)
            require(digest(plan["exe"]) == plan["exe_sha256"], "binary changed during admission")
            limits = runner.query_job_limits(worker.api, worker.job)
            require(limits.JobMemoryLimit == 20 << 30 and limits.BasicLimitInformation.ActiveProcessLimit == 1
                    and limits.BasicLimitInformation.LimitFlags & runner.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
                    "wrong Job limits")
            job.update(available_before=runner.query_available_physical_memory(worker.api)[1],
                       max_processes=1, memory_limit=limits.JobMemoryLimit)
            require(job["available_before"] >= HOST_MIN, "host admission changed")
            if recording:
                try:
                    wddm_timing.before_launch(recording, plan, before)
                except (ValueError, OSError, TypeError, KeyError, StopIteration, IndexError, OverflowError) as exc:
                    save(directory / "wddm-refused.json", dict(reason=str(exc), plan=job["plan"],
                                                               nonce=recording.nonce))
                    raise
                recording.mark("launch", plan=job["plan"], phase=job["phase"],
                               admission=digest(directory / "admission.json"))
            child_env = dict(os.environ, **overrides)
            if profile:
                child_env.update(cupti_worker.environment(plan, job, directory))
            worker.launch(cli, child_env, time.monotonic() + WALL_LIMIT)
            job.update(members=worker.members, launched=runner.utc_now())
            save(directory / "launch.json", job)
            if recording:
                recording.mark("assigned", member=worker.members[0], launch=digest(directory / "launch.json"),
                               born=wddm_timing.worker_birth(worker.process.pid))
            print(job["phase"], "assigned", worker.process.pid, "free MiB", before, flush=True)
            clients = wddm_timing.windows_clients(plan, wddm_timing.diagnostic(plan, directory.name))
            monitor = Monitor(worker, before, desktop, memory, sampler=sampler, clients=clients)
            try:
                with monitor.observe():
                    slots = wddm_timing.SLOTS if job["phase"] == wddm_timing.DIAGNOSTIC else None
                    rows = operation(worker, directory.parent / "requests.jsonl", refs, cancel, recording,
                                     slots=slots, after_reply=after_reply, graph=plan.get("expert_graph", False))
            finally:
                peak = runner.query_job_limits(worker.api, worker.job)
                job.update(peak_job_bytes=peak.PeakJobMemoryUsed, peak_process_bytes=peak.PeakProcessMemoryUsed)
    finally:
        job.update(events=worker.events, traces=worker.traces, cleanup=worker.cleanup,
                   available_after=psutil.virtual_memory().available, ended=runner.utc_now())
        if profile and (directory / cupti_worker.LOG).is_file():
            job["cupti_sha256"] = digest(directory / cupti_worker.LOG)
        save(directory / "job.json", job)
        if monitor:
            if worker.closing is not None:
                timing = monitor.postflight(job, plan.get("wddm"))
            else:
                timing = dict(samples=monitor.samples, timing_valid=False, reasons=["missing closure"])
            if recording:
                save(directory / "smi.json", timing)
                recording.mark("cleanup", job=digest(directory / "job.json"), smi=digest(directory / "smi.json"))
            else:
                save(directory / "timing.json", timing)
    return rows, timing


def finish_phase(folder, plan, plan_sha, phase, previous, worker, job, rows, refs, timing):
    directory = worker.directory
    cancel = phase == "cancel"
    if plan.get("wddm"):
        require(timing.get("release") == wddm_timing.release_evidence(job, timing, plan["wddm"])
                and timing["release"]["worker_vram"]["verified"], "unverified worker VRAM release")
    require(worker.job is None and not worker.cleanup["active_after_wait"]
            and worker.cleanup["pipes_closed"] and worker.cleanup["process_handle_closed"]
            and job["available_after"] >= HOST_MIN and 0 < job["peak_job_bytes"] <= worker.memory_bytes
            and worker.cleanup["release_ms"] <= 15000 and timing["release_ms"] <= 15000
            and timing["owned_release"] and "GPU worker unobserved" not in timing["reasons"]
            and "running reserve or deadline violated" not in timing["reasons"]
            and timing["minimum_free_mib"] >= 2048, "unclean worker or GPU release")
    checked_inputs(folder, plan)
    require(digest(plan["exe"]) == plan["exe_sha256"] and digest(folder / "plan.json") == plan_sha,
            "pins changed during execution")
    result = dict(phase=phase, plan=plan_sha, previous=previous, cleanup_verified=True, functional=True,
                  accepted=len(rows), peak_job_bytes=job["peak_job_bytes"], release_ms=timing["release_ms"],
                  minimum_free_mib=timing["minimum_free_mib"], timing_valid=timing["timing_valid"],
                  timing_reasons=timing["reasons"], decisions=sum(len(row["logits_sha256"]) for row in rows))
    if "release" in timing:
        result["release"] = timing["release"]
    if cancel:
        require(worker.cancelled and not rows and worker.index == 0
                and "late_delivery_rejected" in worker.events and "busy_rejected" in worker.events
                and worker.cleanup["exit_code"] == (worker.runner.JOB_TIMEOUT_EXIT_CODE
                                                    if worker.cleanup["forced"] else 0),
                "unproven cancellation")
    elif phase == "recovery":
        old = json_value((folder / "cancel" / "job.json").read_bytes())
        require(len(rows) == 1 and worker.traces[0]["generation"] != old["traces"][0]["generation"]
                and worker.traces[0]["request_sha256"] == old["traces"][0]["request_sha256"]
                and worker.members != old["members"], "not a fresh same-request recovery")
    elif wddm_timing.diagnostic(plan, phase):
        require(len(rows) == len(worker.traces) == 2 and result["decisions"] == 23
                and rows[0].get("placement") == rows[1].get("placement")
                and not result["timing_valid"] and "shared-desktop diagnostic only" in timing["reasons"],
                "incomplete or mislabeled warm diagnostic")
        result.update(primer=refs[0][0], warm_case=refs[1][0], warm_ttft_ms=worker.traces[1]["ttft_ms"],
                      warm_native_tps=rows[1]["long_context"]["decode_tokens_per_second"],
                      warm_instrumented_tps=worker.traces[1]["decode_wall_tps"])
    else:
        grade = check.grade(refs, rows, flags=FLAGS)
        require(grade["exact"] == 12 and grade["decisions"] == 91, "incomplete CPU parity")
        result.update(score(rows, worker.traces))
    result["evidence"] = {file.name: digest(file) for file in directory.iterdir() if file.is_file()}
    save(directory / "result.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "evidence"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("plan_sha256")
    parser.add_argument("phase", choices=PHASES)
    args = parser.parse_args()
    run(args.folder.resolve(strict=True), args.plan_sha256, args.phase)
