"""Replay the frozen Qwen4 routed-expert trace with bounded packed-weight caches."""

import argparse
from collections import Counter, OrderedDict
import json
from pathlib import Path
import re

from intake import read_bounded, require, sha256

MIB = 1 << 20
CAP = 5 << 30
LAYERS, PREFILL, DECODE = 40, 96, 31
# Both passes must reconcile with the independently frozen generation counters.
READS = {"q4": (139034492928, 17553162240), "gsq": (91214479360, 11730550784)}
HEADER = re.compile(
    r"reuse profile=(q4|gsq) pass=(first|reset) required=(\d+) prefill_ns=(\d+) "
    r"elapsed_ns=(\d+) routes=([a-f0-9]{64}) exact=32$"
)


class PackedLRU:
    """One byte budget for all layers. Count hits before admitting this chunk."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.used = 0
        self.entries = OrderedDict()

    def access(self, layer, selected, size):
        keys = [(layer, expert) for expert in selected]
        hits = sum(key in self.entries for key in keys)
        for key in keys:
            self.used -= self.entries.pop(key, 0)
            self.entries[key] = size
            self.used += size
            while self.used > self.capacity:
                self.used -= self.entries.popitem(last=False)[1]
        return hits


class LayerFrequency:
    """Equal byte shares. Admit only requested experts, with no future routes."""

    def __init__(self, capacity):
        self.share = capacity // LAYERS
        self.counts = Counter()
        self.resident = [set() for _ in range(LAYERS)]
        self.last = {}
        self.tick = 0

    def access(self, layer, selected, size):
        current = self.resident[layer]
        hits = len(current.intersection(selected))
        self.tick += 1
        for expert in selected:
            key = (layer, expert)
            self.counts[key] += 1
            self.last[key] = self.tick

        def priority(expert):
            key = (layer, expert)
            return -self.counts[key], -self.last[key], expert

        candidates = sorted(current.union(selected), key=priority)
        self.resident[layer] = set(candidates[:self.share // size])
        return hits


def distances(stack, selected):
    """Layer-local rank before the chunk. Index zero is the most recent ID."""
    positions = {expert: i for i, expert in enumerate(stack)}
    for expert in selected:
        if expert in positions:
            stack.remove(expert)
        stack.insert(0, expert)
    return [positions.get(expert) for expert in selected]


def validate(row, index, widths):
    layer = row["layer"]
    require(type(layer) is int and layer == index % LAYERS, "incomplete layer sequence")
    ids = row["selected"]
    limit = 40 if index < PREFILL * LAYERS else 8
    require(isinstance(ids, list) and 8 <= len(ids) <= limit
            and all(type(i) is int and 0 <= i < 256 for i in ids)
            and ids == sorted(set(ids)), "invalid selected experts")
    for field in ("bytes", "io_ns", "load_ns", "compute_ns"):
        require(type(row[field]) is int and row[field] > 0, f"invalid {field}")
    require(row["io_ns"] <= row["load_ns"], "I/O exceeds load time")
    size, remainder = divmod(row["bytes"], len(ids))
    require(not remainder and size == widths.setdefault(layer, size), "packed size drift")
    return size


def analyze(rows, mode, prefill_ns, elapsed_ns, budgets):
    require(len(rows) == (PREFILL + DECODE) * LAYERS, "incomplete trace")
    policies = {"global_lru_mib": PackedLRU, "layer_frequency_mib": LayerFrequency}
    caches = {(name, m): policy(m * MIB) for name, policy in policies.items() for m in budgets}
    stacks = [[] for _ in range(LAYERS)]
    widths = {}
    phases = {}
    split = PREFILL * LAYERS
    for phase, offset, samples, wall, expected in (
        ("prefill", 0, rows[:split], prefill_ns, READS[mode][0]),
        ("decode", split, rows[split:], elapsed_ns - prefill_ns, READS[mode][1]),
    ):
        ranks = Counter()
        totals = Counter()
        scenarios = {name: {m: Counter() for m in budgets} for name in policies}
        for index, row in enumerate(samples, offset):
            size = validate(row, index, widths)
            layer, ids = row["layer"], row["selected"]
            for rank in distances(stacks[layer], ids):
                bucket = "cold" if rank is None else str(next(n for n in (8, 16, 32, 64, 128, 256) if rank < n))
                ranks[bucket] += 1
            totals.update(requests=len(ids), logical_bytes=row["bytes"], io_ns=row["io_ns"],
                          setup_ns=row["load_ns"] - row["io_ns"], compute_ns=row["compute_ns"])
            for (name, mib), cache in caches.items():
                hits = cache.access(layer, ids, size)
                # Attribute the layer's mean loader time per unique expert.
                # Excludes lookup, retention and eviction costs.
                scenarios[name][mib].update(hits=hits, hit_bytes=hits * size,
                                            estimated_load_ns=row["load_ns"] * hits // len(ids))
        require(totals["logical_bytes"] == expected, "logical bytes differ from frozen run")
        require(totals["io_ns"] + totals["setup_ns"] + totals["compute_ns"] <= wall,
                "nested timers exceed phase time")
        phases[phase] = dict(totals, wall_ns=wall, layer_rank_exclusive_upper=ranks, **scenarios)
    return phases


def checked_peak(job):
    peak = job["peak_job_memory_bytes"]
    limit = job["limits"]["job_memory_bytes"]
    require(job["bounded"] is True and type(limit) is int and limit == CAP
            and type(peak) is int and 0 < peak <= CAP and job["status"] == "completed"
            and all(type(job[k]) is int and job[k] == 0 for k in ("child_exit_code", "runner_exit_code"))
            and job["cleanup_verified"] is True and job["cleanup_forced"] is False
            and job["job_processes"]["active_after_wait"] == [] and job["timed_out"] is False,
            "missing clean 5 GiB Job terminal")
    return peak


def report(stem):
    raw = read_bounded(stem.with_suffix(".log"), 8 * MIB)
    terminal = read_bounded(stem.with_suffix(".job.json"), MIB)
    peak = checked_peak(json.loads(terminal))
    lines = raw.decode().splitlines()
    require(sum(line.startswith("test result: ok. 1 passed; 0 failed;") for line in lines) == 1,
            "missing exact test result")
    headers = [m.groups() for line in lines if (m := HEADER.search(line))]
    traces = [json.loads(line[8:]) for line in lines if line.startswith("samples=")]
    require(len(headers) == len(traces) == 2 and [h[1] for h in headers] == ["first", "reset"],
            "expected first and reset passes")
    mode, _, required, _, _, routes = headers[0]
    require((mode, required, routes) == (headers[1][0], headers[1][2], headers[1][5]),
            "reset changed plan or ordered routes")
    require(0 < int(required) <= CAP, "invalid memory plan")
    # Leave room for metadata and transient allocations beyond the larger baseline.
    spare = CAP - max(peak, int(required)) - 256 * MIB
    budgets = [m for m in (256, 512, 768, 1024, 1280, 1536, 2048) if m * MIB <= spare]
    result = dict(profile=mode, routes_sha256=routes, log_sha256=sha256(raw),
                  job_sha256=sha256(terminal), peak_job_bytes=peak, required_bytes=int(required))
    for header, samples in zip(headers, traces):
        result[header[1]] = analyze(samples, mode, int(header[3]), int(header[4]), budgets)
    require(all(a["selected"] == b["selected"] and a["bytes"] == b["bytes"]
                for a, b in zip(*traces)), "reset changed expert payloads")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stem", type=Path, help="common path before .log and .job.json")
    print(json.dumps(report(parser.parse_args().stem), indent=2))
