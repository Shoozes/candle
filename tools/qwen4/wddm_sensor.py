"""Raw Windows observations for a Qwen4 timing run. No CUDA contexts or models."""
from collections import deque
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as wt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

import psutil

from intake import require
from wddm_clock import Calibration


class Raw(c.Structure):
    _fields_ = [("status", wt.DWORD), ("stamp", wt.FILETIME),
                ("first", c.c_longlong), ("second", c.c_longlong), ("multi", wt.DWORD)]


class Item(c.Structure):
    _fields_ = [("name", c.c_wchar_p), ("raw", Raw)]


INSTANCE = re.compile(r"pid_(\d+)_luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)_eng_(\d+)_engtype_(\w+)", re.I)
MEMORY = re.compile(r"pid_(\d+)_luid_0x([0-9a-f]+)_0x([0-9a-f]+)_phys_(\d+)", re.I)
MORE = 0x800007D2


def check(result):
    if result:
        raise OSError(f"Windows counter status {result & 0xffffffff:#x}")


def clock():
    t = c.c_longlong()
    require(c.windll.kernel32.QueryPerformanceCounter(c.byref(t)), "no QPC")
    return t.value


def utc():
    t = c.c_ulonglong()
    c.windll.kernel32.GetSystemTimePreciseAsFileTime(c.byref(t))
    return t.value


def system_time():
    # PDH can use the tick-resolution FILETIME clock. Capture both endpoints
    # explicitly instead of allowing a fixed offset from precise time.
    t = c.c_ulonglong()
    c.windll.kernel32.GetSystemTimeAsFileTime(c.byref(t))
    return t.value


def adapter(gpu):
    """Join the CUDA UUID to an actual WDDM node without a CUDA context."""
    cuda = c.WinDLL("nvcuda.dll", winmode=0x800)
    devices = c.c_int()
    check(cuda.cuInit(0))
    check(cuda.cuDeviceGetCount(c.byref(devices)))
    matches = []
    for ordinal in range(devices.value):
        dev = c.c_int()
        uid = c.create_string_buffer(16)
        check(cuda.cuDeviceGet(c.byref(dev), ordinal))
        check(cuda.cuDeviceGetUuid(uid, dev))
        if "GPU-" + str(uuid.UUID(bytes=uid.raw)) == gpu:
            luid, mask = c.c_ulonglong(), c.c_uint()
            check(cuda.cuDeviceGetLuid(c.byref(luid), c.byref(mask), dev))
            require(luid.value and mask.value.bit_count() == 1, "ambiguous CUDA adapter")
            matches.append((luid.value, mask.value.bit_length()-1))
    require(len(matches) == 1, "GPU UUID mapping")
    return matches[0]


def process_times(buf=None):
    # x64 SYSTEM_PROCESS_INFORMATION. Include protected processes and PID 4.
    if buf is None:
        buf = c.create_string_buffer(4 << 20)
    used = wt.DWORD()
    check(c.windll.ntdll.NtQuerySystemInformation(5, buf, len(buf), c.byref(used)))
    times, at = {}, 0
    while True:
        require(at + 88 <= used.value, "truncated process snapshot")
        pid = c.c_size_t.from_buffer(buf, at + 80).value
        require(pid not in times, "duplicate pid")
        times[pid] = c.c_uint64.from_buffer(buf, at + 32).value
        step = wt.DWORD.from_buffer(buf, at).value
        if step == 0:
            break
        require(step >= 88, "malformed process snapshot")
        at += step
    actual = c.c_uint64()
    rest = c.c_uint64()
    api = c.windll.kernel32
    require(api.GetProcessTimes(c.c_void_p(-1), c.byref(actual), c.byref(rest), c.byref(rest), c.byref(rest))
            and times[os.getpid()] == actual.value > 0, "unrecognized process creation time")
    return times


def pair_identity(proc, path, before):
    """Observe a direct parent. Only the identical image at both paths can qualify."""
    parent = proc.ppid()
    parent_path = psutil.Process(parent).exe()
    result = dict(pid=proc.pid, born=before.get(proc.pid), path=path, parent=parent,
                  parent_born=before.get(parent), parent_path=parent_path)
    if parent_path == path:
        result["image_sha256"] = digest(path)
    return result


def _items(api, counter):
    size, count = wt.DWORD(), wt.DWORD()
    items = api.PdhGetRawCounterArrayW
    code = items(counter, c.byref(size), c.byref(count), None)
    require(code & 0xffffffff == MORE and 0 < size.value <= 8 << 20, "invalid raw counter size")
    raw = c.create_string_buffer(size.value)
    check(items(counter, c.byref(size), c.byref(count), raw))
    require(0 < count.value * c.sizeof(Item) <= len(raw), "invalid instance count")
    return (Item * count.value).from_buffer(raw)


def _dedicated(items, luid, physical, pid, collected, low, high):
    # Use the collection's local FILETIME bracket. A missing PID is only
    # meaningful when the query still enumerates the pinned adapter.
    require(0 < low <= collected <= high and high - low <= 5_000_000,
            "stale memory collection")
    seen = set()
    dedicated = None
    for item in items:
        match = MEMORY.fullmatch(item.name)
        require(match, "unknown GPU Process Memory schema")
        process, upper, lower, node = match.groups()
        if ((int(upper, 16) << 32) + int(lower, 16), int(node)) != (luid, physical):
            continue
        process = int(process)
        r = item.raw
        stamp = (r.stamp.dwHighDateTime << 32) | r.stamp.dwLowDateTime
        require(process not in seen and r.status in (0, 1) and r.multi == 1 and r.first >= 0
                and collected <= stamp <= high, "invalid dedicated memory counter")
        seen.add(process)
        if process == pid:
            dedicated = r.first
    require(seen, "missing dedicated memory adapter")
    return len(seen), dedicated


class DedicatedMemory:
    """Read only the worker's dedicated-byte charge on the pinned WDDM adapter."""

    def __init__(self, gpu, spec):
        self.luid, self.physical = adapter(gpu)
        require((self.luid, self.physical) == (spec["luid"], spec["physical"]), "wrong memory adapter")
        self.buf = c.create_string_buffer(4 << 20)
        self.api = c.WinDLL("pdh.dll", winmode=0x800)
        self.query, self.counter = wt.HANDLE(), wt.HANDLE()

    def __enter__(self):
        check(self.api.PdhOpenQueryW(None, None, c.byref(self.query)))
        try:
            check(self.api.PdhAddEnglishCounterW(self.query, r"\GPU Process Memory(*)\Dedicated Usage",
                                                  None, c.byref(self.counter)))
            return self
        except BaseException:
            self.__exit__()
            raise

    def __exit__(self, *exc):
        check(self.api.PdhCloseQuery(self.query))

    def sample(self, pid):
        before = process_times(self.buf).get(pid)
        stamp = c.c_longlong()
        start = c.c_ulonglong(system_time())
        local = c.c_ulonglong()
        require(c.windll.kernel32.FileTimeToLocalFileTime(c.byref(start), c.byref(local)),
                "missing PDH time offset")
        check(self.api.PdhCollectQueryDataWithTime(self.query, c.byref(stamp)))
        high = system_time()
        count, used = _dedicated(_items(self.api, self.counter), self.luid, self.physical,
                                 pid, stamp.value, local.value, local.value + high - start.value)
        after = process_times(self.buf).get(pid)
        return [high, before, after, count, used]


class Engines:
    """One persistent PDH wildcard query. Keep raw values, never rounded percentages."""

    def __init__(self, gpu, background=(), pair=None):
        require(sys.platform == "win32" and c.sizeof(c.c_void_p) == 8, "requires x64 Windows")
        self.luid, self.physical = adapter(gpu)
        self.proc_buffer = c.create_string_buffer(4 << 20)
        self.background = {Path(path): path for path in background}
        self.pair = pair
        if pair:
            self.background[Path(pair)] = pair
        self.images = {}
        self.nvml = c.WinDLL("nvml.dll", winmode=0x800)
        self.device = wt.HANDLE()
        self.api = c.WinDLL("pdh.dll", winmode=0x800)
        self.query, self.counter = wt.HANDLE(), wt.HANDLE()
        check(self.api.PdhOpenQueryW(None, None, c.byref(self.query)))
        try:
            check(self.api.PdhAddEnglishCounterW(self.query, r"\GPU Engine(*)\Utilization Percentage",
                                                  None, c.byref(self.counter)))
            size = wt.DWORD()
            code = self.api.PdhGetCounterInfoW(self.counter, False, c.byref(size), None)
            require(code & 0xffffffff == MORE and 8 < size.value <= 65536, "unknown counter")
            info = c.create_string_buffer(size.value)
            check(self.api.PdhGetCounterInfoW(self.counter, False, c.byref(size), info))
            self.counter_type = wt.DWORD.from_buffer(info, 4).value
            check(self.nvml.nvmlInit_v2())
            try:
                check(self.nvml.nvmlDeviceGetHandleByUUID(gpu.encode(), c.byref(self.device)))
                self.calibration = Calibration(self.luid, self.physical, clock)
            except BaseException:
                self.nvml.nvmlShutdown()
                raise
        except BaseException:
            self.api.PdhCloseQuery(self.query)
            raise

    def close(self):
        try:
            self.calibration.close()
        finally:
            status = self.api.PdhCloseQuery(self.query)
            check(self.nvml.nvmlShutdown())
            check(status)

    def sample(self):
        q0 = clock()
        wall = utc()
        before = process_times(self.proc_buffer)
        stamp = c.c_longlong()
        coarse = system_time()
        check(self.api.PdhCollectQueryDataWithTime(self.query, c.byref(stamp)))
        coarse_end = system_time()
        counters = {}
        for item in _items(self.api, self.counter):
            match = INSTANCE.fullmatch(item.name)
            require(match, "unknown GPU Engine schema")
            pid, high, low, physical, index, kind = match.groups()
            if ((int(high, 16) << 32) + int(low, 16), int(physical)) != (self.luid, self.physical):
                continue
            pid, index = int(pid), int(index)
            bucket = counters.setdefault(pid, {})
            require(index not in bucket, "duplicate engine")
            r = item.raw
            bucket[index] = [kind.lower(), r.status, r.first, r.second,
                             (r.stamp.dwHighDateTime << 32) | r.stamp.dwLowDateTime, r.multi]
        reviewed, pairs = [], []
        if self.background:
            # Capture a reviewed image between both process snapshots,
            # even if the desktop process exits before the checkpoint.
            for pid in counters:
                key = pid, before.get(pid)
                if key not in self.images:
                    try:
                        self.images[key] = self.background.get(Path(psutil.Process(pid).exe()))
                    except psutil.Error:
                        self.images[key] = None
                if self.images[key]:
                    reviewed.append([*key, self.images[key]])
                    if self.images[key] == self.pair:
                        try:
                            proc = psutil.Process(pid)
                            pairs.append(pair_identity(proc, proc.exe(), before))
                        except (psutil.Error, OSError):
                            pass  # Admission rejects the missing observation.
        after = process_times(self.proc_buffer)
        for item in pairs:
            item.update(after=after.get(item["pid"]), parent_after=after.get(item["parent"]))
        memory = (c.c_uint64 * 3)()
        check(self.nvml.nvmlDeviceGetMemoryInfo(self.device, c.byref(memory)))
        values = [[pid, before.get(pid), after.get(pid), sorted(row.items())]
                  for pid, row in sorted(counters.items())]
        require(values, "no nodes for clock calibration")
        clocks = self.calibration.read(len(values[0][3]))
        return dict(q0=q0, wall=wall, collected=stamp.value, pdh_bounds=[coarse, coarse_end],
                    clocks=clocks, reviewed=reviewed, wall_end=utc(), q1=clock(),
                    values=values, vram=list(memory), available=psutil.virtual_memory().available,
                    **({"pairs": pairs} if self.pair else {}))


def digest(item):
    with Path(item).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class _ProcessInfo(c.Structure):
    # nvmlDeviceGetComputeRunningProcesses_v3 takes nvmlProcessInfo_t (v2).
    # Windows reports unavailable per-process bytes. Only the PID is used.
    _fields_ = [("pid", c.c_uint), ("used", c.c_uint64),
                ("gpu_instance", c.c_uint), ("compute_instance", c.c_uint)]


class NvmlSampler:
    """One UUID-bound client. Never launch telemetry processes inside the trace."""

    def __init__(self, api, device, gpu, driver):
        self.api, self.device = api, device
        self.gpu, self.driver = gpu, driver
        self.rows = (_ProcessInfo * 4096)()

    def _text(self, fn, *args):
        buf = c.create_string_buffer(128)
        check(fn(*args, buf, len(buf)))
        return buf.value.decode("ascii")

    def info(self):
        driver = self._text(self.api.nvmlSystemGetDriverVersion)
        require(self._text(self.api.nvmlDeviceGetUUID, self.device) == self.gpu
                and self._text(self.api.nvmlDeviceGetName, self.device) == "NVIDIA GeForce RTX 4090"
                and driver == self.driver, "NVML adapter or driver changed")
        usage = (c.c_uint * 2)()
        check(self.api.nvmlDeviceGetUtilizationRates(self.device, c.byref(usage)))
        require(max(usage) <= 100, "invalid NVML utilization")
        return driver, usage[0]

    def sample(self):
        memory = (c.c_uint64 * 3)()
        check(self.api.nvmlDeviceGetMemoryInfo(self.device, c.byref(memory)))
        total, free, used = memory
        require(total > 0 and free + used == total, "invalid NVML memory")
        count = c.c_uint(len(self.rows))
        # One snapshot. Overflow or any provider error invalidates this observation.
        check(self.api.nvmlDeviceGetComputeRunningProcesses_v3(self.device, c.byref(count), self.rows))
        require(count.value <= len(self.rows), "truncated NVML process list")
        ids = {self.rows[i].pid for i in range(count.value)}
        require(0 not in ids and len(ids) == count.value, "invalid NVML process identities")
        return free >> 20, ids


def sampler_binding(plan, pid, born):
    path = plan["wddm"]["nvml"]
    require(Path(path).is_absolute() and Path(path).name.lower() == "nvml.dll"
            and re.fullmatch("[0-9a-f]{64}", plan["pins"].get(path, "")), "missing NVML image pin")
    return dict(provider="nvml-compute-v3", image=path, sha256=plan["pins"][path],
                gpu=plan["gpu"], driver=plan["driver"], pid=pid, born=born)


@contextmanager
def nvml_sampler(plan, recording=None):
    """Borrow the recorder's persistent handle, or own one for an unrecorded phase."""
    pid = os.getpid()
    binding = sampler_binding(plan, pid, process_times()[pid])
    path = Path(binding["image"])
    require(digest(path) == binding["sha256"], "changed NVML image")
    query = recording.query if recording is not None else None
    api = query.nvml if query is not None else c.WinDLL("nvml.dll", winmode=0x800)
    name = c.create_unicode_buffer(32768)
    size = c.windll.kernel32.GetModuleFileNameW(wt.HMODULE(api._handle), name, len(name))
    require(0 < size < len(name) and Path(name.value) == path, "wrong loaded NVML image")
    if query is None:
        check(api.nvmlInit_v2())
    try:
        if query is None:
            device = wt.HANDLE()
            check(api.nvmlDeviceGetHandleByUUID(plan["gpu"].encode(), c.byref(device)))
        else:
            require((query.luid, query.physical) == (plan["wddm"]["luid"], plan["wddm"]["physical"]),
                    "wrong NVML recorder")
            device = query.device
        require(device.value, "missing NVML device")
        sampler = NvmlSampler(api, device, plan["gpu"], plan["driver"])
        sampler.binding = binding
        yield sampler
    finally:
        if query is None:
            check(api.nvmlShutdown())


class Recording:
    """One bounded, append-only capture per launch, including two trailing intervals."""

    def __init__(self, directory, gpu, binary, identity, binding, background=(), pair=None):
        self.directory, self.gpu, self.binary = directory, gpu, binary
        self.identity = identity
        self.binding = binding
        self.background = background
        self.pair = pair
        self.nonce = uuid.uuid4().hex
        self.stop = threading.Event()
        self.cv = threading.Condition()
        self.samples, self.errors = deque(maxlen=80), []
        self.count = 0
        self._hash = hashlib.sha256()
        self.child = self.reader = self.thread = self.sink = self.query = None

    def _append(self, row):
        data = (json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
        self.sink.write(data)
        self.sink.flush()
        self._hash.update(data)

    def mark(self, event, **record):
        with self.cv:
            now = clock()
            self._append(dict(event=event, nonce=self.nonce, qpc=now, utc=utc(), **record))
        return now

    def sample(self):
        started = time.thread_time_ns()
        try:
            target = time.perf_counter()
            while not self.stop.is_set():
                raw = self.query.sample()
                with self.cv:
                    self._append(dict(event="sample", index=self.count, nonce=self.nonce, **raw))
                    self.samples.append(raw)
                    self.count += 1
                    self.cv.notify_all()
                target += 0.25
                self.stop.wait(max(0, target - time.perf_counter()))
        except Exception as exc:
            self.errors.append(str(exc))
            with self.cv:
                self.cv.notify_all()
        finally:
            self.sampling_cpu_ns = time.thread_time_ns() - started

    def prime(self, count):
        with self.cv:
            done = self.cv.wait_for(lambda: self.count >= count or self.errors, timeout=3)
            require(done and not self.errors and self.child.poll() is None, "sensor lost")

    def _reply(self, name, count):
        response = []

        def receive():
            response.extend(self.child.stderr.readline(256).split())

        self.reader = threading.Thread(target=receive)
        self.reader.start()
        self.reader.join(timeout=8)
        require(not self.reader.is_alive() and len(response) == count + 1 and response[0] == name
                and all(n.isdigit() for n in response[1:]), f"missing ETW {name!r} reply")
        return [int(value) for value in response[1:]]

    def checkpoint(self):
        self.child.stdin.write(b"P")
        self.child.stdin.flush()
        return self._reply(b"prefix", 7)

    def __enter__(self):
        require(digest(self.binary) == self.identity, "wrong ETW observer")
        self.sink = (self.directory / "counters.jsonl").open("xb")
        try:
            self.query = Engines(self.gpu, self.background, self.pair)
            hz = c.c_longlong()
            require(c.windll.kernel32.QueryPerformanceFrequency(c.byref(hz)), "QPC missing")
            self.hz = hz.value
            self.mark("start", gpu=self.gpu, luid=self.query.luid, physical=self.query.physical,
                      counter=self.query.counter_type, hz=hz.value, binding=self.binding, parent=os.getpid(),
                      born=process_times()[os.getpid()], observer=self.identity)
            with (self.directory / "dxg.jsonl").open("xb") as target:
                self.child = subprocess.Popen([self.binary, self.nonce], stdout=target,
                                              stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            start, = self._reply(b"ready", 1)
            self.mark("ready", pid=self.child.pid, born=process_times()[self.child.pid], origin=start)
            self.thread = threading.Thread(target=self.sample)
            self.thread.start()
            self.prime(2)
            return self
        except BaseException:
            self.close()
            raise

    def close(self):
        try:
            self._finish()
        finally:
            self.sink.close()

    def _finish(self):
        self.stop.set()
        if self.thread and self.thread.ident is not None:
            self.thread.join()
        try:
            self._drain()
        finally:
            if self.query:
                self.query.close()
        self._seal()

    def _drain(self):
        if self.child:
            p = self.child
            try:
                if p.poll() is None:
                    try:
                        p.stdin.write(b"X")
                        p.stdin.flush()
                    except BrokenPipeError:
                        self.errors.append("ETW stopped early")
            finally:
                p.stdin.close()
                p.wait(timeout=15)
                if self.reader and self.reader.ident is not None:
                    self.reader.join()
                p.stderr.close()
                if p.returncode != 0 or digest(self.binary) != self.identity:
                    self.errors.append("ETW drain or identity failed")

    def _seal(self):
        self.mark("end", count=self.count, errors=self.errors,
                  sampling_cpu_ns=getattr(self, "sampling_cpu_ns", None),
                  trace=digest(self.directory / "dxg.jsonl") if self.child else None,
                  exit=self.child.returncode if self.child else None)
        require(digest(self.sink.name) == self._hash.hexdigest(), "counter file changed")

    def __exit__(self, *exc):
        try:
            self.mark("released")
            # Skip any in-progress read, then collect two complete trailing deltas.
            self.prime(self.count + 4)
        finally:
            self.close()
