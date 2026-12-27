"""Raw Windows observations for a Qwen4 timing run. No CUDA contexts or models."""
from collections import deque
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


class Engines:
    """One persistent PDH wildcard query. Keep raw values, never rounded percentages."""

    def __init__(self, gpu, background=()):
        require(sys.platform == "win32" and c.sizeof(c.c_void_p) == 8, "requires x64 Windows")
        self.luid, self.physical = adapter(gpu)
        self.proc_buffer = c.create_string_buffer(4 << 20)
        self.background = {Path(path): path for path in background}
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
        size, count = wt.DWORD(), wt.DWORD()
        items = self.api.PdhGetRawCounterArrayW
        code = items(self.counter, c.byref(size), c.byref(count), None)
        require(code & 0xffffffff == MORE and 0 < size.value <= 8<<20, "invalid raw counter size")
        raw = c.create_string_buffer(size.value)
        check(items(self.counter, c.byref(size), c.byref(count), raw))
        require(0 < count.value*c.sizeof(Item) <= len(raw), "invalid instance count")
        counters = {}
        for item in (Item * count.value).from_buffer(raw):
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
        reviewed = []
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
        after = process_times(self.proc_buffer)
        memory = (c.c_uint64 * 3)()
        check(self.nvml.nvmlDeviceGetMemoryInfo(self.device, c.byref(memory)))
        values = [[pid, before.get(pid), after.get(pid), sorted(row.items())]
                  for pid, row in sorted(counters.items())]
        require(values, "no nodes for clock calibration")
        clocks = self.calibration.read(len(values[0][3]))
        return dict(q0=q0, wall=wall, collected=stamp.value, pdh_bounds=[coarse, coarse_end],
                    clocks=clocks, reviewed=reviewed, wall_end=utc(), q1=clock(),
                    values=values, vram=list(memory), available=psutil.virtual_memory().available)


def digest(item):
    with Path(item).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Recording:
    """One bounded, append-only capture per launch, including two trailing intervals."""

    def __init__(self, directory, gpu, binary, identity, binding, background=()):
        self.directory, self.gpu, self.binary = directory, gpu, binary
        self.identity = identity
        self.binding = binding
        self.background = background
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
            self.query = Engines(self.gpu, self.background)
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
