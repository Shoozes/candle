"""Shared Windows Job lifecycle and the one-request inert Qwen4 fixture."""

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import ModuleType
import uuid

from intake import parse_json, read_bounded, require, sha256


RUNNER_SHA256 = "6d057befc842e3949fc06fa4045b2d80b20d9ffcfb02185979307b382159b9a9"
ACK_SECONDS = 5
GRACE_SECONDS = 1
PIPE_LIMIT = 4096


def job_runner(path):
    """Use the resident benchmark's reviewed Job primitives, without consuming stdin."""
    raw = read_bounded(Path(path), 128 * 1024)
    require(sha256(raw) == RUNNER_SHA256, "wrong Windows Job runner")
    module = ModuleType(f"_qwen4_lts_job_{uuid.uuid4().hex}")
    # dataclasses resolves annotations against the defining module.
    sys.modules[module.__name__] = module
    try:
        exec(compile(raw, str(path), "exec"), module.__dict__)
    finally:
        del sys.modules[module.__name__]
    return module


class Busy(RuntimeError):
    """No queue, launch or write is permitted for the contender."""


@dataclass(frozen=True)
class Ticket:
    generation: str
    request_sha256: str


def check_isolation(row, index=0):
    """Require the indexed, prefix-off request to start at zero."""
    context = row.get("request_context")
    require(isinstance(context, dict) and row.get("reset_verified") is True
            and "prompt_cache" not in row
            and context.get("prefix_reuse_enabled") is False
            and context.get("prefix_reuse_active") is False, "missing reset or prefix isolation")
    for value in (row.get("request_index"), context.get("request_index")):
        require(type(value) is int and value == index, "wrong or missing request context index")
    for value in (context.get("position_before"), context.get("prefix_reused_tokens")):
        require(type(value) is int and value == 0, "nonzero or missing request context")


def read_pipe(api, stream, deadline, *, ack=False, limit=PIPE_LIMIT):
    """Read a bounded ACK or drain through EOF. Never wait on an inherited writer."""
    import msvcrt

    peek = api.PeekNamedPipe
    peek.argtypes = (wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                     ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p)
    peek.restype = wintypes.BOOL
    handle = msvcrt.get_osfhandle(stream.fileno())
    buf = bytearray()
    while time.monotonic() < deadline:
        count = wintypes.DWORD()
        if not peek(handle, None, 0, None, ctypes.byref(count), None):
            error = ctypes.get_last_error()
            if error == 109:  # ERROR_BROKEN_PIPE
                return bytes(buf)
            raise ctypes.WinError(error)
        if count.value:
            require(len(buf) + count.value <= limit, "oversized worker message")
            buf.extend(stream.read(count.value))
            if ack and buf.endswith(b"\n"):
                return bytes(buf)
        else:
            time.sleep(0.005)
    raise TimeoutError("worker acknowledgement" if ack else "worker pipe EOF")


class SingleWorker:
    """Single-owner state machine. A named Job excludes other processes until release."""

    scope = "Inert"
    memory_bytes = 256 << 20
    process_limit = 2
    exit_grace = GRACE_SECONDS

    def __init__(self, runner, slot):
        self.runner = runner
        self.slot = slot
        self.process = self.job = self.ticket = None
        self.assigned = self.cancelled = False
        self.lock = threading.Lock()
        self.phase = "new"
        self.closing = None
        self.events = []
        self.members = []
        self.cleanup = None

    def __enter__(self):
        with self.lock:
            if self.phase != "new":
                raise Busy("slot already claimed")
            self.phase = "claiming"
        config = self.runner.JobRunConfig([], job_memory_bytes=self.memory_bytes,
                                          active_process_limit=self.process_limit)
        try:
            self.api, self.job = self.runner.create_owned_job(
                config, name=f"Local\\Candle.Qwen4.{self.scope}.{self.slot}")
        except OSError as exc:
            if str(exc) == "private Job name already exists":
                raise Busy("slot already claimed") from exc
            raise
        self.phase = "claimed"
        self.events.append(self.phase)
        return self

    def _reserve(self):
        # Reserve before reading inputs or starting a process, including when
        # another caller on this same owner races the first dispatch.
        with self.lock:
            if self.phase != "claimed":
                raise Busy("single worker already started")
            self.phase = "binding"

    def _spawn(self, command, env=None):
        # Both clients wait for the first input line before any work.
        self.process = proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0, creationflags=subprocess.DETACHED_PROCESS, env=env)
        if not self.api.AssignProcessToJobObject(self.job, proc._handle):
            raise ctypes.WinError(ctypes.get_last_error())
        self.assigned = True
        self.members = self.runner.capture_job_members(self.api, self.job, [proc.pid])
        require(self.members[0]["status"] == "identified" and self.members[0]["in_job"] is True,
                "worker not in owned Job")
        return proc

    def start(self, command, read_request):
        self._reserve()
        self.read_request = read_request
        request = read_request()
        require(type(request) is bytes and len(request) <= 1024 and request.endswith(b"\n")
                and request.count(b"\n") == 1, "expected one bounded request")
        self.ticket = Ticket(uuid.uuid4().hex, sha256(request))
        proc = self._spawn(command)
        require(read_request() == request, "worker or request changed before dispatch")
        require(proc.stdin.write(request) == len(request), "partial request")
        self.events.append("sent")
        raw = read_pipe(self.api, proc.stderr, time.monotonic() + ACK_SECONDS, ack=True)
        require(raw.endswith(b"\n") and raw.count(b"\n") == 1, "missing worker ACK")
        ack = parse_json(raw)
        _, pids = self.runner.query_job_process_ids(self.api, self.job)
        self.members = self.runner.capture_job_members(self.api, self.job, pids)
        require(type(ack.get("pid")) is int and ack["pid"] == proc.pid and proc.pid in pids
                and ack.get("request_sha256") == self.ticket.request_sha256
                and ack.get("pids") == sorted(pids) and all(type(pid) is int for pid in ack["pids"])
                and all(m["status"] == "identified" and m["in_job"] is True for m in self.members),
                "unbound worker ACK")
        self.phase = "acknowledged"
        self.events.append(self.phase)
        return self.ticket

    def _eof(self):
        if self.closing is None:
            self.closing = time.monotonic()
            self.process.stdin.close()
            self.events.append("stdin_closed")

    def cancel(self, ticket):
        with self.lock:
            if (self.phase not in ("acknowledged", "finishing") or ticket != self.ticket
                    or self.cancelled):
                return False
            # Invalidate before signaling. A valid buffered reply must never
            # restore the right to deliver the cancelled result.
            self.cancelled = True
            self.events.append("cancelled")
            self._eof()
            return True

    def _close(self):
        """One monotonic budget for the process tree, both output pipes and handles."""
        proc = self.process
        with self.lock:
            self._eof()
        deadline = self.closing + self.runner.CLEANUP_WAIT_SECONDS
        # A pre-dispatch rejection can close stdin while Python is still
        # starting. Give it the same startup allowance, inside the 15 s cap.
        allowance = ACK_SECONDS if self.phase == "binding" else (
            GRACE_SECONDS if self.cancelled else self.exit_grace)
        grace = min(deadline, self.closing + allowance)
        _, pids = self.runner.query_job_process_ids(self.api, self.job)
        active = self.runner.wait_for_job_release(
            self.api, self.job, active=pids, deadline_ns=int(grace * 1e9))
        if active:
            self.events.append("job_terminated")
            if not self.api.TerminateJobObject(self.job, self.runner.JOB_TIMEOUT_EXIT_CODE):
                raise ctypes.WinError(ctypes.get_last_error())
        code = proc.wait(timeout=max(0, deadline - time.monotonic()))
        _, pids = self.runner.query_job_process_ids(self.api, self.job)
        left = self.runner.wait_for_job_release(
            self.api, self.job, active=pids, deadline_ns=int(deadline * 1e9))
        require(not left, "live Job members after cleanup")
        data, errors = self._drain(deadline)
        self.events.append("pipes_eof")
        self._close_pipes()
        elapsed = time.monotonic() - self.closing
        require(elapsed <= self.runner.CLEANUP_WAIT_SECONDS, "cleanup exceeded deadline")
        self.cleanup = dict(exit_code=code, forced=bool(active), active_after_wait=left,
                            elapsed_ms=round(elapsed * 1000, 3),
                            output_sha256=sha256(data), output_bytes=len(data),
                            process_handle_closed=proc._handle.closed,
                            pipes_closed=all(s.closed for s in (proc.stdin, proc.stdout, proc.stderr)))
        require(self.cleanup["pipes_closed"] and proc._handle.closed and not errors,
                "open handle or worker error")
        self.events.append("drained")
        return data

    def _drain(self, deadline):
        return (read_pipe(self.api, self.process.stdout, deadline),
                read_pipe(self.api, self.process.stderr, deadline))

    def _close_pipes(self):
        if self.process:
            for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                pipe.close()
            if self.process.returncode is not None:
                self.process._handle.Close()

    def __exit__(self, *_):
        try:
            if self.process and not self.cleanup and not self.process._handle.closed:
                if self.assigned:
                    self.cancel(self.ticket)
                    self._close()
                else:
                    # Assignment failed. The child has received no input.
                    self._eof()
                    self.process.wait(timeout=self.runner.CLEANUP_WAIT_SECONDS)
        finally:
            try:
                self._close_pipes()
            finally:
                if not self.api.CloseHandle(self.job):
                    raise ctypes.WinError(ctypes.get_last_error())
                self.job = None
                self.phase = "released"
                self.events.append(self.phase)
                if self.cleanup is not None:
                    elapsed = time.monotonic() - self.closing
                    self.cleanup["release_ms"] = round(elapsed * 1000, 3)
                    require(elapsed <= self.runner.CLEANUP_WAIT_SECONDS, "late slot release")

    def finish(self, ticket, validate):
        with self.lock:
            require(self.ticket and ticket == self.ticket, "stale request")
            require(self.phase == "acknowledged", "duplicate result or missing ACK")
            self.phase = "finishing"
        data = self._close()
        if self.cancelled:
            self.events.append("late_refused" if data else "cancelled_without_reply")
            return None
        require(not self.cleanup["forced"] and self.cleanup["exit_code"] == 0,
                "worker did not exit cleanly")
        require(data.count(b"\n") == 1 and data.endswith(b"\n"), "expected one complete result")
        row = parse_json(data)
        check_isolation(row)
        require(validate(row) is True, "unexpected fixture reply")
        require(sha256(self.read_request()) == ticket.request_sha256, "changed request")
        with self.lock:
            if self.cancelled:
                self.events.append("late_refused")
                return None
            require(time.monotonic() - self.closing <= self.runner.CLEANUP_WAIT_SECONDS,
                    "expired result")
            self.phase = "accepted"
            self.events.append(self.phase)
            return row
