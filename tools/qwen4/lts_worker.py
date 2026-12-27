"""Native Qwen4 single-worker stream for the Windows LTS checks."""

from pathlib import Path
import time
import uuid

from eval_packet import json_value
from intake import require, sha256
from single_worker import SingleWorker, Ticket, check_isolation, read_pipe


LINE_LIMIT = 256 * 1024


def check_event(event, ticket, pid, index, prompt_digest, sequence):
    """Bind provisional events to the active pipe, exact bytes and expected order."""
    common = dict(pid=pid, request_index=index, request_sha256=ticket.request_sha256)
    if not sequence:
        expected = dict(common, event="acknowledged", position_before=0,
                        prefix_reuse_enabled=False, prompt_ids_sha256=prompt_digest)
    else:
        elapsed = event.get("elapsed_us")
        token = event.get("token_id")
        require(type(elapsed) is int and elapsed > sequence[-1].get("elapsed_us", 0)
                and type(token) is int and 0 <= token < 248320, "invalid decision")
        expected = dict(common, event="decision", decision_index=len(sequence) - 1,
                        token_id=token, elapsed_us=elapsed)
    require(event == expected and all(type(event[k]) is type(v) for k, v in expected.items()),
            "stale or out-of-order native event")


def check_events_against_result(events, row):
    ids = row["generated_token_ids"] + [row["stop_token"]]
    require(len(events) == len(ids) + 1 and all(type(t) is int for t in ids)
            and [e["token_id"] for e in events[1:]] == ids, "decision trace differs from result")


class NativeWorker(SingleWorker):
    """One Job and one fresh stdin stream. No second packet until verification."""

    scope = "LTS"
    memory_bytes = 20 << 30
    process_limit = 1
    exit_grace = 12

    def __init__(self, runner, slot, directory):
        super().__init__(runner, slot)
        self.directory = directory
        self.traces = []
        self.index = 0

    def launch(self, command, env, deadline):
        self._reserve()
        self.deadline = deadline
        self.launched = time.monotonic()
        self._spawn(command, env)
        require(Path(self.members[0]["executable_path"]) == Path(command[0]).resolve(strict=True),
                "wrong native executable")
        self.phase = "claimed"

    def _line(self, stream):
        raw = read_pipe(self.api, stream, self.expires, ack=True, limit=LINE_LIMIT)
        require(raw and raw.endswith(b"\n"), "missing or truncated worker line")
        return raw

    def _events(self, raw):
        if raw:
            with (self.directory / "events.jsonl").open("ab") as f:
                f.write(raw)
        for line in raw.splitlines(keepends=True):
            require(line.endswith(b"\n"), "truncated event")
            event = json_value(line)
            require(isinstance(event, dict), "invalid native event")
            check_event(event, self.ticket, self.process.pid, self.index, self.prompt_digest, self.sequence)
            self.sequence.append(event)
            require(len(self.sequence) <= 33, "too many decisions")

    def begin(self, read_request, prompt_digest):
        self._reserve()
        self.read_request = read_request
        raw = read_request()
        require(type(raw) is bytes and raw.endswith(b"\n") and raw.count(b"\n") == 1
                and len(raw) <= LINE_LIMIT, "expected one native request")
        self.ticket = Ticket(uuid.uuid4().hex, sha256(raw))
        self.prompt_digest = prompt_digest
        self.sequence = []
        self.traces.append(dict(index=self.index, **vars(self.ticket)))
        self.started = time.monotonic()
        self.expires = min(self.deadline, self.started + 300)
        require(self.expires > self.started and self.process.stdin.write(raw) == len(raw),
                "late or truncated dispatch")
        self.events.append("sent")
        self._events(self._line(self.process.stderr))
        require(len(self.sequence) == 1 and read_request() == raw
                and self.runner.query_job_process_ids(self.api, self.job)[1] == [self.process.pid]
                and self.runner.capture_job_members(self.api, self.job, [self.process.pid]) == self.members,
                "changed request or worker at ACK")
        self.traces[-1]["ack_ms"] = (time.monotonic() - self.started) * 1000
        self.phase = "acknowledged"
        self.events.append(self.phase)
        return self.ticket

    def first_token(self, ticket):
        require(self.phase == "acknowledged" and ticket == self.ticket and not self.cancelled
                and len(self.sequence) == 1, "not the acknowledged request")
        raw = self._line(self.process.stderr)
        observed = time.monotonic()
        self._events(raw)
        self.traces[-1].update(ttft_ms=(observed - self.started) * 1000,
                               from_launch_ms=(observed - self.launched) * 1000)
        return self.sequence[1]["token_id"]

    def _drain(self, deadline):
        data = read_pipe(self.api, self.process.stdout, deadline, limit=LINE_LIMIT)
        events = read_pipe(self.api, self.process.stderr, deadline, limit=LINE_LIMIT)
        if self.cancelled:
            self.pending_events = events
            return data, b""
        return data, events

    def abort(self, ticket):
        require(self.cancel(ticket), "cancel must bind an acknowledged live request")
        self.phase = "finishing"
        late = self._close()
        self.phase = "cancelled"
        self._events(self.pending_events)
        self.events.append("late_refused" if late else "cancelled_without_reply")
        self.traces[-1].update(cancelled=True, provisional_decisions=len(self.sequence)-1,
                               late_bytes=len(late))

    def finish(self, ticket, decisions, validate):
        with self.lock:
            require(ticket == self.ticket and self.phase == "acknowledged" and not self.cancelled
                    and len(self.sequence) >= 2, "stale or cancelled result")
            self.phase = "finishing"
        while len(self.sequence) < decisions + 1:
            self._events(self._line(self.process.stderr))
        data = self._line(self.process.stdout)
        with (self.directory / "reports.jsonl").open("ab") as f:
            f.write(data)
        require(data.count(b"\n") == 1, "duplicate native response")
        row = json_value(data)
        check_isolation(row, self.index)
        check_events_against_result(self.sequence, row)
        require(validate(row) is True and sha256(self.read_request()) == ticket.request_sha256,
                "wrong result or changed packet")
        elapsed = self.sequence[-1]["elapsed_us"] - self.sequence[1]["elapsed_us"]
        with self.lock:
            require(not self.cancelled and time.monotonic() < self.expires, "late result")
            self.traces[-1].update(output_sha256=sha256(data), decisions=decisions,
                                   decode_wall_tps=(decisions-1)*1e6 / elapsed if elapsed else None)
            self.events.append("validated")
            self.index += 1
            self.phase = "claimed"
        return row

    def shutdown(self):
        require(self.phase == "claimed" and self.index > 0, "incomplete native stream")
        self.phase = "finishing"
        require(not self._close() and not self.cleanup["forced"] and self.cleanup["exit_code"] == 0,
                "unexpected output or unclean native EOF")
        self.phase = "complete"
