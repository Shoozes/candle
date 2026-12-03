from copy import deepcopy
import json
from pathlib import Path
from subprocess import list2cmdline
import sys
import tempfile
import unittest
from unittest.mock import patch

import verify_q2_cuda_build as audit

q = audit.q


class CudaExecutionEvidenceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve() / "build evidence"
        self.root.mkdir()
        self.snapshot = self.root / "source"
        shell = [str(self.root / "pwsh.exe"), *audit.PS_FILE, str(self.root / "build-cargo.ps1")]
        bootstrap = [*shell[:-1], str(self.root / "build-bootstrap.ps1")]
        python = str(self.root / "python.exe")
        producer_tool = self.file("windows_build_owner.py", b"fixture producer")
        runner_tool = self.file("windows_job_runner.py", b"fixture runner")
        self.producer_path = self.root / "build-producer.json"
        self.job_path = self.root / "build-job.json"
        self.nested_path = self.producer_path.with_suffix(".job.json")
        inner = [python, "-B", str(producer_tool), "--report", str(self.producer_path), "--", *shell]
        producer = [*inner[:3], "--producer", *inner[3:]]
        assigned = [python, "-I", str(runner_tool), "--assigned-child", *producer]
        outer_assigned = [python, "-I", str(runner_tool), "--assigned-child", *bootstrap]
        outer = [python, "-B", str(runner_tool), "--bounded", "--report", str(self.job_path), "--", *bootstrap]
        self.job = {
            "schema": "edgesymbio.windows-job-run.v1", "bounded": True, "status": "completed",
            "command_executable": "pwsh.exe", "timed_out": False, "child_exit_code": 0,
            "runner_exit_code": 0, "cleanup_verified": True, "assigned_child_pid": 17, "owner_pid": 18,
            "started_at_utc": "2026-12-02T23:00:00Z", "ended_at_utc": "2026-12-02T23:01:00Z",
            "job_processes": {"observed_after_launch": [17], "active_after_wait": []},
        }
        self.inner_job = self.job | {
            "command_executable": "python.exe", "assigned_child_pid": 14, "owner_pid": 15,
            "started_at_utc": "2026-12-02T23:00:01Z", "ended_at_utc": "2026-12-02T23:00:59Z",
            "job_processes": {"observed_after_launch": [14], "active_after_wait": []},
        }
        self.producer = {
            "owner_pid": 13, "started_at": "2026-12-02T23:00:02Z", "finished_at": "2026-12-02T23:00:58Z",
            "exact_job_name": "Local\\SelectedJob", "producer_sha256": q.digest(producer_tool),
            "job_runner_sha256": q.digest(runner_tool),
        }
        self.payload_argv = shell
        observed = {}
        outputs = {}
        log = []
        for phase, args in audit.CARGO_ARGS.items():
            pids = [11 if phase == "example" else 21, 12, 13, 14, 15, 16, 17, 18, 19]
            commands = [[str(self.root / "cargo.exe"), *args], shell, producer, assigned, inner,
                        bootstrap, outer_assigned, outer]
            pin = self.record(f"{phase}-observation.json", {
                "phase": phase, "captured_at_utc": "2026-12-02T23:00:30Z",
                "process_chain": [{"pid": pid, "ppid": parent, "started": "2026-12-02T23:00:05Z",
                                   "executable": words[0], "argv": list2cmdline(words)}
                                  for pid, parent, words in zip(pids, pids[1:], commands)],
            })
            observed[phase] = pin
            example = phase == "example"
            target = ("lfm2-moe", "example", "candle-examples/examples/lfm2-moe/main.rs") if example else (
                "candle_transformers", "lib", "candle-transformers/src/lib.rs")
            binary = self.file(f"{phase}.exe", phase.encode())
            row = {"reason": "compiler-artifact", "executable": str(binary), "features": ["cuda", "default"],
                   "fresh": False,
                   "target": {"name": target[0], "kind": [target[1]],
                              "src_path": str(self.snapshot / target[2])},
                   "profile": {"opt_level": "3", "test": not example}}
            outputs["example_cargo_row" if example else "component_cargo_row"] = row
            outputs["artifact" if example else "component_binary"] = q.identity(binary)
            log.extend([f"[candle] {phase} {' '.join(args)} (cwd={self.snapshot})",
                        json.dumps(row), json.dumps({"reason": "build-finished", "success": True})])
        self.selected = outputs | {
            "observed_cargo": observed, "binary": q.identity(self.file("retained.exe", b"example")),
        }
        self.build = {"schema": audit.cuda.REPAIRED_BUILD_SCHEMA,
                      "log": q.identity(self.file("cargo.log", "\n".join(log).encode())),
                      "build": q.identity(self.file("build-cargo.ps1", b"fixture payload")),
                      "source": self.record("source.json", {"source": str(self.snapshot)}),
                      "binary": self.selected["binary"]}
        self.packet_path = self.file("packet.json", b"fixture packet")

    def file(self, name, data):
        path = self.root / name
        path.write_bytes(data)
        return path

    def record(self, name, value):
        return q.identity(self.file(name, json.dumps(value).encode()))

    def run_audit(self):
        build = self.build | {
            "job": self.record(self.job_path.name, self.job),
            "producer": self.record(self.producer_path.name, self.producer),
            "selection": self.record("selection.json", self.selected),
        }
        nested = self.record(self.nested_path.name, self.inner_job)
        packet = {"cuda_build": self.record("build.json", build)}
        with patch.object(audit.cuda, "verify_packet", return_value=(packet,)):
            return audit.audit(self.packet_path, q.digest(self.packet_path), self.nested_path, nested["sha256"])

    def test_observed_build_and_output_are_accepted(self):
        result = self.run_audit()
        self.assertEqual(result["status"], "retained-execution-crosschecked")
        self.assertEqual(result["process_ids"]["components"][0], 21)

    def test_rehashed_execution_receipts_with_contradictions_are_refused(self):
        original = deepcopy(self.producer), deepcopy(self.inner_job), deepcopy(self.job)
        for field, value, record in (
            ("payload_argv", [*self.payload_argv[:-1], str(self.root / "unrelated.ps1")], 0),
            ("exact_job_name", "Local\\UnrelatedJob", 1),
            ("producer_pid", 999, 1),
            ("owner_pid", 999, 0),
            ("exact_job_name", "Local\\UnobservedOuterJob", 2),
        ):
            with self.subTest(field=field, record=record):
                self.producer, self.inner_job, self.job = deepcopy(original)
                (self.producer, self.inner_job, self.job)[record][field] = value
                with self.assertRaisesRegex(ValueError, "Job|producer"):
                    self.run_audit()

    def test_selected_output_with_different_bytes_is_refused(self):
        self.file("example.exe", b"other output")
        with self.assertRaisesRegex(ValueError, "linked executable changed"):
            self.run_audit()

    def fresh(self):
        capture_path = self.root / "execution.json"
        cargo = q.identity(self.file("cargo.exe", b"fixture cargo"))
        payload = q.identity(Path(audit.__file__).resolve())
        runner = self.root / "windows_job_runner.py"
        producer = self.root / "windows_build_owner.py"
        job_name = "Local\\EdgeSymbio.Query." + "a" * 32
        command = [str(self.root / "python.exe"), "-B", payload["path"], "--capture",
                   str(capture_path), "--source", str(self.snapshot), "--cargo", cargo["path"],
                   "--log", self.build["log"]["path"]]
        self.producer.update(exact_job_name=job_name, assigned_child_pid=14, payload_pid=12,
                             payload_argv=command)
        self.inner_job.update(exact_job_name=job_name, limits={"timeout_seconds": 60},
                              command_argv=[*command[:2], str(producer), "--producer", "--timeout-seconds", "60",
                                            "--report", str(self.producer_path), "--attestation",
                                            str(self.producer_path.with_suffix(".msvc.json")), "--", *command])
        lock = q.identity(self.file("Cargo.lock", b"fixture lock"))
        phases = {
            name: dict(argv=[cargo["path"], *args], working_directory=str(self.snapshot),
                       pid=pid, exit_code=0, artifact=self.selected[audit.TARGETS[name][3]])
            for pid, (name, args) in enumerate(audit.CARGO_ARGS.items(), 21)
        }
        capture = dict(schema=audit.FRESH_SCHEMA, log=self.build["log"], lock=lock, phases=phases, payload=payload,
                       payload_pid=12, producer_pid=13, payload_argv=command, cargo=cargo)
        self.build.update(build=payload, source=self.record("source.json", {"source": str(self.snapshot), "lock": lock}))
        pins = patch.multiple(audit, PINNED_CARGO=cargo["sha256"],
                              PINNED_JOB=q.digest(runner), PINNED_PRODUCER=q.digest(producer))
        pins.start()
        self.addCleanup(pins.stop)
        return capture

    def run_fresh(self, capture):
        build = self.build | {
            "producer": self.record(self.producer_path.name, self.producer),
            "job": self.record(self.nested_path.name, self.inner_job),
            "selection": self.record("selection.json", self.selected),
        }
        if capture is not None:
            build["execution"] = self.record("execution.json", capture)
        build_path = Path(self.record("build.json", build)["path"])
        with patch.object(audit.cuda, "verify_build", return_value=(q.load(build_path), {
            "binary": self.selected["component_binary"],
        }, {})):
            return audit.verify_fresh_build(self.root, build_path, q.digest(build_path), build["binary"]["path"])

    def test_packet_entrypoints_enforce_fresh_evidence(self):
        from test_q2_cuda import Q2CudaPacketTest

        cpu = Q2CudaPacketTest()
        cpu.setUp()
        cpu.fresh_execution.stop()
        self.addCleanup(cpu.doCleanups)
        cuda = audit.cuda
        capture = self.fresh()
        valid = dict(self.build, inventory=q.identity(cpu.inventory_path_cuda),
                     components=q.identity(cpu.component_path))
        components = cpu.components | {"binary": self.selected["component_binary"]}
        inventory = {row["path"]: row["sha256"] for row in q.load(cpu.inventory_path_cuda)}

        def evidence(payload):
            result = valid | {
                "producer": self.record(self.producer_path.name, self.producer),
                "job": self.record(self.nested_path.name, self.inner_job),
                "selection": self.record("selection.json", self.selected),
            }
            if payload is not None:
                result["execution"] = self.record("execution.json", payload)
            return result

        def invoke(build, output, wrapper=False):
            build_path = Path(self.record("build.json", build)["path"])
            args = ["verify" if wrapper else "prepare", "--build-receipt", str(build_path),
                    "--build-sha256", q.digest(build_path), "--cuda-binary", build["binary"]["path"],
                    "--output", str(output), "--cpu-packet", str(cpu.cpu_packet_path),
                    "--cpu-packet-sha256", cpu.cpu_packet_sha, "--cpu-receipt", str(cpu.cpu_receipt_path),
                    "--cpu-receipt-sha256", cpu.cpu_receipt_sha]
            if not wrapper:
                args.insert(1, "--prepare")
            with (patch.object(sys, "argv", args),
                  patch.object(cuda, "verify_build", return_value=(build, components, inventory)),
                  patch.object(cuda, "verify_cpu", return_value=(
                      cpu.cpu_packet, cpu.profile, cpu.inputs, cpu.lock, cpu.terminal, cpu.cpu_replay)),
                  patch.object(cuda, "owner_sources", return_value={}),
                  patch.object(q, "JOB_RUNNER", Path(cpu.runner["path"])),
                  patch("sys.stdout"), patch("sys.stderr")):
                (audit.main if wrapper else cuda.main)()

        broken = deepcopy(capture)
        broken["phases"]["example"]["working_directory"] = str(self.root / "wrong")
        for wrapper in (False, True):
            for payload in (None, broken):
                output = self.root / f"rejected-{wrapper}"
                with self.subTest(wrapper=wrapper, missing=payload is None):
                    with self.assertRaises(SystemExit) as exc:
                        invoke(evidence(payload), output, wrapper)
                    self.assertEqual(exc.exception.code, 1)
                    self.assertFalse(output.exists())
            output = self.root / f"accepted-{wrapper}"
            build = evidence(capture)
            invoke(build, output, wrapper)
            packet = q.load(output / "packet.json")
            self.assertEqual(packet["build_execution"], build["execution"])
            self.assertIn(cuda.FRESH_VERIFIER, packet["grader_sources"])
            self.assertFalse((output / "sequence-attempt.json").exists())

        packet_path = self.root / "accepted-False/packet.json"
        # Even independently rehashed evidence must match the original executed Cargo phase.
        build = evidence(broken)
        build_path = Path(self.record("build.json", build)["path"])
        packet = q.load(packet_path)
        packet["cuda_build"] = q.identity(build_path)
        packet["build_execution"] = build["execution"]
        q.save(packet_path, packet)
        with patch.object(cuda, "verify_build", return_value=(build, components, inventory)):
            with self.assertRaisesRegex(ValueError, "working directory"):
                cuda.verify_packet(self.root, packet_path, q.digest(packet_path), require_fresh=True)
        self.assertFalse((packet_path.parent / "sequence-attempt.json").exists())

    def test_fresh_build_requires_direct_capture(self):
        capture = self.fresh()
        self.assertEqual(self.run_fresh(capture)["status"], "fresh-execution-verified")
        with self.assertRaisesRegex(ValueError, "requires a direct execution capture"):
            self.run_fresh(None)

    def test_fresh_build_refuses_independently_rehashed_evidence(self):
        capture = self.fresh()
        records = [self.producer, self.inner_job, capture,
                   capture["phases"]["example"], capture["phases"]["components"]]
        for record, field, other, message in (
            (0, "payload_argv", [*capture["payload_argv"][:-1], "unrelated.log"], "different payload"),
            (1, "exact_job_name", "Local\\EdgeSymbio.Query." + "b" * 32, "named Job or producer"),
            (1, "assigned_child_pid", 1234, "assignment and cleanup"),
            (2, "producer_pid", 1234, "named Job or producer"),
            (2, "payload", self.build["log"], "different payload"),
            (3, "working_directory", str(self.root / "unrelated"), "working directory"),
            (4, "artifact", self.selected["artifact"], "linked executable"),
        ):
            with self.subTest(field=field):
                previous = records[record][field]
                records[record][field] = other
                try:
                    with self.assertRaisesRegex(ValueError, message):
                        self.run_fresh(capture)
                finally:
                    records[record][field] = previous

    def test_fresh_build_refuses_cached_executable_with_matching_hashes(self):
        capture = self.fresh()
        log = Path(self.build["log"]["path"])
        row = self.selected["example_cargo_row"]
        original = json.dumps(row)
        row["fresh"] = True
        log.write_text(log.read_text(encoding="utf-8").replace(original, json.dumps(row), 1), encoding="utf-8")
        self.build["log"] = capture["log"] = q.identity(log)
        with self.assertRaisesRegex(ValueError, "cached binary without linking"):
            self.run_fresh(capture)


if __name__ == "__main__":
    unittest.main()
