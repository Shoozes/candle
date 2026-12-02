"""Model-free tests for fail-closed QAD-Q2 CUDA sequence orchestration."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from threading import Thread
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch


import q2_cuda_sequence as sequence
import q2_cuda_windows as windows


class CudaSequenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="candle-q2-sequence-")
        self.root = Path(self.temp.name)
        self.packet_sha256 = hashlib.sha256(b"inert-test-packet").hexdigest()
        self.children = [
            {"id": "candle_cuda-arithmetic", "evidence": str(self.root / "arithmetic.job.json"),
             "combined_log": str(self.root / "arithmetic.log"), "timeout_seconds": 5},
            {"id": "candle_cuda-unicode", "evidence": str(self.root / "unicode.job.json"),
             "combined_log": str(self.root / "unicode.log"), "timeout_seconds": 5},
        ]
        self.packet = {
            "children": self.children,
            "limits": {"wall_seconds": 600, "children": 2},
            "execution_allowed": False,
            "attempts": 1,
            "retries": 0,
            "production_runs_performed": 0,
            "stop_on_any_failure": True,
        }
        self.admitted = []
        self.launched = []
        self.graded = []
        self.job_results = {}

    def tearDown(self):
        self.temp.cleanup()

    def admit(self, child, remaining_seconds):
        self.admitted.append(child["id"])
        self.assertGreater(remaining_seconds, 0)

    def launch(self, child):
        self.launched.append(child["id"])
        Path(child["evidence"]).write_text("synthetic Job receipt", encoding="utf-8")
        Path(child["combined_log"]).write_text("synthetic output", encoding="utf-8")

    def grade(self, case_name):
        self.graded.append(case_name)
        child = self.children[0 if case_name == "arithmetic" else 1]
        receipt_path = self.root / f"{case_name}-grade.json"
        report = {
            "status": "passed",
            "case": case_name,
            "packet_sha256": self.packet_sha256,
            "job": self.job_results[child["id"]][1],
        }
        receipt_path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
        report["grade_receipt"] = {"path": str(receipt_path), "bytes": receipt_path.stat().st_size,
                                   "sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest()}
        return report

    def run_sequence(self, *, check_job=None, monotonic=None):
        kwargs = {"admit": self.admit, "launch": self.launch, "grade": self.grade}
        if monotonic is not None:
            kwargs["monotonic"] = monotonic
        if check_job is None:
            check_job = lambda child: self.job_results[child["id"]]
        with patch.object(sequence.q2_cpu, "check_job", side_effect=check_job):
            return sequence.run_cuda_sequence(self.packet, self.packet_sha256, **kwargs)

    def test_job_failure_consumes_attempt_and_never_dispatches_unicode(self):
        def failed_job(child):
            raise ValueError("synthetic Job refusal")

        with self.assertRaisesRegex(ValueError, "synthetic Job refusal"):
            self.run_sequence(check_job=failed_job)

        self.assertEqual(self.admitted, ["candle_cuda-arithmetic"])
        self.assertEqual(self.launched, ["candle_cuda-arithmetic"])
        self.assertEqual(self.graded, [])
        self.assertFalse(Path(self.children[1]["evidence"]).exists())
        self.assertFalse(Path(self.children[1]["combined_log"]).exists())
        marker = self.root / "sequence-attempt.json"
        self.assertTrue(marker.is_file(), "the failed launch must consume its one-shot attempt")
        with self.assertRaisesRegex(ValueError, "output already exists: sequence-attempt.json"):
            self.run_sequence()
        self.assertEqual(self.launched, ["candle_cuda-arithmetic"])

    def test_grade_failure_consumes_attempt_and_never_dispatches_unicode(self):
        self.job_results[self.children[0]["id"]] = ({"probe": "arithmetic"}, {"job": "checked-arithmetic-job"})

        def failed_grade(case_name):
            self.graded.append(case_name)
            raise ValueError("synthetic arithmetic grade failure")

        with patch.object(sequence.q2_cpu, "check_job", side_effect=lambda child: self.job_results[child["id"]]):
            with self.assertRaisesRegex(ValueError, "synthetic arithmetic grade failure"):
                sequence.run_cuda_sequence(
                    self.packet, self.packet_sha256, admit=self.admit, launch=self.launch,
                    grade=failed_grade,
                )

        self.assertEqual(self.admitted, ["candle_cuda-arithmetic"])
        self.assertEqual(self.launched, ["candle_cuda-arithmetic"])
        self.assertEqual(self.graded, ["arithmetic"])
        self.assertFalse(Path(self.children[1]["evidence"]).exists())
        self.assertFalse(Path(self.children[1]["combined_log"]).exists())
        self.assertTrue((self.root / "sequence-attempt.json").is_file())

    def test_success_requires_exact_order_job_and_grade_bindings(self):
        self.job_results.update({
            self.children[0]["id"]: ({"probe": "arithmetic"}, {"job": "checked-arithmetic-job"}),
            self.children[1]["id"]: ({"probe": "unicode"}, {"job": "checked-unicode-job"}),
        })
        result = self.run_sequence()
        self.assertEqual(self.admitted, [child["id"] for child in self.children])
        self.assertEqual(self.launched, [child["id"] for child in self.children])
        self.assertEqual(self.graded, ["arithmetic", "unicode"])
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["packet_sha256"], self.packet_sha256)

    def test_grade_order_mismatch_is_rejected_before_unicode_launch(self):
        self.job_results[self.children[0]["id"]] = ({"probe": "arithmetic"}, {"job": "checked-arithmetic-job"})

        def wrong_grade(case_name):
            report = self.grade(case_name)
            report["case"] = "unicode"
            return report

        with patch.object(sequence.q2_cpu, "check_job", side_effect=lambda child: self.job_results[child["id"]]):
            with self.assertRaises(ValueError):
                sequence.run_cuda_sequence(
                    self.packet, self.packet_sha256, admit=self.admit, launch=self.launch,
                    grade=wrong_grade,
                )
        self.assertEqual(self.launched, ["candle_cuda-arithmetic"])
        self.assertFalse(Path(self.children[1]["evidence"]).exists())
        self.assertFalse(Path(self.children[1]["combined_log"]).exists())

    def test_expired_sequence_budget_fails_before_admission(self):
        ticks = iter([0.0, 1000.0])
        with self.assertRaises(ValueError):
            self.run_sequence(monotonic=lambda: next(ticks))
        self.assertEqual(self.admitted, [])
        self.assertEqual(self.launched, [])

    def test_arithmetic_receipt_change_during_unicode_admission_blocks_launch(self):
        self.job_results[self.children[0]["id"]] = ({}, {"job": "checked-arithmetic-job"})

        def change_grade(child, remaining):
            self.admit(child, remaining)
            if child["id"] == "candle_cuda-unicode":
                (self.root / "arithmetic-grade.json").write_text("changed", encoding="utf-8")

        with patch.object(sequence.q2_cpu, "check_job", side_effect=lambda child: self.job_results[child["id"]]):
            with self.assertRaisesRegex(ValueError, "arithmetic grade receipt"):
                sequence.run_cuda_sequence(self.packet, self.packet_sha256, admit=change_grade,
                                           launch=self.launch, grade=self.grade)
        self.assertEqual(self.admitted, [child["id"] for child in self.children])
        self.assertEqual(self.launched, ["candle_cuda-arithmetic"])
        self.assertFalse(Path(self.children[1]["evidence"]).exists())
        self.assertFalse(Path(self.children[1]["combined_log"]).exists())

    @unittest.skipUnless(os.name == "nt" and shutil.which("pwsh"), "native Windows Job integration")
    def test_native_bounded_cmd_jobs_follow_the_same_sequence(self):
        self.run_native_sequence(0)

    @unittest.skipUnless(os.name == "nt" and shutil.which("pwsh"), "native Windows Job integration")
    def test_native_arithmetic_child_failure_releases_job_and_never_starts_unicode(self):
        self.run_native_sequence(7)

    def run_native_sequence(self, child_exit):
        runner = Path(__file__).with_name("run-bounded-oracle.ps1").resolve()
        system_cmd = Path(os.environ["WINDIR"]) / "System32" / "cmd.exe"
        if not system_cmd.is_file():
            self.skipTest("cmd.exe unavailable")
        cmd = self.root / f"{self.root.name}.exe"
        shutil.copy2(system_cmd, cmd)
        fixture = self.root / "emit-probe.cmd"
        fixture.write_text(
            '@echo {"input_token_ids":[1],"probe_token_ids":[2],"probe_top1":[3],"probe_logits":[[0.5]]}\n'
            f"@exit /b {child_exit}\n",
            encoding="utf-8",
        )
        native_children = []
        for case in ("arithmetic", "unicode"):
            native_children.append({
                "id": f"candle_cuda-{case}",
                "executable": str(cmd),
                "executable_bytes": cmd.stat().st_size,
                "executable_sha256": hashlib.sha256(cmd.read_bytes()).hexdigest(),
                "arguments": ["/d", "/c", str(fixture)],
                "working_directory": str(self.root),
                "timeout_seconds": 10,
                "max_job_memory_bytes": 134217728,
                "combined_log": str(self.root / f"{case}.log"),
                "evidence": str(self.root / f"{case}.job.json"),
            })
        packet = dict(self.packet, children=native_children)
        launched = []

        def ps_literal(value):
            return "'" + str(value).replace("'", "''") + "'"

        def native_launch(child):
            launched.append(child["id"])
            arg_list = "@(" + ", ".join(map(ps_literal, child["arguments"])) + ")"
            command = (
                f"& {ps_literal(runner)} -FilePath {ps_literal(child['executable'])} -ArgumentList {arg_list} "
                f"-WorkingDirectory {ps_literal(child['working_directory'])} "
                f"-TimeoutSeconds {child['timeout_seconds']} "
                f"-MaxJobMemoryBytes {child['max_job_memory_bytes']} "
                f"-EvidencePath {ps_literal(child['evidence'])} -LogPath {ps_literal(child['combined_log'])}"
            )
            completed = subprocess.run(
                ["pwsh", "-NoProfile", "-Command", command],
                cwd=self.root, capture_output=True, text=True, timeout=20,
            )
            if completed.returncode != 0:
                raise ValueError(completed.stderr or completed.stdout)

        def native_grade(case_name):
            child = native_children[0 if case_name == "arithmetic" else 1]
            _, job = sequence.q2_cpu.check_job(child)
            report = {"status": "passed", "case": case_name,
                      "packet_sha256": self.packet_sha256, "job": job}
            grade_path = self.root / f"{case_name}-grade.json"
            grade_path.write_text(json.dumps(report, sort_keys=True) + "\n", encoding="utf-8")
            report["grade_receipt"] = sequence.q2_cpu.identity(grade_path)
            return report

        arguments = {"admit": self.admit, "launch": native_launch, "grade": native_grade}
        if child_exit == 0:
            result = sequence.run_cuda_sequence(packet, self.packet_sha256, **arguments)
            self.assertEqual(result["status"], "passed")
            self.assertEqual(launched, [child["id"] for child in native_children])
        else:
            with self.assertRaisesRegex(ValueError, f"bounded oracle exited with code {child_exit}"):
                sequence.run_cuda_sequence(packet, self.packet_sha256, **arguments)
            arithmetic = sequence.q2_cpu.load(Path(native_children[0]["evidence"]))
            self.assertEqual(arithmetic["child_exit_code"], child_exit)
            self.assertTrue(arithmetic["pid_absent_after_cleanup"])
            self.assertEqual(launched, ["candle_cuda-arithmetic"])
            self.assertFalse(Path(native_children[1]["evidence"]).exists())
            self.assertFalse(Path(native_children[1]["combined_log"]).exists())


class CudaWindowsTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.client = {"pid": 42, "path": "desktop.exe", "started_at_utc": self.now.isoformat()}
        self.approval = {"expires_at_utc": (self.now + timedelta(minutes=10)).isoformat(),
                         "minimum_free_bytes": 12, "ceiling_bytes": 20, "release_tolerance_bytes": 2,
                         "baseline_clients": [self.client]}
        self.sample = {"observed_at_utc": self.now.isoformat(), "free_bytes": 22, "used_bytes": 2,
                       "total_bytes": 24, "compute_clients": [self.client]}
        self.controller = {"pid": os.getpid(), "path": sys.executable,
                           "started_at_utc": self.now.isoformat()}
        self.host = {"schema": "candle-lfm2-vl-resource-preflight-v1", "generated_at_utc": self.now.isoformat(),
                     "admission": {"physical_memory_probe_complete": True, "commit_probe_complete": True,
                                   "model_processes_absent": True, "llama_processes_absent": True,
                                   "build_processes_absent": True, "python_processes_absent": False,
                                   "quiet_host": False},
                     "python_processes": [{"pid": self.controller["pid"], "path": self.controller["path"],
                                           "started_at_utc": self.controller["started_at_utc"], "name": "python"}],
                     "build_processes": [], "model_processes": [], "llama_processes": [],
                     "physical_memory": {"available_physical_bytes": 40}, "committed_memory": {"headroom_bytes": 43}}
        self.limits = {"minimum_host_available_bytes": 26, "minimum_commit_headroom_bytes": 26}

    def verified_worker_fixture(self):
        worker = {"pid": 73, "parent_pid": self.controller["pid"],
                  "executable": str(Path(sys.executable).resolve()),
                  "started_at_utc": (self.now - timedelta(seconds=2)).isoformat()}
        classifier_path = Path(__file__).resolve()
        classifier = {"path": str(classifier_path), "bytes": classifier_path.stat().st_size,
                      "sha256": hashlib.sha256(classifier_path.read_bytes()).hexdigest()}
        policy = {"mode": "verified-genace", "classifier": classifier, "workers": [worker]}
        readback = {"memory_floors_passed": True, "model_and_build_census_clear": True,
                    "verified_genace": [worker],
                    "rejected_python": [{"pid": self.controller["pid"], "reason": "controller"}]}
        host = dict(self.host, python_processes=[
            {"pid": self.controller["pid"], "parent_pid": os.getppid(), "path": self.controller["path"],
             "started_at_utc": self.controller["started_at_utc"], "name": "python"},
            {"pid": worker["pid"], "parent_pid": worker["parent_pid"], "path": worker["executable"],
             "started_at_utc": worker["started_at_utc"], "name": "python"},
        ])
        host["admission"] = dict(host["admission"], python_processes_absent=False)
        return policy, readback, host, worker

    def check_admission(self, host=None, approval=None, worker_readback=None):
        with patch.object(windows, "read_controller_identity", return_value=self.controller):
            return windows.check_admission(host or self.host, self.sample, approval or self.approval,
                                          self.limits, 300, 8, now=self.now,
                                          worker_readback=worker_readback)

    def test_verified_genace_workers_are_an_explicit_exact_opt_in(self):
        policy, readback, host, _ = self.verified_worker_fixture()
        approval = dict(self.approval, host_worker_policy=policy)
        self.check_admission(host, approval, readback)

        for candidate_approval, candidate_readback in (
                (self.approval, readback), (approval, None), (approval, dict(readback, model_and_build_census_clear=False))):
            with self.subTest(policy=bool(candidate_approval.get("host_worker_policy")),
                              readback=bool(candidate_readback)), self.assertRaises(ValueError):
                self.check_admission(host, candidate_approval, candidate_readback)

    def test_verified_genace_worker_identity_must_match_every_process_binding(self):
        policy, readback, host, worker = self.verified_worker_fixture()
        approval = dict(self.approval, host_worker_policy=policy)
        changes = (
            (dict(worker, pid=worker["pid"] + 1), "pid reuse"),
            (dict(worker, parent_pid=worker["parent_pid"] + 1), "parent mismatch"),
            (dict(worker, executable=str(Path(worker["executable"]).with_name("other-python.exe"))), "path mismatch"),
            (dict(worker, started_at_utc=(self.now + timedelta(seconds=1)).isoformat()), "start mismatch"),
        )
        for changed, label in changes:
            with self.subTest(identity=label):
                changed_policy = dict(policy, workers=[changed])
                changed_approval = dict(approval, host_worker_policy=changed_policy)
                with self.assertRaises(ValueError):
                    self.check_admission(host, changed_approval, readback)

        unknown = dict(host, python_processes=host["python_processes"] + [
            {"pid": 74, "parent_pid": worker["parent_pid"], "path": worker["executable"],
             "started_at_utc": worker["started_at_utc"], "name": "python"}])
        with self.assertRaises(ValueError):
            self.check_admission(unknown, approval, readback)

    def test_verified_genace_policy_rejects_duplicate_and_malformed_members(self):
        policy, readback, host, worker = self.verified_worker_fixture()
        approval = dict(self.approval, host_worker_policy=policy)
        for workers, observed in (([worker, worker], readback), ([{}], readback),
                                  ([worker], dict(readback, verified_genace=[worker, worker]))):
            with self.subTest(count=len(workers), observed=len(observed["verified_genace"])), self.assertRaises(ValueError):
                self.check_admission(host, dict(approval, host_worker_policy=dict(policy, workers=workers)), observed)

    def test_admission_requires_memory_slot_and_exact_desktop_identities(self):
        with patch.object(windows, "read_controller_identity", return_value=self.controller):
            windows.check_admission(self.host, self.sample, self.approval, self.limits, 300, 8, now=self.now)
        reused = dict(self.client, started_at_utc=(self.now + timedelta(seconds=1)).isoformat())
        for sample, approval, timeout, error in (
            (dict(self.sample, compute_clients=[reused]), self.approval, 300, "unreviewed compute client"),
            (dict(self.sample, used_bytes=14, free_bytes=12), self.approval, 300, "VRAM admission refused"),
            (self.sample, self.approval, 601, "slot expires"),
        ):
            with self.subTest(error=error), patch.object(windows, "read_controller_identity",
                                                         return_value=self.controller), self.assertRaisesRegex(ValueError, error):
                windows.check_admission(self.host, sample, approval, self.limits, timeout, 8, now=self.now)

    def test_admission_refuses_unresolved_or_reused_python_and_competing_workloads(self):
        row, = self.host["python_processes"]
        cases = (
            (dict(self.host, python_processes=[dict(row, pid=row["pid"] + 1)]), "mismatched"),
            (dict(self.host, python_processes=[dict(row, path=str(Path(sys.executable).with_name("other-python.exe")))]),
             "mismatched"),
            (dict(self.host, python_processes=[dict(row, started_at_utc=(self.now + timedelta(seconds=1)).isoformat())]),
             "mismatched"),
            (dict(self.host, python_processes=[dict(row, pid=None)]), "unresolved"),
            (dict(self.host, python_processes=[]), "exactly the controller"),
            (dict(self.host, python_processes=self.host["python_processes"] * 2), "exactly the controller"),
            (dict(self.host, build_processes=[{"name": "cargo"}]), "unapproved build"),
            (dict(self.host, model_processes=[{"name": "lfm2-moe-QAD-Q2"}]), "unapproved build"),
            (dict(self.host, llama_processes=[{"name": "llama-server"}]), "unapproved build"),
        )
        for host, error in cases:
            with self.subTest(error=error), patch.object(
                    windows, "read_controller_identity", return_value=self.controller), self.assertRaisesRegex(ValueError, error):
                windows.check_admission(host, self.sample, self.approval, self.limits, 300, 8, now=self.now)

    @unittest.skipUnless(os.name == "nt", "native Windows census identity")
    def test_native_preflight_reports_this_python_identity(self):
        controller = windows.read_controller_identity()
        result = windows.powershell(windows.PREFLIGHT, "-AsJson", timeout=30)
        host = windows.read_probe(result)
        matching = [process for process in host["python_processes"]
                    if process.get("pid") == controller["pid"]]
        self.assertEqual(len(matching), 1)
        self.assertEqual(windows.check_controller_python(
            dict(host, python_processes=matching), controller), matching[0])

    def test_approval_binds_packet_and_source_bytes(self):
        approval = dict(self.approval, schema=windows.SCHEMA, packet_sha256="a" * 64, attempts=1, retries=0,
                        exclusive_slot="fixture", device={"name": "NVIDIA GeForce RTX 4090",
                        "uuid": f"GPU-{uuid4()}", "driver": "1.00"},
                        tools={path.name: sequence.q2_cpu.digest(path) for path in windows.TOOLS},
                        nvidia_smi=sequence.q2_cpu.identity(Path(sys.executable)))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "approval.json"
            windows.write_receipt(path, approval)
            digest = sequence.q2_cpu.digest(path)
            self.assertEqual(windows.check_approval(path, digest, "a" * 64, 8), approval)
            with self.assertRaisesRegex(ValueError, "selected one-shot packet"):
                windows.check_approval(path, digest, "b" * 64, 8)
            with self.assertRaisesRegex(ValueError, "approval digest changed"):
                windows.check_approval(path, "c" * 64, "a" * 64, 8)

            policy, _, _, _ = self.verified_worker_fixture()
            candidate = dict(approval, host_worker_policy=policy)
            path.unlink()
            windows.write_receipt(path, candidate)
            digest = sequence.q2_cpu.digest(path)
            with self.assertRaisesRegex(ValueError, "classifier differs"):
                windows.check_approval(path, digest, "a" * 64, 8)
            with patch.object(windows, "WORKER_CLASSIFIER_SHA256", policy["classifier"]["sha256"]):
                self.assertEqual(windows.check_approval(path, digest, "a" * 64, 8), candidate)

    @unittest.skipUnless(os.name == "nt" and shutil.which("pwsh"), "native classifier hash check")
    def test_native_worker_probe_refuses_changed_classifier_before_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "classifier.ps1"
            script.write_text("throw 'fixture executed unexpectedly'", encoding="utf-8")
            policy = {"classifier": {"path": str(script)}}
            with self.assertRaisesRegex(ValueError, "classifier hash changed"):
                windows.read_genace_workers({}, policy, 1)

    def test_residency_requires_in_job_growth_ceiling_and_release(self):
        def at(second):
            return (self.now + timedelta(seconds=second)).isoformat()

        job = {"started_at_utc": at(1), "ended_at_utc": at(3), "pid_absent_after_cleanup": True,
               "stop_event_enabled": True}
        after = dict(self.sample, observed_at_utc=at(4), used_bytes=3)
        samples = [{"observed_at_utc": at(2), "used_bytes": 13}]
        self.assertEqual(windows.check_residency(job, self.sample, after, samples, self.approval, 8), 13)
        for observed, postflight, error in (
            ([dict(samples[0], observed_at_utc=at(0))], after, "lacks sampled device residency"),
            ([dict(samples[0], used_bytes=21)], after, "exceed the reviewed VRAM ceiling"),
            (samples, dict(after, used_bytes=9), "did not return"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                windows.check_residency(job, self.sample, postflight, observed, self.approval, 8)

    @unittest.skipUnless(os.name == "nt", "native Windows owner")
    def test_owner_refuses_unicode_when_arithmetic_has_no_residency_proof(self):
        approval = dict(self.approval, exclusive_slot="test", device={"uuid": f"GPU-{uuid4()}"},
                        nvidia_smi={"path": "fixture-smi"})
        launched = []

        def respond(script, *args, timeout, request=None, env=None):
            if script == windows.PREFLIGHT:
                response = self.host
            elif args[-1] == "Probe":
                response = self.sample
            else:
                child = request["child"]
                launched.append(child["id"])
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], approval["device"]["uuid"])
                windows.write_receipt(Path(child["evidence"]), {"started_at_utc": self.now.isoformat(),
                    "ended_at_utc": (self.now + timedelta(seconds=1)).isoformat(),
                    "pid_absent_after_cleanup": True, "stop_event_enabled": True})
                windows.write_receipt(Path(request["directory"]) / "gpu-samples.json", [])
                self.sample["observed_at_utc"] = (self.now + timedelta(seconds=2)).isoformat()
                response = {}
            return subprocess.CompletedProcess([], 0, json.dumps(response), "")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            children = [{"id": f"candle_cuda-{case}", "evidence": str(directory / f"{case}.job.json"),
                         "combined_log": str(directory / f"{case}.log"), "timeout_seconds": 10,
                         "environment": {}} for case in ("arithmetic", "unicode")]
            packet = {"execution_allowed": False, "attempts": 1, "retries": 0, "production_runs_performed": 0,
                      "stop_on_any_failure": True, "children": children, "model_metadata": {"packed_expert_bytes": 8},
                      "limits": self.limits | {"children": 2, "wall_seconds": 600}}
            with (patch.object(windows.q2_cuda, "verify_packet", return_value=(packet,)),
                  patch.object(windows.q2_cuda, "grade") as grade,
                  patch.object(windows, "check_approval", return_value=approval),
                  patch.object(windows, "read_controller_identity", return_value=self.controller),
                  patch.object(windows, "powershell", side_effect=respond),
                  self.assertRaisesRegex(ValueError, "lacks sampled device residency")):
                windows.run(directory / "packet.json", "a" * 64, directory / "approval.json", "b" * 64)
            grade.assert_not_called()
            self.assertEqual(launched, ["candle_cuda-arithmetic"])
            self.assertFalse((directory / "unicode.job.json").exists())
            terminal, = directory.glob("windows-owner-*/terminal.json")
            self.assertEqual(sequence.q2_cpu.load(terminal)["status"], "failed")

    @unittest.skipUnless(os.name == "nt", "native Windows owner refusal")
    def test_initial_owner_refusal_leaves_sequence_and_job_outputs_absent(self):
        approval = dict(self.approval, exclusive_slot="test", device={"uuid": f"GPU-{uuid4()}"},
                        nvidia_smi={"path": "fixture-smi"})
        launched = []

        def respond(script, *args, timeout, request=None, env=None):
            if script == windows.PREFLIGHT:
                blocked = dict(self.host, build_processes=[{"name": "cargo"}])
                blocked["admission"] = dict(blocked["admission"], build_processes_absent=False)
                response = blocked
            else:
                response = self.sample
            return subprocess.CompletedProcess([], 0, json.dumps(response), "")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            children = [{"id": f"candle_cuda-{case}", "evidence": str(directory / f"{case}.job.json"),
                         "combined_log": str(directory / f"{case}.log"), "timeout_seconds": 10,
                         "environment": {}} for case in ("arithmetic", "unicode")]
            packet = {"execution_allowed": False, "attempts": 1, "retries": 0, "production_runs_performed": 0,
                      "stop_on_any_failure": True, "children": children, "model_metadata": {"packed_expert_bytes": 8},
                      "limits": self.limits | {"children": 2, "wall_seconds": 600}}
            with (patch.object(windows.q2_cuda, "verify_packet", return_value=(packet,)),
                  patch.object(windows.q2_cuda, "grade") as grade,
                  patch.object(windows, "check_approval", return_value=approval),
                  patch.object(windows, "read_controller_identity", return_value=self.controller),
                  patch.object(windows, "powershell", side_effect=respond),
                  self.assertRaisesRegex(ValueError, "competing model admission refused")):
                windows.run(directory / "packet.json", "a" * 64, directory / "approval.json", "b" * 64)
            grade.assert_not_called()
            self.assertFalse((directory / "sequence-attempt.json").exists())
            self.assertFalse(Path(children[0]["evidence"]).exists())
            self.assertFalse(Path(children[0]["combined_log"]).exists())
            owner_dirs = list(directory.glob("windows-owner-*"))
            self.assertEqual(len(owner_dirs), 1)
            self.assertFalse((owner_dirs[0] / "owner.json").exists())

    @unittest.skipUnless(os.name == "nt", "native Windows mutex")
    def test_device_mutex_refuses_competing_owner_and_releases(self):
        uuid = f"GPU-{uuid4()}"
        observations = []

        def compete():
            try:
                with windows.device_mutex(uuid):
                    observations.append("admitted")
            except ValueError:
                observations.append("refused")

        with windows.device_mutex(uuid):
            thread = Thread(target=compete)
            thread.start()
            thread.join(timeout=5)
            self.assertEqual(observations, ["refused"])
        with windows.device_mutex(uuid):
            pass


if __name__ == "__main__":
    unittest.main()
