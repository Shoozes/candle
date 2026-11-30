"""Model-free controls for the single-w3 Windows CPU bundle proof."""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .compare_probes import read_object
from .ternary.contract import bind, canonical, identity
from .ternary.real_bundle import ADMISSION, ASSETS, CANDIDATE_SHA256, DENSE
from .verify_bundle_run import GGUF_LOADER, GGUF_READER, bind_inputs, verify_result


class BundleRunTest(TestCase):
    def put(self, path, value):
        path.write_bytes(canonical(value))
        return identity(path)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        root = self.root
        bundle = root / "bundle"
        bundle.mkdir()
        for name in (ADMISSION, DENSE, *ASSETS.values()):
            (bundle / name).write_bytes(name.encode())
        members = bind(bundle, (ADMISSION, DENSE, *ASSETS.values()))
        export = self.put(root / "export.json", {"bundle": str(bundle), "candidate_sha256": CANDIDATE_SHA256,
                           "files": members, "artifact_bytes": sum(entry["bytes"] for entry in members.values())})
        snapshot = root / "source"
        native = ("candle-examples/examples/lfm3-text.rs", "candle-transformers/src/models/lfm3/real.rs")
        native_files = {}
        for name in (*native, "Cargo.lock"):
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(name.encode())
            native_files[name] = identity(path)["sha256"]
        source = self.put(root / "source.json", {"source": str(snapshot), "base": "base",
                          "lock": native_files.pop("Cargo.lock"), "native_files": native_files})
        cpu = {"device": "cpu", "chunk": 4}
        self.case = {"vocab_size": 32, "context": 5, "tokens": [1, 2, 3, 4, 5], "probes": list(range(8)),
                     "reference": cpu, "candidate": cpu, "max_abs": 0.001}
        case_path = root / "case.json"
        case = {"path": str(case_path), **self.put(case_path, self.case)}
        accounting = {"cache_check_passed": True, "dense_tensor_count": 285, "dense_weight_bytes": 6852291584,
                      "packed_tensor_count": 1, "packed_weight_bytes": 3440640, "shared_embedding_head": True}
        self.reference = {"device": "cpu", "dtype": "f32", "context": 5, "chunk": 4, "tokens": self.case["tokens"],
                          "probes": self.case["probes"], "top_ids": self.case["tokens"],
                          "probe_logits": [[1.0] * 8 for _ in range(5)], **accounting}
        reference_path = root / "reference.json"
        reference = {"path": str(reference_path), **self.put(reference_path, self.reference)}
        self.handoff = root / "cpu-handoff.json"
        handoff = self.put(self.handoff, {"schema": "candle.lfm3.single-w3-cpu-handoff.v1", "status": "cpu-baseline-bound",
                                        "case": case, "cpu_baseline": reference})
        exe, launcher = root / "lfm3-text.exe", root / "launcher.ps1"
        exe.write_bytes(b"example")
        launcher.write_bytes(b"launcher")
        self.plan_path = root / "runtime-plan.json"
        self.plan = {"base": "base", "cpu_handoff_sha256": handoff["sha256"], "case": case, "reference": reference,
                     "acceptance": accounting, "working_directory": str(root),
                     "executable": {"path": str(exe), **identity(exe)}, "launcher": {"path": str(launcher), **identity(launcher)},
                     "export_receipt": export, "source_receipt": source,
                     "arguments": ["--real-bundle", str(bundle), "--tokens", "1,2,3,4,5", "--probes", "0,1,2,3,4,5,6,7",
                                   "--context", "5", "--chunk", "4", "--check-cache"],
                     "limits": {"concurrency_scope": "Executable", "max_job_memory_bytes": 10,
                                "host_reserve_bytes": 2, "timeout_seconds": 60}}
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        self.job, self.log, self.host = root / "job.json", root / "job.log", root / "host.json"

    def seal_run(self, *, report=None, job_updates=None, host_updates=None):
        self.log.write_bytes(b"Probe\n" + canonical(self.reference if report is None else report))
        log = identity(self.log)
        executable = self.plan["executable"]
        job = {"contract": "candle-lfm2-vl-bounded-oracle-v1", "child_exit_code": 0, "termination_reason": "exited",
               "error": None, "job_assigned": True, "assigned_before_resume": True, "resumed": True,
               "pid_absent_after_cleanup": True, "arguments_redacted": False, "concurrency_scope": "Executable",
               "working_directory": str(self.root), "arguments": self.plan["arguments"],
               "executable_path": executable["path"], "executable_bytes": executable["bytes"],
               "executable_sha256": executable["sha256"], "timeout_seconds": 60, "max_job_memory_bytes": 10,
               "peak_job_memory_bytes": 8, "combined_log_path": str(self.log), "combined_log_bytes": log["bytes"],
               "combined_log_sha256": log["sha256"], "started_at_utc": "2026-11-30T20:00:02Z",
               "ended_at_utc": "2026-11-30T20:00:05Z"}
        self.put(self.job, {**job, **(job_updates or {})})
        admission = {field: True for field in ("llama_processes_absent", "model_processes_absent",
                     "build_processes_absent", "physical_memory_probe_complete", "commit_probe_complete",
                     "quiet_host", "python_processes_absent")}
        host = {"schema": "candle-lfm2-vl-resource-preflight-v1", "generated_at_utc": "2026-11-30T20:00:00Z",
                "admission": {**admission, "status": "review"}, "python_processes": [],
                "physical_memory": {"available_physical_bytes": 16},
                "committed_memory": {"headroom_bytes": 16}}
        self.put(self.host, {**host, **(host_updates or {})})

    def check_inputs(self):
        return bind_inputs(self.plan_path, self.plan_sha, self.handoff)

    def check_result(self, *, log=None):
        return verify_result(self.plan, self.case, self.reference, self.job, log or self.log, self.host, 3)

    def set_host_counter_json(self, section, field, token):
        host, _ = read_object(self.host)
        host[section][field] = "raw-byte-counter"
        self.host.write_bytes(canonical(host).replace(b'"raw-byte-counter"', token))

    def test_binds_inputs_and_accepts_the_matching_cpu_report(self):
        _, _, _, binding = self.check_inputs()
        self.assertEqual(binding["executable"], self.plan["executable"])
        self.seal_run()
        result = self.check_result()
        self.assertEqual(result["comparison"], {"positions": 5, "probe_values": 40, "max_abs": 0.0, "rms": 0.0})
        self.assertTrue(result["job_cleanup_verified"])

    def test_binds_the_gguf_only_command_and_published_reader(self):
        package = self.root / "gguf"
        package.mkdir()
        manifest_sha = "a" * 64
        del self.plan["export_receipt"]
        self.plan["gguf_package"] = {"path": str(package), "manifest_sha256": manifest_sha}
        self.plan["arguments"][:2] = ["--real-gguf", str(package), "--gguf-manifest-sha256", manifest_sha]
        source_path = self.root / "source.json"
        source, _ = read_object(source_path)
        loader, reader = (Path(source["source"]) / name for name in (GGUF_LOADER, GGUF_READER))
        loader.parent.mkdir(parents=True, exist_ok=True)
        reader.parent.mkdir(parents=True, exist_ok=True)
        loader.write_bytes(b"loader")
        reader.write_bytes(b"reader\r\n")
        source["native_files"][GGUF_LOADER] = identity(loader)["sha256"]
        source["published_core_gguf_sha256"] = sha256(b"reader\n").hexdigest()
        self.plan["source_receipt"] = self.put(source_path, source)
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        checked_package = {"manifest_sha256": manifest_sha, "tensor_count": 286,
                           "payloads": {DENSE: {"bytes": 3426145792}, "w3.ptq1": {"bytes": 3440640}}}
        with patch("tools.lfm3.verify_bundle_run.real_gguf.verify", return_value=checked_package) as verify:
            _, _, _, bound = self.check_inputs()
            verify.assert_called_once_with(package, manifest_sha)
            self.assertEqual(bound["gguf_package"]["manifest_sha256"], manifest_sha)
            self.seal_run()
            self.assertEqual(self.check_result()["comparison"]["positions"], 5)

            self.plan["arguments"][3] = "0" * 64
            self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
            with self.assertRaisesRegex(ValueError, "bundle-only frozen case"):
                self.check_inputs()

            reader.write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "published Candle GGUF reader differs"):
                self.check_inputs()

    def test_refuses_external_source_arguments_or_changed_bundle_member(self):
        self.plan["arguments"] += ["--weights", "original.safetensors"]
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        with self.assertRaisesRegex(ValueError, "bundle-only frozen case"):
            self.check_inputs()
        (self.root / "bundle" / DENSE).write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "consumed artifact changed"):
            self.check_inputs()

    def test_refuses_wrong_job_detached_log_and_incomplete_cleanup(self):
        self.seal_run(job_updates={"arguments": ["--weights", "original.safetensors"]})
        with self.assertRaisesRegex(ValueError, "command"):
            self.check_result()
        self.seal_run(job_updates={"pid_absent_after_cleanup": False})
        with self.assertRaisesRegex(ValueError, "successful execution and cleanup"):
            self.check_result()
        self.seal_run()
        detached = self.root / "detached.log"
        detached.write_bytes(self.log.read_bytes())
        with self.assertRaisesRegex(ValueError, "unexpected log path"):
            self.check_result(log=detached)

    def test_refuses_failed_cache_residency_tie_and_parity(self):
        for field, value in (("cache_check_passed", False), ("packed_weight_bytes", 1),
                             ("dense_tensor_count", 284), ("shared_embedding_head", False)):
            with self.subTest(field=field):
                self.seal_run(report={**self.reference, field: value})
                with self.assertRaisesRegex(ValueError, field):
                    self.check_result()
        changed = deepcopy(self.reference)
        changed["probe_logits"][4][0] += 0.01
        self.seal_run(report=changed)
        with self.assertRaisesRegex(ValueError, "logit mismatch at position 4"):
            self.check_result()

    def test_refuses_stale_host_sample_and_over_budget_job(self):
        self.seal_run(host_updates={"generated_at_utc": "2026-11-30T19:59:58Z"})
        with self.assertRaisesRegex(ValueError, "approved time window"):
            self.check_result()
        self.seal_run(job_updates={"peak_job_memory_bytes": 11})
        with self.assertRaisesRegex(ValueError, "limits differ"):
            self.check_result()

    def test_requires_integer_host_counters_at_or_above_the_floor(self):
        for section, field in (("physical_memory", "available_physical_bytes"),
                               ("committed_memory", "headroom_bytes")):
            for token in (b"1e400", b"true", b"16.0", b"-1"):
                with self.subTest(field=field, token=token):
                    self.seal_run()
                    self.set_host_counter_json(section, field, token)
                    with self.assertRaisesRegex(ValueError, "host memory counters must be nonnegative integer byte counts"):
                        self.check_result()
            self.seal_run()
            self.set_host_counter_json(section, field, b"11")
            with self.assertRaisesRegex(ValueError, "host report does not prove the CPU resource envelope"):
                self.check_result()

        self.seal_run(host_updates={"physical_memory": {"available_physical_bytes": 12},
                                    "committed_memory": {"headroom_bytes": 12}})
        self.assertEqual(self.check_result()["status"], "bundle-cpu-parity-verified")

    def test_requires_integer_plan_memory_limits(self):
        original = self.plan["limits"].copy()
        for field, values in (("max_job_memory_bytes", (True, 0, 10.0)),
                              ("host_reserve_bytes", (False, -1, 2.0))):
            for value in values:
                with self.subTest(field=field, value=value):
                    self.plan["limits"] = {**original, field: value}
                    self.seal_run()
                    with self.assertRaisesRegex(ValueError, "positive integer Job cap and nonnegative integer host reserve"):
                        self.check_result()

    def test_refuses_inconsistent_quiet_host_fields(self):
        for field, value in (("status", "blocked"), ("quiet_host", 1), ("python_processes_absent", False),
                             ("python_processes", [{"pid": 12345}]), ("python_processes", None)):
            with self.subTest(field=field, value=value):
                self.seal_run()
                host, _ = read_object(self.host)
                section = host if field == "python_processes" else host["admission"]
                section[field] = value
                self.put(self.host, host)
                with self.assertRaisesRegex(ValueError, "does not prove stock quiet-host admission"):
                    self.check_result()

    def test_worker_exception_requires_matching_plan_sample_and_identities(self):
        self.seal_run()
        approval_path, worker_path = self.root / "approval.json", self.root / "workers.json"
        approval = {"schema": "candle.lfm3.cpu-worker-approval.v1", "scope": "verified-genace-python-only",
                    "plan_sha256": self.plan_sha, "classifier_sha256": "e" * 64}
        approval_sha = self.put(approval_path, approval)["sha256"]
        host, _ = read_object(self.host)
        host["admission"].update(status="blocked", quiet_host=False, python_processes_absent=False)
        record = {"pid": 123, "parent_pid": 456, "started_at_utc": "2026-11-30T19:00:00Z"}
        host["python_processes"] = [{**record, "name": "python", "path": sys.executable}]
        proof = {"schema": "candle.lfm3.cpu-worker-admission.v1", "preflight_sha256": self.put(self.host, host)["sha256"],
                 "verified_at_utc": "2026-11-30T20:00:01Z", "admitted": True, "refusals": [],
                 "approval_sha256": approval_sha, "plan_sha256": self.plan_sha,
                 "classifier_sha256": approval["classifier_sha256"], "workers": [{**record, "executable": sys.executable}]}
        inputs = dict(worker_path=worker_path, approval_path=approval_path, approval_sha=approval_sha, plan_sha=self.plan_sha)
        arguments = (self.plan, self.case, self.reference, self.job, self.log, self.host, 3)
        worker_sha = self.put(worker_path, proof)["sha256"]
        result = verify_result(*arguments, **inputs)
        self.assertEqual(result["worker_admission_sha256"], worker_sha)
        self.assertEqual(result["worker_approval_sha256"], approval_sha)
        self.assertEqual(result["preflight_status"], "blocked")
        for field, value in (("plan_sha256", "0" * 64), ("preflight_sha256", "0" * 64),
                             ("verified_at_utc", "2026-11-30T20:00:03Z"), ("refusals", [123]), ("workers", [])):
            with self.subTest(field=field):
                self.put(worker_path, {**proof, field: value})
                with self.assertRaisesRegex(ValueError, "CPU worker admission does not"):
                    verify_result(*arguments, **inputs)
        with self.assertRaisesRegex(ValueError, "requires the approval file and its digest"):
            verify_result(*arguments, worker_path=worker_path)

    def test_cli_refuses_invalid_preflight_without_writing_a_result(self):
        self.seal_run()
        output = self.root / "verification.json"
        command = [sys.executable, "-B", "-m", "tools.lfm3.verify_bundle_run", "verify",
                   "--plan", str(self.plan_path), "--plan-sha256", self.plan_sha,
                   "--cpu-handoff", str(self.handoff), "--job", str(self.job), "--log", str(self.log),
                   "--preflight", str(self.host), "--max-preflight-age-seconds", "3", "--output", str(output)]
        self.set_host_counter_json("committed_memory", "headroom_bytes", b"1e400")
        rejected = subprocess.run(command, capture_output=True, text=True, check=False, timeout=15)
        self.assertEqual(rejected.returncode, 1)
        self.assertIn("host memory counters must be nonnegative integer byte counts", rejected.stderr)
        self.assertFalse(output.exists())

        self.seal_run()
        host, _ = read_object(self.host)
        host["admission"].update(status="blocked", quiet_host=False, python_processes_absent=False)
        host["python_processes"] = [{"pid": 12345}]
        self.put(self.host, host)
        rejected = subprocess.run(command, capture_output=True, text=True, check=False, timeout=15)
        self.assertEqual(rejected.returncode, 1)
        self.assertIn("CPU preflight does not prove stock quiet-host admission", rejected.stderr)
        self.assertFalse(output.exists())

        self.seal_run()
        accepted = subprocess.run(command, capture_output=True, text=True, check=False, timeout=15)
        self.assertEqual(accepted.returncode, 0, accepted.stderr)
        result, _ = read_object(output)
        self.assertEqual(result["status"], "bundle-cpu-parity-verified")
