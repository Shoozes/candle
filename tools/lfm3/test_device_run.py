"""Model-free receipt controls for the real packed CUDA acceptance boundary."""

from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from .prepare_device_run import prepare
from .ternary.contract import canonical, identity
from .verify_device_run import OBSERVATIONS, PLAN, RESIDENCY, device_case, verify


class DeviceRunTest(unittest.TestCase):
    def put(self, path, value):
        path.write_bytes(canonical(value))
        return {"path": str(path), **identity(path)}

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        root = self.root
        self.case = {"vocab_size": 32, "context": 5, "tokens": [1, 2, 3, 4, 5], "probes": list(range(8)),
                     "reference": {"device": "cpu", "chunk": 4}, "candidate": {"device": "cpu", "chunk": 4},
                     "max_abs": 0.001}
        self.cpu = {"device": "cpu", "dtype": "f32", "context": 5, "chunk": 4, "tokens": self.case["tokens"],
                    "probes": self.case["probes"], "top_ids": self.case["tokens"],
                    "probe_logits": [[1.0] * 8 for _ in range(5)], "cache_check_passed": True, **RESIDENCY}
        self.candidate = dict(self.cpu, device="cuda:1", packed_device="cuda:1")
        assets = {}
        for name in ("checkpoint", "config", "packed_w3", "executable", "source_receipt", "admission"):
            path = root / name
            path.write_bytes(name.encode())
            assets[name] = {"path": str(path), **identity(path)}
        self.asset_paths = assets
        admission = assets["admission"].copy()
        admission_path = admission.pop("path")
        flags = {"--weights": "checkpoint", "--config": "config", "--packed-w3": "packed_w3", "--real-admission": "admission"}
        self.cpu_args = [part for flag, name in flags.items() for part in (flag, assets[name]["path"])] + ["--check-cache"]
        packet = self.put(root / "packet.json", {"candidate": {"arguments": self.cpu_args}, "admission": admission_path,
                                                  "files": {admission_path: admission}})
        handoff = self.put(root / "handoff.json", {"schema": "candle.lfm3.single-w3-cpu-handoff.v1", "status": "cpu-baseline-bound",
                           "packed_role": "model.layers.0.feed_forward.w3.weight", "tied_role": "model.embed_tokens.weight",
                           "case": self.put(root / "case.json", self.case), "cpu_baseline": self.put(root / "cpu.json", self.cpu),
                           "packet": packet, "assets": {name: assets[name] for name in ("checkpoint", "config", "packed_w3")}})
        self.device = {"ordinal": 1, "uuid": "GPU-fixture", "name": "fixture", "driver_version": "1", "runtime_version": "1"}
        self.plan_path, self.job_path = root / "plan.json", root / "job.json"
        self.log, self.observations = root / "job.log", root / "observations.json"
        self.plan = {"schema": PLAN, "cpu_handoff": handoff, "executable": assets["executable"],
                     "source_receipt": assets["source_receipt"], "device": self.device, "working_directory": str(root),
                     "limits": {"timeout_seconds": 30, "max_job_memory_bytes": 12, "host_reserve_bytes": 2,
                                "min_gpu_free_bytes": 20, "max_gpu_used_bytes": 40,
                                "max_preflight_age_seconds": 3}}
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]

    def seal_run(self, report=None, *, job_updates=None, observation_updates=None):
        self.log.write_bytes(b"Probe\n" + canonical(self.candidate if report is None else report))
        log = identity(self.log)
        exe = self.plan["executable"]
        job = {"contract": "candle-lfm2-vl-bounded-oracle-v1", "child_exit_code": 0, "termination_reason": "exited",
               "error": None, "job_assigned": True, "assigned_before_resume": True, "resumed": True,
               "pid_absent_after_cleanup": True, "pid": 17, "arguments_redacted": False, "concurrency_scope": "OwnedJob",
               "working_directory": str(self.root), "arguments": [*self.cpu_args, "--cuda", "1"],
               "executable_path": exe["path"], "executable_bytes": exe["bytes"], "executable_sha256": exe["sha256"],
               "timeout_seconds": 30, "max_job_memory_bytes": 12, "peak_job_memory_bytes": 10,
               "combined_log_path": str(self.log), "combined_log_bytes": log["bytes"], "combined_log_sha256": log["sha256"],
               "started_at_utc": "2026-11-30T20:00:02Z", "ended_at_utc": "2026-11-30T20:00:05Z"}
        job_id = self.put(self.job_path, {**job, **(job_updates or {})})
        obs = {"schema": OBSERVATIONS, "plan_sha256": self.plan_sha, "job_sha256": job_id["sha256"], "pid": 17,
               "device": self.device, "preflight": {"observed_at_utc": "2026-11-30T20:00:00Z", "available_physical_bytes": 40,
                                                   "commit_headroom_bytes": 41, "gpu_free_bytes": 22},
               "device_memory_samples": [{"observed_at_utc": "2026-11-30T20:00:04Z", "used_bytes": 35}]}
        self.put(self.observations, {**obs, **(observation_updates or {})})

    def check(self, *, log=None):
        return verify(self.plan_path, self.plan_sha, self.job_path, self.log if log is None else log, self.observations)

    def test_gpu_case_changes_only_the_candidate_device(self):
        expected = deepcopy(self.case)
        expected["candidate"]["device"] = "cuda:3"
        self.assertEqual(device_case(self.case, 3), expected)
        self.assertEqual(self.case["candidate"]["device"], "cpu")

    def test_accepts_exact_trace_with_owned_job_and_resource_observations(self):
        self.seal_run()
        receipt = self.check()
        self.assertEqual(receipt["comparison"], {"positions": 5, "probe_values": 40, "max_abs": 0.0, "rms": 0.0})
        self.assertEqual(receipt["residency"]["packed_device"], "cuda:1")
        self.assertEqual(receipt["sampled_peak_device_used_bytes"], 35)

    def bind_gguf_cpu_job(self, *, extra_plan_args=(), extra_job_args=()):
        root = self.root
        package_path = root / "gguf"
        package_path.mkdir()
        manifest = self.put(package_path / "manifest.json", {"fixture": True})
        package = {"path": str(package_path), "manifest_sha256": manifest["sha256"]}
        self.cpu_args = ["--real-gguf", package["path"], "--gguf-manifest-sha256", package["manifest_sha256"],
                         "--tokens", ",".join(map(str, self.case["tokens"])),
                         "--probes", ",".join(map(str, self.case["probes"])),
                         "--context", str(self.case["context"]),
                         "--chunk", str(self.case["candidate"]["chunk"]), "--check-cache", *extra_plan_args]
        case = {"path": str(root / "case.json"), **identity(root / "case.json")}
        cpu_plan = self.put(root / "cpu-plan.json", {"case": case, "executable": self.plan["executable"],
                                                     "gguf_package": package, "arguments": self.cpu_args})
        cuda_log, cuda_job = self.log, self.job_path
        self.log, self.job_path = root / "cpu.log", root / "cpu-job.json"
        self.seal_run(self.cpu, job_updates={"arguments": [*self.cpu_args, *extra_job_args],
                                           "concurrency_scope": "Executable"})
        job = {"path": str(self.job_path), **identity(self.job_path)}
        log = {"path": str(self.log), **identity(self.log)}
        parity = {"schema": "candle.lfm3.bundle-cpu-verification.v1", "status": "bundle-cpu-parity-verified",
                  "job_cleanup_verified": True, "plan_sha256": cpu_plan["sha256"], "case": case,
                  "executable": self.plan["executable"], "job_sha256": job["sha256"],
                  "log_sha256": log["sha256"], "gguf_package": package}
        parity_path = root / "cpu-parity.json"
        self.plan["gguf_cpu_run"] = {"plan": cpu_plan, "job": job, "log": log, "parity": self.put(parity_path, parity)}
        self.plan["arguments"] = [*self.cpu_args, "--cuda", str(self.device["ordinal"])]
        self.log, self.job_path = cuda_log, cuda_job
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        return package, parity, parity_path

    def prepare_fixture_plan(self, **cpu_args):
        package, _, _ = self.bind_gguf_cpu_job(**cpu_args)
        repo = Path(__file__).resolve().parents[2]
        launcher, verifier = repo / "scripts/lfm2-vl/run-bounded-oracle.ps1", repo / "tools/lfm3/verify_device_run.py"
        runtime = self.root / "cudart-fixture.dll"
        runtime.write_bytes(b"fixture CUDA runtime")
        self.plan.update(launcher={"path": str(launcher), **identity(launcher)},
                         verifier={"path": str(verifier), **identity(verifier)},
                         cuda_runtime_sha256=identity(runtime)["sha256"],
                         arguments=[*self.cpu_args, "--cuda", "0"])
        self.plan["limits"].update(max_job_memory_bytes=7 * 1024**3, host_reserve_bytes=2 * 1024**3)
        self.plan["device"]["ordinal"] = 0
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        return runtime, package

    def test_prepare_binds_gguf_plan_without_a_launch(self):
        runtime, package = self.prepare_fixture_plan()
        self.assertEqual(prepare(self.plan_path, self.plan_sha, runtime), self.plan)
        self.assertFalse(self.job_path.exists())
        with self.assertRaisesRegex(ValueError, "input digest differs"):
            prepare(self.plan_path, "0" * 64, runtime)
        modified = {**self.plan, "arguments": [*self.plan["arguments"], "--verify-real-inputs"]}
        sha = self.put(self.plan_path, modified)["sha256"]
        with self.assertRaisesRegex(ValueError, "arguments must equal"):
            prepare(self.plan_path, sha, runtime)
        manifest = Path(package["path"]) / "manifest.json"
        manifest.write_bytes(b"changed manifest")
        sha = self.put(self.plan_path, self.plan)["sha256"]
        with self.assertRaisesRegex(ValueError, "package manifest identity differs"):
            prepare(self.plan_path, sha, runtime)

    def test_prepare_rejects_a_derivative_in_the_unchanged_cpu_lane(self):
        runtime, _ = self.prepare_fixture_plan(extra_plan_args=(
            "--scale-derivative", "scales.json", "--scale-derivative-sha256", "a" * 64,
        ))
        with self.assertRaisesRegex(ValueError, "unchanged GGUF CPU command"):
            prepare(self.plan_path, self.plan_sha, runtime)
        with self.assertRaisesRegex(ValueError, "unchanged GGUF CPU command"):
            self.check()

    def test_prepare_rejects_a_cpu_job_with_a_different_command(self):
        runtime, _ = self.prepare_fixture_plan(extra_job_args=("--chunk", "2"))
        with self.assertRaisesRegex(ValueError, "retained CPU Job command differs"):
            prepare(self.plan_path, self.plan_sha, runtime)
        with self.assertRaisesRegex(ValueError, "retained CPU Job command differs"):
            self.check()

    @unittest.skipUnless(sys.platform == "win32" and shutil.which("pwsh"), "requires Windows and PowerShell 7")
    def test_windows_runner_refuses_host_floor_without_claiming_the_attempt(self):
        runtime, _ = self.prepare_fixture_plan()
        # The executable is deliberately an inert file. The run must never try it.
        self.plan["limits"]["host_reserve_bytes"] = 1 << 60
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        repo = Path(__file__).resolve().parents[2]
        args = ["pwsh", "-NoProfile", "-File", str(repo / "scripts/lfm3/run-gguf-cuda.ps1"),
                "-Plan", str(self.plan_path), "-PlanSha256", self.plan_sha, "-CudaRuntime", str(runtime),
                "-RunDirectory", str(self.root)]
        prepared = subprocess.run([*args, "-PrepareOnly"], capture_output=True, text=True, timeout=20, check=True)
        self.assertIn('"status": "inputs-verified"', prepared.stdout)
        refused = subprocess.run(args, capture_output=True, text=True, timeout=30)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("CUDA host lacks verified memory floors", refused.stderr)
        self.assertFalse((self.root / "inference").exists())
        self.assertEqual(list(self.root.glob(".cuda-admission-*")), [])

    def test_accepts_gguf_cuda_only_against_the_bound_gguf_cpu_job(self):
        package, parity, parity_path = self.bind_gguf_cpu_job()
        root = self.root
        admission = {key: True for key in ("quiet_host", "python_processes_absent", "llama_processes_absent",
                     "model_processes_absent", "build_processes_absent", "physical_memory_probe_complete",
                     "commit_probe_complete")}
        at = "2026-11-30T20:00:00Z"
        host_path = root / "preflight.json"
        host_state = {"schema": "candle-lfm2-vl-resource-preflight-v1", "generated_at_utc": at,
                      "admission": {**admission, "status": "review"}, "python_processes": [],
                      "physical_memory": {"available_physical_bytes": 40}, "committed_memory": {"headroom_bytes": 41}}
        host = self.put(host_path, host_state)
        observations = {"preflight": {"observed_at_utc": at, "gpu_sampled_at_utc": "2026-11-30T20:00:01Z",
                        "host_report_sha256": host["sha256"], "available_physical_bytes": 40,
                        "commit_headroom_bytes": 41, "gpu_free_bytes": 22}}
        self.seal_run(job_updates={"concurrency_scope": "Executable"}, observation_updates=observations)
        self.assertEqual(self.check()["assets"], package)

        correct_arguments = self.plan.pop("arguments")
        for arguments in (None, [*correct_arguments, "--verify-real-inputs"]):
            with self.subTest(cuda_arguments=arguments):
                if arguments is not None:
                    self.plan["arguments"] = arguments
                self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
                self.seal_run(job_updates={"concurrency_scope": "Executable"}, observation_updates=observations)
                with self.assertRaisesRegex(ValueError, "CUDA arguments must equal"):
                    self.check()
        self.plan["arguments"] = correct_arguments
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]

        for section, field, value in (("physical_memory", "available_physical_bytes", 40.0),
                                      ("committed_memory", "headroom_bytes", 41.0)):
            with self.subTest(field=field):
                invalid_host = {**host_state, section: {field: value}}
                invalid_observations = {"preflight": {**observations["preflight"],
                                        "host_report_sha256": self.put(host_path, invalid_host)["sha256"]}}
                self.seal_run(job_updates={"concurrency_scope": "Executable"}, observation_updates=invalid_observations)
                with self.assertRaisesRegex(ValueError, f"positive integer for {field}"):
                    self.check()
        self.put(host_path, host_state)

        parity["gguf_package"] = {**package, "manifest_sha256": "b" * 64}
        self.plan["gguf_cpu_run"]["parity"] = self.put(parity_path, parity)
        self.plan_sha = self.put(self.plan_path, self.plan)["sha256"]
        self.seal_run(job_updates={"concurrency_scope": "Executable"}, observation_updates=observations)
        with self.assertRaisesRegex(ValueError, "does not bind the verified GGUF CPU Job and package"):
            self.check()

    def test_enforces_approved_preflight_window_at_job_start(self):
        preflight = {"available_physical_bytes": 40, "commit_headroom_bytes": 41, "gpu_free_bytes": 22}
        for observed in ("2026-11-30T19:59:59Z", "2026-11-30T20:00:02Z"):
            with self.subTest(observed=observed):
                self.seal_run(observation_updates={"preflight": dict(preflight, observed_at_utc=observed)})
                self.assertEqual(self.check()["status"], "cuda-parity-verified")
        for observed in ("2026-11-29T20:00:00Z", "2026-11-30T19:59:58Z", "2026-11-30T20:00:03Z"):
            with self.subTest(observed=observed):
                self.seal_run(observation_updates={"preflight": dict(preflight, observed_at_utc=observed)})
                with self.assertRaisesRegex(ValueError, "outside the approved time window"):
                    self.check()

    def test_refuses_bad_placement_reset_or_accounting_with_matching_logits(self):
        for key, value in (("packed_device", None), ("packed_device", "cuda:0"), ("cache_check_passed", False),
                           ("packed_tensor_count", 2), ("packed_weight_bytes", 1), ("dense_tensor_count", 286),
                           ("dense_weight_bytes", 1), ("shared_embedding_head", False)):
            with self.subTest(key=key, value=value):
                report = dict(self.candidate, **{key: value})
                if value is None:
                    del report[key]
                self.seal_run(report)
                with self.assertRaisesRegex(ValueError, "placement|reset|residency"):
                    self.check()

    def test_refuses_detached_log_and_failed_cleanup(self):
        self.seal_run(job_updates={"pid_absent_after_cleanup": False})
        with self.assertRaisesRegex(ValueError, "successful execution and cleanup"):
            self.check()
        self.seal_run()
        detached = self.root / "detached.log"
        detached.write_bytes(self.log.read_bytes())
        with self.assertRaisesRegex(ValueError, "unexpected log path"):
            self.check(log=detached)
        self.log.write_bytes(b"a different report")
        with self.assertRaisesRegex(ValueError, "combined log differs"):
            self.check()

    def test_refuses_wrong_job_or_outside_device_samples(self):
        self.seal_run(job_updates={"arguments": [*self.cpu_args, "--cuda", "0"]})
        with self.assertRaisesRegex(ValueError, "CUDA Job command"):
            self.check()
        self.seal_run(observation_updates={"job_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "observations do not match"):
            self.check()
        self.seal_run(observation_updates={"device": dict(self.device, uuid="GPU-other")})
        with self.assertRaisesRegex(ValueError, "observations do not match"):
            self.check()
        preflight = {"observed_at_utc": "2026-11-30T20:00:00Z", "available_physical_bytes": 40,
                     "commit_headroom_bytes": 13, "gpu_free_bytes": 22}
        self.seal_run(observation_updates={"preflight": preflight})
        with self.assertRaisesRegex(ValueError, "approved admission limits"):
            self.check()
        self.seal_run(observation_updates={"device_memory_samples": [{"observed_at_utc": "2026-11-30T20:00:06Z", "used_bytes": 21}]})
        with self.assertRaisesRegex(ValueError, "during the Job lifetime"):
            self.check()
        self.seal_run(observation_updates={"device_memory_samples": [{"observed_at_utc": "2026-11-30T20:00:04Z", "used_bytes": 41}]})
        with self.assertRaisesRegex(ValueError, "exceeds the approved limit"):
            self.check()

    def test_refuses_numerical_divergence_and_stale_source(self):
        changed = deepcopy(self.candidate)
        changed["probe_logits"][4][0] += 0.01
        self.seal_run(changed)
        with self.assertRaisesRegex(ValueError, "logit mismatch at position 4"):
            self.check()
        Path(self.asset_paths["source_receipt"]["path"]).write_bytes(b"changed source")
        with self.assertRaisesRegex(ValueError, "planned file identity differs"):
            self.check()


if __name__ == "__main__":
    unittest.main()
