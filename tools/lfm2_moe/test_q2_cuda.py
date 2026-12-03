import copy
from datetime import datetime, timedelta, timezone
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import q2_cpu as q
import q2_cuda as cuda
from compare_probes import compare, compare_candle_cpu_cuda


class Q2CudaPacketTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        (self.root / q.JOB_RUNNER).parent.mkdir(parents=True)
        (self.root / q.JOB_RUNNER).write_bytes(b"successor owner runner")
        for name in cuda.OWNER_TOOL_PATHS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(name, encoding="utf-8")
        self.output = self.root / "cuda-packet"
        self.cpu_packet_path = self.root / "cpu-packet.json"
        self.cpu_packet_path.write_text("{}\n", encoding="utf-8")
        self.cpu_receipt_path = self.root / "cpu-terminal.json"
        self.inventory_path = self.root / "cpu-source-inventory.json"
        self.inventory_path.write_text(json.dumps([{
            "path": "candle-transformers/src/models/quantized_lfm2_moe/cpu.rs",
            "sha256": "a" * 64,
        }]), encoding="utf-8")
        self.cpu_binary = self.root / "cpu.exe"
        self.cpu_binary.write_bytes(b"retained qualified CPU executable")
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"model identity only; no inference")
        self.case_files = []
        for name, data in (("inputs.json", b"inputs"), ("probe-ids.json", b"[1,2]\n"),
                           ("arithmetic.txt", b"prompt"), ("arithmetic.forced.json", b"[7,8]\n"),
                           ("unicode.txt", b"unicode prompt"), ("unicode.forced.json", b"[9,10]\n")):
            path = self.root / name
            path.write_bytes(data)
            self.case_files.append(q.identity(path))
        self.runner = q.identity(self.root / q.JOB_RUNNER)
        self.cpu_inventory = q.identity(self.inventory_path)
        self.cpu_packet = dict(
            schema=q.PACKET_SCHEMA, execution_allowed=False, source_commit=cuda.CPU_BASE,
            source_inventory=self.cpu_inventory,
            binaries={"candle_cpu": q.identity(self.cpu_binary)},
            model=q.identity(self.model), source_lock={"path": str(self.root / "lock.json"), "bytes": 0,
                                                        "sha256": "0" * 64},
            native_revision="native-r", environment={"RAYON_NUM_THREADS": "2"},
            limits={"children": 4, "context_tokens": 512, "job_bytes": 1000,
                    "child_seconds": 30, "wall_seconds": 120},
            cases=["arithmetic", "unicode"], numerics={"max_absolute": 0.25, "max_rms": 0.08,
                                                         "reset_max_absolute": 0.0},
            case_files=self.case_files,
            children=[{"id": name, "evidence": str(self.root / f"{name}.job.json"),
                       "combined_log": str(self.root / f"{name}.log")}
                      for name in ("reference_cpu-arithmetic", "candle_cpu-arithmetic",
                                   "reference_cpu-unicode", "candle_cpu-unicode")])
        self.cpu_results = {
            name: dict(status="passed", case=name, positions=2, logits=4, exact_top1=True,
                       max_absolute_logit_difference=0.0, rms_logit_difference=0.0, exact_reset=True,
                       reference_revision="llama-r")
            for name in cuda.CPU_CASES
        }
        self.cpu_jobs = [{"id": child["id"], "job": {"path": f"job-{i}", "sha256": "b" * 64},
                          "log": {"path": f"log-{i}", "sha256": "c" * 64}}
                         for i, child in enumerate(self.cpu_packet["children"])]
        for job in self.cpu_jobs:
            job["job"]["sha256"] = "b" * 64
            job["log"]["sha256"] = "c" * 64
        self.terminal = dict(schema="candle.qad-q2-r21-windows-cpu.terminal.v1", status="passed",
                             source_base=cuda.CPU_BASE, source_tree=cuda.CPU_TREE,
                             packet=q.identity(self.cpu_packet_path), model=self.cpu_packet["model"],
                             source_inventory=self.cpu_inventory, binaries=self.cpu_packet["binaries"],
                             cuda_jobs=0, attempts_consumed=1, retries=0,
                             case_results=copy.deepcopy(self.cpu_results), jobs=copy.deepcopy(self.cpu_jobs))
        self.cpu_receipt_path.write_text(json.dumps(self.terminal), encoding="utf-8")
        self.cpu_packet_sha = q.digest(self.cpu_packet_path)
        self.cpu_receipt_sha = q.digest(self.cpu_receipt_path)
        self.profile = {"model": {"expert_matrices": 4, "packed_expert_bytes": 64}}
        self.inputs = {"logit_probe_ids": [1, 2]}
        self.lock = {"llamacpp_revision": "llama-r", "native_revision": "native-r"}
        self.cpu_replay = {"status": "passed", "results": copy.deepcopy(self.cpu_results),
                           "jobs": copy.deepcopy(self.cpu_jobs)}
        self.build_path = self.root / "build.json"
        self.binary_path = self.root / "cuda.exe"
        self.binary_path.write_bytes(b"model-free CUDA example")
        self.inventory_path_cuda = self.root / "cuda-inventory.json"
        self.inventory_path_cuda.write_text(json.dumps([{
            "path": "candle-transformers/src/models/quantized_lfm2_moe/cpu.rs",
            "sha256": "a" * 64,
        }]), encoding="utf-8")
        self.component_path = self.root / "components.json"
        test_binary = self.root / "tests.exe"
        test_binary.write_bytes(b"model-free CUDA tests")
        test_selection_path = self.root / "test-selection.json"
        test_selection_path.write_text(json.dumps({"base": cuda.CPU_BASE, "binary": q.identity(test_binary),
            "model_runs": 0, "arguments": ["models::quantized_lfm2_moe::", "--test-threads=1",
                                             "--show-output"]}), encoding="utf-8")
        test_log = self.root / "tests.log"
        test_log.write_bytes(b"passed synthetic model-free checks")
        test_job = self.root / "tests-job.json"
        test_job.write_text(json.dumps({"child_exit_code": 0, "pid_absent_after_cleanup": True,
            "executable_sha256": q.digest(test_binary), "arguments": ["models::quantized_lfm2_moe::",
            "--test-threads=1", "--show-output"], "combined_log_path": str(test_log),
            "combined_log_bytes": test_log.stat().st_size, "combined_log_sha256": q.digest(test_log)}),
            encoding="utf-8")
        test_terminal = self.root / "tests-terminal.json"
        test_terminal.write_text(json.dumps({"test_exit": 0, "runner_exit": 0, "runner_error": None,
            "residual_processes": 0, "after": {"gpu": {"name": "NVIDIA GeForce RTX 4090"}}}),
            encoding="utf-8")
        self.components = dict(status="passed-model-free-cuda", test_exit=0, model_runs=0, cleanup=True,
                               exact_fixture_top_ids=True, exact_fixture_reset=True,
                               inventory=q.identity(self.inventory_path_cuda), base=cuda.CPU_BASE,
                               test_selection=q.identity(test_selection_path), test_terminal=q.identity(test_terminal),
                               test_job=q.identity(test_job), test_log=q.identity(test_log),
                               binary=q.identity(test_binary), passed=31, ignored=2,
                               required=sorted(cuda.CUDA_COMPONENT_TESTS),
                               scope="synthetic packed Q2 components")
        self.component_path.write_text(json.dumps(self.components), encoding="utf-8")
        self.lock_path = self.root / "Cargo.lock"
        self.lock_path.write_bytes(b"lock")
        self.build_job = self.root / "build-job.json"
        self.build_producer = self.root / "producer.json"
        self.build_log = self.root / "build.log"
        self.build_script = self.root / "build.ps1"
        self.build_job.write_text(json.dumps({"schema": "edgesymbio.windows-job-run.v1", "status": "completed",
            "bounded": True, "child_exit_code": 0, "runner_exit_code": 0,
            "timed_out": False, "cleanup_verified": True}), encoding="utf-8")
        self.build_producer.write_text(json.dumps({"schema": "edgesymbio.windows-build-owner.v1",
            "status": "completed", "child_exit_code": 0}), encoding="utf-8")
        self.build_log.write_bytes(b"build log")
        self.build_script.write_bytes(b"build script")
        self.build = dict(status="passed", model_runs=0, base=cuda.CPU_BASE,
                          binary=q.identity(self.binary_path), inventory=q.identity(self.inventory_path_cuda),
                          lock=q.identity(self.lock_path), components=q.identity(self.component_path),
                          job=q.identity(self.build_job), producer=q.identity(self.build_producer),
                          log=q.identity(self.build_log), build=q.identity(self.build_script))
        self.build_path.write_text(json.dumps(self.build), encoding="utf-8")
        self.build_sha = q.digest(self.build_path)
        self.terminal_path = self.component_path
        self.cpu_packet["source_inventory"] = self.cpu_inventory
        # This suite exercises packet assembly and grading on synthetic build fields.
        # The entrypoint tests in test_verify_q2_cuda_build exercise real capture checks.
        execution = self.root / "execution.json"
        execution.write_text("{}\n", encoding="utf-8")
        self.fresh_execution = patch.object(cuda, "verify_fresh_execution", return_value=q.identity(execution))
        self.fresh_execution.start()
        self.addCleanup(self.fresh_execution.stop)

    def cpu_stubs(self):
        return (
            patch.object(cuda, "CPU_PACKET_SHA256", self.cpu_packet_sha),
            patch.object(cuda, "CPU_RECEIPT_SHA256", self.cpu_receipt_sha),
            patch.object(cuda.q, "verify_packet_inputs", return_value=(self.cpu_packet, self.profile,
                self.inputs, self.lock)),
            patch.object(cuda.q, "grade_packet_jobs", return_value=self.cpu_replay),
        )

    def prepare(self):
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            self.cpu_receipt_path.write_text(json.dumps(self.terminal), encoding="utf-8")
            self.cpu_receipt_sha = q.digest(self.cpu_receipt_path)
            return cuda.prepare(self.root, output=self.output, cpu_packet=self.cpu_packet_path,
                                cpu_packet_sha256=self.cpu_packet_sha, cpu_receipt=self.cpu_receipt_path,
                                cpu_receipt_sha256=self.cpu_receipt_sha, build_receipt=self.build_path,
                                build_sha256=self.build_sha, cuda_binary=self.binary_path)

    def grade_stubs(self):
        return self.cpu_stubs()

    def test_shortconv_snapshot_checks_proven_patch_and_rejects_extra_changes(self):
        base, tree = "1" * 40, "2" * 40
        snapshot = self.root / "snapshot"
        paths = cuda.SHORTCONV_REPAIR_PATHS

        def blob(data):
            return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

        original_lock = b"locked\n"
        self.lock_path.write_bytes(b"locked\r\n")
        base_blobs = {name: blob(b"before repair\n") for name in paths}
        base_blobs["Cargo.lock"] = blob(original_lock)
        base_blobs["unchanged.rs"] = blob(b"unchanged\n")
        for name in paths:
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"isolated repair\n")
        (snapshot / "Cargo.lock").write_bytes(self.lock_path.read_bytes())
        (snapshot / "unchanged.rs").write_bytes(b"unchanged\n")
        files = {name: q.digest(snapshot / name) for name in base_blobs}
        tested = self.root / "tested.json"
        tested.write_text(json.dumps({"files": files}), encoding="utf-8")
        tested_pin = {"path": str(tested), "sha256": q.digest(tested)}
        repair = self.root / "repair.json"
        repair.write_text(json.dumps({
            "status": "isolated-operator-verified", "base": base, "tree": tree,
            "full_model_inference": 0, "native_source_inventory": tested_pin,
            "lock": q.identity(self.lock_path),
        }), encoding="utf-8")
        source = {
            "base": base, "tree": tree, "source": str(snapshot), "files": files,
            "changes": {name: {"base_blob": base_blobs[name], "sha256": files[name]} for name in paths},
            "repair": q.identity(repair), "repair_inventory": tested_pin,
            "lock": q.identity(snapshot / "Cargo.lock"),
        }
        source_path = self.root / "snapshot.json"
        entries = "".join(f"100644 blob {oid}\t{name}\0" for name, oid in base_blobs.items()).encode()

        def verify():
            source_path.write_text(json.dumps(source), encoding="utf-8")
            build = {"base": base, "source": q.identity(source_path), "lock": q.identity(self.lock_path)}
            cuda.verify_shortconv_source(self.root, build, files)

        with patch.object(cuda.subprocess, "run", return_value=type("Result", (), {
            "returncode": 0, "stdout": tree + "\n"})()), \
             patch.object(cuda.subprocess, "check_output", return_value=entries):
            verify()
            unproven = sorted(paths)[0]
            (snapshot / unproven).write_bytes(b"untested kernel change\n")
            files[unproven] = q.digest(snapshot / unproven)
            with self.assertRaisesRegex(ValueError, "differs from the isolated proof"):
                verify()
            (snapshot / unproven).write_bytes(b"isolated repair\n")
            files[unproven] = q.digest(snapshot / unproven)
            (snapshot / "unchanged.rs").write_bytes(b"unrelated edit\n")
            files["unchanged.rs"] = q.digest(snapshot / "unchanged.rs")
            with self.assertRaisesRegex(ValueError, "includes another change"):
                verify()

    def test_compare_cuda_to_cpu_does_not_claim_llama_reference_revision(self):
        case = dict(name="arithmetic", prompt_ids=[3], forced_ids=[7, 8], probe_positions=[0, 1])
        baseline = dict(teacher_forced=True, tokens=[7, 8], probe_top1=[7, 8],
                        probe_logits=[[0.0, 1.0], [2.0, 3.0]], input_token_ids=[3], probe_token_ids=[1, 2],
                        device="cpu", backend="gguf")
        candidate = copy.deepcopy(baseline) | {"device": "cuda"}
        result = compare_candle_cpu_cuda(baseline, candidate, case, [1, 2])
        self.assertEqual(result["status"], "passed")
        self.assertNotIn("reference_revision", result)
        baseline["backend"] = "llama.cpp"
        with self.assertRaisesRegex(ValueError, "Candle GGUF CPU"):
            compare_candle_cpu_cuda(baseline, candidate, case, [1, 2])
        with self.assertRaisesRegex(ValueError, "source lock"):
            compare(baseline, candidate, case, [1, 2], "llama-r")

    def test_packet_preparation_binds_cpu_and_cuda_identities_without_execution(self):
        result = self.prepare()
        packet_path = Path(result["packet"])
        packet = q.load(packet_path)
        self.assertEqual(result["status"], "inert-review-required")
        self.assertFalse(packet["execution_allowed"])
        self.assertEqual(packet["build_execution"], q.identity(self.root / "execution.json"))
        self.assertEqual(packet["grader_sources"][cuda.FRESH_VERIFIER],
                         q.identity(Path(cuda.__file__).with_name(cuda.FRESH_VERIFIER)))
        self.assertEqual(packet["baseline"]["kind"], "retained-candle-gguf-cpu")
        self.assertEqual(packet["baseline"]["executable"], self.cpu_packet["binaries"]["candle_cpu"])
        self.assertEqual(len(packet["children"]), 2)
        self.assertEqual([item["id"] for item in packet["children"]],
                         ["candle_cuda-arithmetic", "candle_cuda-unicode"])
        self.assertEqual(packet["children"][0]["runner_sha256"], self.runner["sha256"])

    def test_prepare_refuses_cpu_terminal_tamper_and_wrong_cpu_packet_pin(self):
        self.prepare()
        original_receipt = self.cpu_receipt_path.read_bytes()
        self.cpu_receipt_path.write_bytes(original_receipt + b" ")
        with patch.object(cuda, "CPU_PACKET_SHA256", self.cpu_packet_sha), \
                patch.object(cuda, "CPU_RECEIPT_SHA256", self.cpu_receipt_sha), \
                patch.object(cuda.q, "verify_packet_inputs", return_value=(self.cpu_packet, self.profile,
                   self.inputs, self.lock)), patch.object(cuda.q, "grade_packet_jobs", return_value=self.cpu_replay):
            with self.assertRaisesRegex(ValueError, "retained CPU terminal receipt changed"):
                cuda.prepare(self.root, output=self.root / "another", cpu_packet=self.cpu_packet_path,
                             cpu_packet_sha256=self.cpu_packet_sha, cpu_receipt=self.cpu_receipt_path,
                             cpu_receipt_sha256=self.cpu_receipt_sha, build_receipt=self.build_path,
                             build_sha256=self.build_sha, cuda_binary=self.binary_path)
            with self.assertRaisesRegex(ValueError, "retained QAD-Q2 R22 packet"):
                cuda.prepare(self.root, output=self.root / "third", cpu_packet=self.cpu_packet_path,
                             cpu_packet_sha256="0" * 64, cpu_receipt=self.cpu_receipt_path,
                             cpu_receipt_sha256=self.cpu_receipt_sha, build_receipt=self.build_path,
                             build_sha256=self.build_sha, cuda_binary=self.binary_path)
        self.cpu_receipt_path.write_bytes(original_receipt)

    def test_packet_refuses_changed_retained_cpu_executable(self):
        self.prepare()
        packet_path = self.output / "packet.json"
        packet_sha = q.digest(packet_path)
        original = self.cpu_binary.read_bytes()
        self.cpu_binary.write_bytes(original + b" changed")
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            with self.assertRaisesRegex(ValueError, "retained Candle CPU executable changed"):
                cuda.verify_packet(self.root, packet_path, packet_sha)
        self.cpu_binary.write_bytes(original)

    def test_unicode_is_blocked_until_exact_arithmetic_grade_exists(self):
        self.prepare()
        packet_path = self.output / "packet.json"
        packet_sha = q.digest(packet_path)
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            with self.assertRaisesRegex(ValueError, "held until the arithmetic"):
                cuda.grade(self.root, packet_path, packet_sha, "unicode")

    def test_unicode_refuses_tampered_arithmetic_grade(self):
        self.prepare()
        packet_path = self.output / "packet.json"
        packet_sha = q.digest(packet_path)
        (self.output / "arithmetic-grade.json").write_text(json.dumps({
            "status": "passed", "packet_sha256": "0" * 64, "case": "arithmetic"}), encoding="utf-8")
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            with self.assertRaisesRegex(ValueError, "another packet"):
                cuda.grade(self.root, packet_path, packet_sha, "unicode")

    def test_refuses_changed_cuda_inventory_and_job_runner(self):
        self.prepare()
        packet_path = self.output / "packet.json"
        packet_sha = q.digest(packet_path)
        original = self.inventory_path_cuda.read_bytes()
        self.inventory_path_cuda.write_bytes(original + b"\n")
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            with self.assertRaisesRegex(ValueError, "CUDA example inventory changed"):
                cuda.verify_packet(self.root, packet_path, packet_sha)
        self.inventory_path_cuda.write_bytes(original)
        runner = self.root / q.JOB_RUNNER
        saved = runner.read_bytes()
        runner.write_bytes(saved + b" altered")
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            with self.assertRaisesRegex(ValueError, "CUDA owner Job runner changed"):
                cuda.verify_packet(self.root, packet_path, packet_sha)

    def test_arithmetic_grader_rejects_unicode_job_before_arithmetic_is_graded(self):
        self.prepare()
        packet_path = self.output / "packet.json"
        packet = q.load(packet_path)
        Path(packet["children"][1]["combined_log"]).write_bytes(b"unicode ran first")
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3]:
            with self.assertRaisesRegex(ValueError, "arithmetic grading refuses a Unicode"):
                cuda.grade(self.root, packet_path, q.digest(packet_path), "arithmetic")

    def test_second_grader_cannot_overwrite_a_receipt_created_during_grading(self):
        packet_path = self.root / "packet.json"
        packet_path.write_text("{}", encoding="utf-8")
        grade_path = self.root / "arithmetic-grade.json"
        packet = {"children": [{}, {"evidence": str(self.root / "unicode.json"),
                                    "combined_log": str(self.root / "unicode.log")}]}

        def competing_grade(*args):
            grade_path.write_bytes(b"first grader owns this receipt")
            return {"status": "passed"}

        with patch.object(cuda, "verify_packet", return_value=(packet, {}, {}, {}, {})), \
                patch.object(cuda, "_grade_case", side_effect=competing_grade):
            with self.assertRaises(FileExistsError):
                cuda.grade(self.root, packet_path, q.digest(packet_path), "arithmetic")
        self.assertEqual(grade_path.read_bytes(), b"first grader owns this receipt")

    def _grade_fixture(self, *, unicode_start):
        self.prepare()
        packet_path = self.output / "packet.json"
        packet = q.load(packet_path)
        now = datetime.now(timezone.utc)
        cases = {
            "arithmetic": dict(name="arithmetic", prompt_ids=[3], forced_ids=[7, 8], probe_positions=[0, 1]),
            "unicode": dict(name="unicode", prompt_ids=[4], forced_ids=[9, 10], probe_positions=[0, 1]),
        }
        records = {}
        arithmetic_job_path = Path(packet["children"][0]["evidence"])
        arithmetic_start = now - timedelta(seconds=10)
        arithmetic_job_path.write_text(json.dumps({"runner_sha256": packet["owner_job_runner"]["sha256"],
            "started_at_utc": arithmetic_start.isoformat(),
            "ended_at_utc": (arithmetic_start + timedelta(seconds=1)).isoformat()}), encoding="utf-8")
        for case_name, case in cases.items():
            record = dict(teacher_forced=True, tokens=case["forced_ids"], probe_top1=case["forced_ids"],
                          probe_logits=[[0.0, 1.0], [2.0, 3.0]], input_token_ids=case["prompt_ids"],
                          probe_token_ids=[1, 2], device="cpu", backend="gguf", context=512,
                          quantized_expert_matrices=4, packed_expert_bytes=64,
                          timing=dict.fromkeys(q.TIMINGS, 0.01))
            record["reset_replay"] = {key: copy.deepcopy(record[key]) for key in
                                      ("tokens", "probe_top1", "probe_logits")}
            cuda_record = copy.deepcopy(record) | {"device": "cuda"}
            records[(case_name, "cpu")] = record
            records[(case_name, "cuda")] = cuda_record
            child = packet["children"][cuda.CPU_CASES.index(case_name)]
            if case_name == "unicode":
                unicode_job_path = Path(child["evidence"])
        def write_unicode_job():
            start = now + timedelta(seconds=1) if unicode_start == "future" else now - timedelta(seconds=1)
            unicode_job_path.write_text(json.dumps({"runner_sha256": packet["owner_job_runner"]["sha256"],
                "started_at_utc": start.isoformat(), "ended_at_utc": (start + timedelta(seconds=1)).isoformat()}),
                encoding="utf-8")
        def check(child):
            case_name = "arithmetic" if "arithmetic" in child["id"] else "unicode"
            lane = "cpu" if child["id"].startswith("candle_cpu-") else "cuda"
            if lane == "cuda":
                job_file = q.load(Path(child["evidence"]))
                started = job_file["started_at_utc"]
                ended = job_file["ended_at_utc"]
            else:
                started = "2026-12-01T00:00:00+00:00"
                ended = "2026-12-01T00:00:01+00:00"
            return records[(case_name, lane)], dict(job={"path": child["evidence"], "sha256": "b" * 64},
                log={"path": child["combined_log"], "sha256": "c" * 64}, elapsed_ms=1000,
                started_at_utc=started, ended_at_utc=ended, peak_job_bytes=200)
        return packet_path, packet, cases, check, write_unicode_job

    def test_grades_arithmetic_then_unicode_against_retained_cpu(self):
        packet_path, _packet, cases, check, write_unicode_job = self._grade_fixture(unicode_start="future")
        packet_sha = q.digest(packet_path)
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3], \
                patch.object(cuda.q, "check_job", side_effect=check), \
                patch.object(cuda.q, "select_case", side_effect=lambda _inputs, name, _revision: cases[name]):
            arithmetic = cuda.grade(self.root, packet_path, packet_sha, "arithmetic")
            self.assertEqual(arithmetic["status"], "passed")
            self.assertEqual(arithmetic["comparison"]["comparison"],
                             "retained-candle-gguf-cpu-to-candle-gguf-cuda")
            self.assertNotIn("reference_revision", arithmetic["comparison"])
            write_unicode_job()
            unicode = cuda.grade(self.root, packet_path, packet_sha, "unicode")
            self.assertEqual(unicode["status"], "passed")
            self.assertEqual(unicode["case"], "unicode")

    def test_unicode_rejects_arithmetic_graded_after_its_job_started(self):
        packet_path, _packet, cases, check, write_unicode_job = self._grade_fixture(unicode_start="past")
        packet_sha = q.digest(packet_path)
        with self.cpu_stubs()[0], self.cpu_stubs()[1], self.cpu_stubs()[2], self.cpu_stubs()[3], \
                patch.object(cuda.q, "check_job", side_effect=check), \
                patch.object(cuda.q, "select_case", side_effect=lambda _inputs, name, _revision: cases[name]):
            cuda.grade(self.root, packet_path, packet_sha, "arithmetic")
            write_unicode_job()
            with self.assertRaisesRegex(ValueError, "after the Unicode Job started"):
                cuda.grade(self.root, packet_path, packet_sha, "unicode")

    def test_incomplete_or_divergent_reset_leaves_no_grade_and_holds_unicode(self):
        path, packet, cases, checked, _ = self._grade_fixture(unicode_start="future")
        packet_sha = q.digest(path)
        record, _ = checked(packet["children"][0])
        complete = copy.deepcopy(record["reset_replay"])
        invalid = [("missing", None), ("empty", {}), ("list", []), ("string", "replay"),
                   ("tokens_only", {"tokens": complete["tokens"]}),
                   *((f"missing_{field}", {key: value for key, value in complete.items() if key != field})
                     for field in complete),
                   ("different_top_id", complete | {"probe_top1": [999, 8]}),
                   ("different_logit", complete | {"probe_logits": [[0.5, 1.0], [2.0, 3.0]]})]
        with ExitStack() as stack:
            for context in self.cpu_stubs():
                stack.enter_context(context)
            stack.enter_context(patch.object(cuda.q, "check_job", side_effect=checked))
            stack.enter_context(patch.object(cuda.q, "select_case", side_effect=lambda _inputs, name, _rev: cases[name]))
            for name, replay in invalid:
                with self.subTest(name=name):
                    if name == "missing":
                        record.pop("reset_replay")
                    else:
                        record["reset_replay"] = replay
                    with self.assertRaises(ValueError):
                        cuda.grade(self.root, path, packet_sha, "arithmetic")
                    self.assertFalse((path.parent / "arithmetic-grade.json").exists())
                    with self.assertRaisesRegex(ValueError, "held until"):
                        cuda.grade(self.root, path, packet_sha, "unicode")
                    self.assertFalse(Path(packet["children"][1]["evidence"]).exists())

    def test_packet_refuses_changed_admission_tool(self):
        self.prepare()
        path = self.output / "packet.json"
        (self.root / cuda.OWNER_TOOL_PATHS[0]).write_text("different owner", encoding="utf-8")
        with ExitStack() as stack:
            for context in self.cpu_stubs():
                stack.enter_context(context)
            with self.assertRaisesRegex(ValueError,"CUDA admission or monitor source changed"):
                cuda.verify_packet(self.root,path,q.digest(path))


if __name__ == "__main__":
    unittest.main()
