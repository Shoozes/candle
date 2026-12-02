import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import q2_cpu


class Q2PacketTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        real = Path(__file__).resolve().parents[2]
        required = (q2_cpu.PROFILE, q2_cpu.INPUTS, "docs/lfm2-moe/source-lock.json",
                    "docs/lfm2-moe/MOD_MANIFEST.md", "tools/lfm2_moe/llama_probe.cpp",
                    "tools/lfm2_moe/CMakeLists.txt", "scripts/lfm2-vl/run-bounded-oracle.ps1")
        for name in required:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(real / name, path)
        self.profile_path = self.root / q2_cpu.PROFILE
        self.profile = q2_cpu.load(self.profile_path)
        self.model = self.root / self.profile["model"]["filename"]
        self.model.write_bytes(b"exact model-free header-and-payload surrogate")
        self.profile["model"].update(bytes=self.model.stat().st_size, sha256=q2_cpu.digest(self.model),
                                     header_bytes=9, header_sha256=hashlib.sha256(self.model.read_bytes()[:9]).hexdigest())
        q2_cpu.save(self.profile_path, self.profile)
        self.inputs = q2_cpu.load(self.root / q2_cpu.INPUTS)
        self.source_lock = self.root / "docs/lfm2-moe/source-lock.json"
        self.lock = q2_cpu.load(self.source_lock)
        self.archive = self.root / "llama.zip"
        source = self.root / "llama"
        header = source / "include/llama.h"
        header.parent.mkdir(parents=True)
        header.write_bytes(b"reference header surrogate")
        (source / "CMakeLists.txt").write_bytes(b"build source surrogate")
        with ZipFile(self.archive, "w") as archive:
            prefix = f"llama.cpp-{self.lock['llamacpp_revision']}"
            archive.write(header, f"{prefix}/include/llama.h")
            archive.write(source / "CMakeLists.txt", f"{prefix}/CMakeLists.txt")
        self.reference_source = source
        self.lock["llamacpp_source_archive"].update(archive_bytes=self.archive.stat().st_size,
                                                      archive_sha256=q2_cpu.digest(self.archive),
                                                      header_sha256=q2_cpu.digest(header))
        q2_cpu.save(self.source_lock, self.lock)
        self.reference = self.root / "reference/Release/candle-lfm2-moe-reference.exe"
        self.reference.parent.mkdir(parents=True)
        self.reference.write_bytes(b"reference executable surrogate")
        self.cache = self.reference.parents[1] / "CMakeCache.txt"
        compiler_path = self.root / "cl.exe"
        compiler_path.write_bytes(b"compiler surrogate")
        flags = ("BUILD_SHARED_LIBS", "LLAMA_CURL", "GGML_CUDA", "GGML_HIP", "GGML_METAL",
                 "GGML_VULKAN", "GGML_SYCL", "GGML_OPENCL", "GGML_BLAS")
        self.cache.write_text("\n".join([f"{name}:BOOL=OFF" for name in flags] + [
            f"CMAKE_HOME_DIRECTORY:INTERNAL={self.root / 'tools/lfm2_moe'}", f"LLAMA_SOURCE:PATH={source}",
            f"CMAKE_CXX_COMPILER:FILEPATH={compiler_path}"]),
            encoding="utf-8")
        self.candle = self.root / "lfm2-moe.exe"
        self.candle.write_bytes(b"Candle executable surrogate")
        self.output = self.root / "output"
        bindings = q2_cpu.verify_reference(self.root, self.lock, self.archive, self.cache, self.reference)
        cmake = str(self.root / "cmake.exe")
        compiler = dict(path=str(compiler_path), sha256=q2_cpu.digest(compiler_path))
        self.link_record = self.root / "link.json"
        link = q2_cpu.save(self.link_record, dict(
            source=bindings, executable=q2_cpu.identity(self.reference), compiler=compiler, sdk="10.0.26100.0",
            configure_argv=[cmake, "-S", str(self.root / "tools/lfm2_moe"), "-B", str(self.cache.parent),
                            f"-DLLAMA_SOURCE={source}"],
            link_argv=[cmake, "--build", str(self.cache.parent), "--config", "Release", "--target",
                       q2_cpu.REFERENCE_TARGET, "--parallel", "2"],
            configure_exit=0, link_exit=0))
        owner = q2_cpu.save(self.root / "producer.json", dict(
            schema="edgesymbio.windows-build-owner.v1", status="completed", child_exit_code=0,
            toolchain={"cl.exe": compiler}))
        job = q2_cpu.save(self.root / "build-job.json", dict(
            schema="edgesymbio.windows-job-run.v1", status="completed", bounded=True,
            child_exit_code=0, runner_exit_code=0, timed_out=False, cleanup_verified=True))
        log = self.root / "link.log"
        log.write_bytes(b"reference link log surrogate")
        self.build_receipt = self.root / "reference-build.json"
        q2_cpu.save(self.build_receipt, dict(schema=q2_cpu.REFERENCE_BUILD_SCHEMA, build=link, producer=owner, job=job,
                                            log=q2_cpu.identity(log)))
        self.args = SimpleNamespace(model=self.model, profile_lock=self.profile_path, reference_archive=self.archive,
                                    reference_build_cache=self.cache, reference_binary=self.reference,
                                    reference_build_receipt=self.build_receipt, candle_binary=self.candle,
                                    output=self.output)
        self.candle_source = self.root / "candle-examples/examples/lfm2-moe/main.rs"
        self.candle_source.parent.mkdir(parents=True)
        self.candle_source.write_bytes(b"Candle source surrogate\n")
        self.status = self.root / "docs/lfm2-moe/STATUS.md"
        self.status.write_bytes(b"Current run status")
        (self.root / "Cargo.lock").write_bytes(b"Cargo lock surrogate")

        def git(*args):
            subprocess.run(["git", "-c", "core.autocrlf=false", *args], cwd=self.root, check=True)

        git("init", "-q")
        git("add", "--", *required, self.candle_source.relative_to(self.root).as_posix(),
            self.status.relative_to(self.root).as_posix(), "Cargo.lock")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
            "commit", "-qm", "fixture")

    def inspect(self, _binary, _model, _root, _environment, args):
        if args[0] == "--inspect":
            return dict(selected_context=int(args[2]), estimated_peak_bytes=200, weight_payload_loaded=False)
        text = Path(args[2]).read_bytes().decode()
        for case in self.inputs["cases"]:
            if text == case["rendered"]:
                ids = case["prompt_ids"]
                break
            if text == case["authored_continuation"]:
                ids = case["forced_ids"] + [123]
                break
        else:
            raise AssertionError(text)
        return dict(rendered=text, token_ids=ids, weight_payload_loaded=False, chat_template_sha256="b" * 64)

    def packet(self):
        with patch.object(q2_cpu, "run_inspector", side_effect=self.inspect):
            summary = q2_cpu.prepare(self.root, self.args)
        self.assertEqual(summary["model_runs"], 0)
        path = Path(summary["packet"])
        self.assertEqual(summary["sha256"], q2_cpu.digest(path))
        return path, q2_cpu.load(path)

    def evidence(self, packet, change=None, *, completed=None):
        start = datetime(2026, 12, 1, tzinfo=timezone.utc)
        for index, child in enumerate(packet["children"][:completed]):
            case = self.inputs["cases"][index // 2]
            logits = [[float(position) for _ in self.inputs["logit_probe_ids"]]
                      for position in range(len(case["forced_ids"]))]
            record = dict(tokens=case["forced_ids"].copy(), probe_top1=case["forced_ids"].copy(), probe_logits=logits)
            record = dict(record, reset_replay=copy.deepcopy(record), input_token_ids=case["prompt_ids"],
                          probe_token_ids=self.inputs["logit_probe_ids"], teacher_forced=True,
                          reference_revision=self.lock["llamacpp_revision"], device="cpu", context=512,
                          timing=dict.fromkeys(q2_cpu.TIMINGS, 0.01), backend="llama.cpp" if index % 2 == 0 else "gguf",
                          quantized_expert_matrices=self.profile["model"]["expert_matrices"],
                          packed_expert_bytes=self.profile["model"]["packed_expert_bytes"])
            job = dict(contract="candle-lfm2-vl-bounded-oracle-v1", executable_path=child["executable"],
                       executable_bytes=child["executable_bytes"], executable_sha256=child["executable_sha256"],
                       combined_log_path=child["combined_log"], timeout_seconds=child["timeout_seconds"],
                       max_job_memory_bytes=child["max_job_memory_bytes"], arguments=child["arguments"].copy(),
                       working_directory=child["working_directory"], termination_reason="exited",
                       child_exit_code=0, error=None, arguments_redacted=False, job_assigned=True,
                       started_suspended=True, assigned_before_resume=True, resumed=True,
                       pid_absent_after_cleanup=True, peak_job_memory_bytes=200, elapsed_milliseconds=1000,
                       started_at_utc=(start + timedelta(seconds=index * 2)).isoformat(),
                       ended_at_utc=(start + timedelta(seconds=index * 2 + 1)).isoformat())
            if child.get("qad_q2_reference"):
                job["qad_q2_reference_environment"] = q2_cpu.REFERENCE_ENVIRONMENT.copy()
                job["runner_sha256"] = child["runner_sha256"]
            if change and index == 1:
                change(record, job)
            log = Path(child["combined_log"])
            log.write_text(json.dumps(record) + "\n", encoding="utf-8")
            job.update(combined_log_bytes=log.stat().st_size, combined_log_sha256=q2_cpu.digest(log))
            q2_cpu.save(Path(child["evidence"]), job)

    def test_inert_cpu_packet_and_complete_pair(self):
        path, packet = self.packet()
        self.assertFalse(packet["execution_allowed"])
        self.assertEqual(len(packet["children"]), 4)
        self.assertEqual(len(packet["comparisons"]), 2)
        self.evidence(packet)
        report = q2_cpu.qualify(self.root, path, q2_cpu.digest(path))
        self.assertEqual(report["status"], "passed")
        self.assertEqual(set(report["results"]), {"arithmetic", "unicode"})
        self.assertTrue(all(r["positions"] == 8 and r["exact_reset"] for r in report["results"].values()))

    def clean_build(self):
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=self.root).decode().strip()
        base = git("rev-parse", "HEAD")
        tree = git("rev-parse", "HEAD^{tree}")
        snapshot = self.root / "published-source"
        files = {}
        for name in git("ls-tree", "-r", "--name-only", "HEAD").splitlines():
            file = snapshot / name
            file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.root / name, file)
            files[name] = q2_cpu.digest(file)
        alias = "lfm2-moe-cpu-test"
        lock = q2_cpu.identity(snapshot / "Cargo.lock")
        example = q2_cpu.identity(snapshot / q2_cpu.CANDLE_EXAMPLE)
        source = q2_cpu.save(self.root / "clean-source.json", dict(
            base=base, tree=tree, files=files, source=str(snapshot), alias=alias,
            cargo_lock=lock, example=example))
        binary = q2_cpu.identity(self.candle)
        build_script = self.root / "build-support.ps1"
        build_script.write_bytes(b"Candle build payload surrogate")
        script_identity = q2_cpu.identity(build_script)
        cargo_exe = self.root / "cargo.exe"
        cargo_exe.write_bytes(b"Candle Cargo compiler surrogate")
        artifact = self.root / "target/release/examples" / f"{alias}.exe"
        artifact.parent.mkdir(parents=True)
        shutil.copyfile(self.candle, artifact)
        path = self.root / "candle-build.log"
        path.write_bytes(b"Candle Cargo build log surrogate")
        log = q2_cpu.identity(path)
        payload = [str(self.root / "pwsh.exe"), "-NoProfile", "-NonInteractive", "-File", str(build_script)]
        producer = q2_cpu.save(self.root / "candle-producer.json", dict(
            schema="edgesymbio.windows-build-owner.v1", status="completed", child_exit_code=0,
            owner_pid=42, exact_job_name="candle-cpu-build", payload_argv=payload))
        job = q2_cpu.save(self.root / "candle-job.json", dict(
            schema="edgesymbio.windows-job-run.v1", status="completed", bounded=True,
            child_exit_code=0, runner_exit_code=0, timed_out=False, cleanup_verified=True,
            assigned_child_pid=41, producer_pid=42, exact_job_name="candle-cpu-build", payload_argv=payload))
        target = {"kind": ["example"], "crate_types": ["bin"], "edition": "2024", "required-features": [],
                  "test": False, "doctest": False, "doc": False}
        targets = {"original": target | {"name": "lfm2-moe", "src_path": example["path"]},
                   "alias": target | {"name": alias, "src_path": str(snapshot / "candle-examples/examples" / alias / "main.rs")}}
        build = q2_cpu.save(self.root / "clean-cargo.json", dict(
            candidate=base, tree=tree, retained=binary["path"], sha256=binary["sha256"],
            example_sha256=example["sha256"], lock_sha256=lock["sha256"],
            argv=[str(cargo_exe),"build","--release","--locked","--offline","-j","2",
                  "-p","candle-examples","--example",alias],
            working_directory=str(snapshot), build=script_identity, log=log, producer_pid=42,
            exit_code=0, cargo_executable=q2_cpu.identity(cargo_exe), artifact=q2_cpu.identity(artifact),
            alias_source_sha256=example["sha256"], target_metadata=targets))
        destination = self.root / "candle-build.json"
        bound = q2_cpu.save(destination, dict(
            schema=q2_cpu.CANDLE_BUILD_SCHEMA, status="clean-published-source-release-built", model_runs=0, binary=binary,
            base=base, tree=tree, lock=lock, source=source, cargo=build,
            producer=producer, job=job, log=log, build=script_identity))
        self.args.candle_build_receipt = destination
        self.args.candle_build_sha256 = bound["sha256"]
        return bound, snapshot

    def test_clean_build_binds_snapshot_separately_and_refuses_drift_before_launch(self):
        bound, snapshot = self.clean_build()
        self.candle_source.write_bytes(b"Unrelated local edit")
        path, packet = self.packet()
        self.assertEqual(packet["candle_build_receipt"], bound)
        live = {row["path"]:row["sha256"] for row in q2_cpu.load(Path(packet["source_inventory"]["path"]))}
        self.assertEqual(live[q2_cpu.CANDLE_EXAMPLE], q2_cpu.digest(self.candle_source))
        self.assertNotEqual(live[q2_cpu.CANDLE_EXAMPLE], q2_cpu.digest(snapshot / q2_cpu.CANDLE_EXAMPLE))
        self.assertEqual(q2_cpu.check_inputs_for_launch(self.root, path, q2_cpu.digest(path))["status"], "inputs-verified")
        (snapshot / q2_cpu.CANDLE_EXAMPLE).write_bytes(b"Modified published snapshot")
        with self.assertRaisesRegex(ValueError, "support source snapshot changed"):
            q2_cpu.check_inputs_for_launch(self.root, path, q2_cpu.digest(path))
        self.evidence(packet)
        self.assertEqual(q2_cpu.qualify(self.root, path, q2_cpu.digest(path))["status"], "passed")

    def test_candle_build_rejects_unrelated_successful_reference_execution(self):
        bound, _ = self.clean_build()
        path = Path(bound["path"])
        receipt = q2_cpu.load(path)
        reference = q2_cpu.load(self.build_receipt)
        with self.assertRaisesRegex(ValueError, "do not bind the observed build payload"):
            substituted = q2_cpu.save(path, receipt | {key: reference[key] for key in ("producer", "job", "log")})
            q2_cpu.verify_candle_build(self.root, substituted, q2_cpu.identity(self.candle), check_snapshot=True)

    def test_candle_build_accepts_git_crlf_and_refuses_consistently_rehashed_content(self):
        bound, snapshot = self.clean_build()
        path = Path(bound["path"])
        receipt = q2_cpu.load(path)
        source_path = Path(receipt["source"]["path"])
        cargo_path = Path(receipt["cargo"]["path"])
        source = q2_cpu.load(source_path)
        cargo = q2_cpu.load(cargo_path)
        example = snapshot / q2_cpu.CANDLE_EXAMPLE
        for suffix in (b"\r\n", b" with invented code\n"):
            example.write_bytes(b"Candle source surrogate" + suffix)
            source["example"] = q2_cpu.identity(example)
            source["files"][q2_cpu.CANDLE_EXAMPLE] = cargo["example_sha256"] = cargo["alias_source_sha256"] = q2_cpu.digest(example)
            receipt["source"] = q2_cpu.save(source_path, source)
            receipt["cargo"] = q2_cpu.save(cargo_path, cargo)
            rebound = q2_cpu.save(path, receipt)
            if suffix == b"\r\n":
                q2_cpu.verify_candle_build(self.root, rebound, q2_cpu.identity(self.candle), check_snapshot=True)
            else:
                with self.assertRaisesRegex(ValueError, "bytes differ from the Git blob"):
                    q2_cpu.verify_candle_build(self.root, rebound, q2_cpu.identity(self.candle), check_snapshot=True)

    def test_candle_build_refuses_metadata_mismatch_and_changed_link_output(self):
        bound, _ = self.clean_build()
        path = Path(bound["path"])
        receipt = q2_cpu.load(path)
        cargo_path = Path(receipt["cargo"]["path"])
        cargo = q2_cpu.load(cargo_path)
        bad_cargo = copy.deepcopy(cargo)
        bad_cargo["target_metadata"]["alias"]["test"] = True
        rebound = q2_cpu.save(path, receipt | {"cargo": q2_cpu.save(cargo_path, bad_cargo)})
        with self.assertRaisesRegex(ValueError, "differs in example source or target metadata"):
            q2_cpu.verify_candle_build(self.root, rebound, q2_cpu.identity(self.candle), check_snapshot=True)
        rebound = q2_cpu.save(path, receipt | {"cargo": q2_cpu.save(cargo_path, cargo)})
        Path(cargo["artifact"]["path"]).write_bytes(b"Different Cargo output")
        with self.assertRaisesRegex(ValueError, "original build output changed"):
            q2_cpu.verify_candle_build(self.root, rebound, q2_cpu.identity(self.candle), check_snapshot=True)

    def test_clean_build_refuses_a_different_binary_before_preparation(self):
        self.clean_build()
        self.candle.write_bytes(b"Other CPU executable")
        with self.assertRaisesRegex(ValueError, "executable does not match the reviewed clean support build"):
            q2_cpu.prepare(self.root, self.args)
        self.assertFalse(self.output.exists())

    def test_reference_settings_are_required_on_new_packets(self):
        path, packet = self.packet()
        self.assertEqual(packet["reference_environment"], q2_cpu.REFERENCE_ENVIRONMENT)
        reference, candle = packet["children"][:2]
        self.assertTrue(reference["qad_q2_reference"])
        self.assertEqual(reference["environment"], q2_cpu.ENVIRONMENT | q2_cpu.REFERENCE_ENVIRONMENT)
        self.assertEqual(candle["environment"], q2_cpu.ENVIRONMENT)
        invalid = ({}, {"GGML_CPU_TILED_MM": "", "GGML_CPU_TILED_MM_FORCE": "0"},
                   {"GGML_CPU_TILED_MM": "1", "GGML_CPU_TILED_MM_FORCE": "1"})
        for value in invalid:
            with self.subTest(value=value):
                packet["reference_environment"] = value
                packet["children"] = q2_cpu.commands(self.root, self.output, packet)
                q2_cpu.save(path, packet)
                with self.assertRaisesRegex(ValueError, "packet QAD-Q2 reference environment"):
                    q2_cpu.check_inputs_for_launch(self.root, path, q2_cpu.digest(path))

    def test_grader_refuses_missing_or_conflicting_effective_reference_environment(self):
        path, packet = self.packet()
        self.evidence(packet)
        job_path = Path(packet["children"][0]["evidence"])
        job = q2_cpu.load(job_path)
        for value in (None, {}, {"GGML_CPU_TILED_MM": "", "GGML_CPU_TILED_MM_FORCE": "0"},
                      {"GGML_CPU_TILED_MM": "1", "GGML_CPU_TILED_MM_FORCE": "1"}):
            with self.subTest(value=value):
                wrong = job.copy()
                wrong.pop("qad_q2_reference_environment")
                if value is not None:
                    wrong["qad_q2_reference_environment"] = value
                q2_cpu.save(job_path, wrong)
                with self.assertRaisesRegex(ValueError, "effective QAD-Q2 reference environment"):
                    q2_cpu.qualify(self.root, path, q2_cpu.digest(path))
        q2_cpu.save(job_path, job | {"runner_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "owner Job runner differs"):
            q2_cpu.qualify(self.root, path, q2_cpu.digest(path))

    def test_legacy_result_grades_after_runner_changes_but_cannot_launch(self):
        path, packet = self.packet()
        packet["schema"] = q2_cpu.LEGACY_PACKET_SCHEMA
        packet.pop("reference_environment")
        packet["children"] = q2_cpu.commands(self.root, self.output, packet)
        q2_cpu.save(path, packet)
        digest = q2_cpu.digest(path)
        self.evidence(packet)
        runner = self.root / q2_cpu.JOB_RUNNER
        runner.write_bytes(b"new owner Job runner")
        self.assertEqual(q2_cpu.qualify(self.root, path, digest)["status"], "passed")
        with self.assertRaisesRegex(ValueError, "historical grading only"):
            q2_cpu.check_inputs_for_launch(self.root, path, digest)
        packet["owner_job_runner"]["sha256"] = "0" * 64
        q2_cpu.save(path, packet)
        with self.assertRaisesRegex(ValueError, "owner Job runner changed"):
            q2_cpu.qualify(self.root, path, q2_cpu.digest(path))

    def test_completed_arithmetic_uses_the_same_grader_without_admitting_unicode(self):
        path, packet = self.packet()
        digest = q2_cpu.digest(path)
        self.evidence(packet, completed=2)
        arithmetic = q2_cpu.qualify(self.root, path, digest, arithmetic_only=True)
        self.assertEqual(arithmetic["status"], "arithmetic-passed")
        self.assertEqual(arithmetic["scope"], "windows-cpu-arithmetic-selected-logits")
        self.assertEqual(list(arithmetic["results"]), ["arithmetic"])
        self.assertEqual(len(arithmetic["jobs"]), 2)
        with self.assertRaises(FileNotFoundError):
            q2_cpu.qualify(self.root, path, digest)

        self.evidence(packet)
        complete = q2_cpu.qualify(self.root, path, digest)
        self.assertEqual(arithmetic["results"]["arithmetic"], complete["results"]["arithmetic"])
        self.assertEqual(arithmetic["jobs"], complete["jobs"][:2])

    def test_refuses_model_changed_at_the_same_path_after_preparation(self):
        path, packet = self.packet()
        self.evidence(packet)
        self.model.write_bytes(self.model.read_bytes()[:-1] + b"X")
        for action in (q2_cpu.check_inputs_for_launch, q2_cpu.qualify):
            with self.subTest(action=action.__name__):
                with self.assertRaisesRegex(ValueError, "QAD-Q2 full-file SHA-256 differs"):
                    action(self.root, path, q2_cpu.digest(path))

    def test_launch_input_check_runs_without_jobs_and_refuses_changed_executable(self):
        path, packet = self.packet()
        before = q2_cpu.digest(path)
        report = q2_cpu.check_inputs_for_launch(self.root, path, before)
        self.assertEqual(report["status"], "inputs-verified")
        self.assertEqual(report["model_runs"], 0)
        self.assertGreater(report["source_files_verified"], 0)
        self.assertEqual(report["model"], packet["model"])
        self.reference.write_bytes(b"replacement executable surrogate")
        with self.assertRaisesRegex(ValueError, "reference_cpu executable changed"):
            q2_cpu.check_inputs_for_launch(self.root, path, before)

    def test_live_source_readback_refuses_drift_and_keeps_historical_grading(self):
        path, packet = self.packet()
        digest = q2_cpu.digest(path)
        self.evidence(packet)
        self.status.write_bytes(b"Candidate reviewed after sealing")
        self.assertEqual(q2_cpu.check_inputs_for_launch(self.root, path, digest)["status"], "inputs-verified")

        source = self.candle_source
        original = source.read_bytes()
        source.write_bytes(b"Changed build input after sealing")
        with self.assertRaisesRegex(ValueError, "packet live source differs: candle-examples/examples/lfm2-moe/main.rs"):
            q2_cpu.check_inputs_for_launch(self.root, path, digest)
        self.assertEqual(q2_cpu.qualify(self.root, path, digest)["status"], "passed")
        source.write_bytes(original)

        source.with_name("new_module.rs").write_bytes(b"New build input after sealing")
        with self.assertRaisesRegex(ValueError, "packet live source differs: candle-examples/examples/lfm2-moe/new_module.rs"):
            q2_cpu.check_inputs_for_launch(self.root, path, digest)

    def test_refuses_reference_binary_from_outside_the_owned_link(self):
        self.reference.write_bytes(b"unrelated reference at the expected Release path")
        with self.assertRaisesRegex(ValueError, "reference executable or source differs from the owned link"):
            q2_cpu.prepare(self.root, self.args)

    def test_refuses_rewritten_reference_link_evidence(self):
        path, _ = self.packet()
        self.link_record.write_bytes(self.link_record.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "reference link record changed"):
            q2_cpu.check_inputs_for_launch(self.root, path, q2_cpu.digest(path))

    def test_refuses_bound_reference_job_without_cleanup(self):
        receipt = q2_cpu.load(self.build_receipt)
        job_path = Path(receipt["job"]["path"])
        job = q2_cpu.load(job_path)
        job["cleanup_verified"] = False
        receipt["job"] = q2_cpu.save(job_path, job)
        q2_cpu.save(self.build_receipt, receipt)
        with self.assertRaisesRegex(ValueError, "reference build Job exit or cleanup"):
            q2_cpu.prepare(self.root, self.args)

    def test_refuses_changed_packet_supporting_evidence(self):
        path, packet = self.packet()
        self.evidence(packet)
        for binding, message in (
            (packet["source_inventory"], "source inventory"),
            (packet["tokenizer"]["verification"], "tokenizer verification"),
            (packet["owner_job_runner"], "owner Job runner"),
        ):
            with self.subTest(message=message):
                target = Path(binding["path"])
                data = target.read_bytes()
                try:
                    target.write_bytes(data + b"\n")
                    with self.assertRaisesRegex(ValueError, message):
                        q2_cpu.qualify(self.root, path, q2_cpu.digest(path))
                finally:
                    target.write_bytes(data)

    def test_artifact_profile_reference_and_tokenizer_refusals(self):
        for filename, value, error in (
            (self.model, self.model.read_bytes()[:-1], "file size"),
            (self.model, self.model.read_bytes()[:-1] + b"X", "full-file SHA-256"),
            (self.model, b"X" + self.model.read_bytes()[1:], "header SHA-256"),
            (self.archive, self.archive.read_bytes() + b"X", "source archive"),
            (self.cache, self.cache.read_bytes().replace(b"GGML_CUDA:BOOL=OFF", b"GGML_CUDA:BOOL=ON"), "CPU build"),
            (self.reference_source / "CMakeLists.txt", b"changed source", "build source differs"),
        ):
            with self.subTest(error=error):
                initial = filename.read_bytes()
                filename.write_bytes(value)
                try:
                    with self.assertRaisesRegex(ValueError, error):
                        q2_cpu.prepare(self.root, self.args)
                finally:
                    filename.write_bytes(initial)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "checked-in QAD-Q2"):
            q2_cpu.load_profile(self.root, self.source_lock)
        def wrong_ids(*args):
            report = self.inspect(*args)
            if "token_ids" in report:
                report["token_ids"] = [1]
            return report
        with patch.object(q2_cpu, "run_inspector", side_effect=wrong_ids):
            with self.assertRaisesRegex(ValueError, "does not reproduce arithmetic"):
                q2_cpu.prepare(self.root, self.args)

    def test_refuses_cuda_child_and_stale_packet(self):
        path, packet = self.packet()
        before = q2_cpu.digest(path)
        packet["children"][1]["arguments"].extend(["--cuda", "0"])
        q2_cpu.save(path, packet)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            q2_cpu.qualify(self.root, path, before)
        with self.assertRaisesRegex(ValueError, "frozen CPU commands"):
            q2_cpu.qualify(self.root, path, q2_cpu.digest(path))

    def test_result_and_job_refusals(self):
        path, packet = self.packet()
        for change, error in (
            (lambda r, j: r.pop("reset_replay"), "missing actual reset"),
            (lambda r, j: r["reset_replay"]["probe_logits"][0].__setitem__(0, 0.01), "reset logits diverged"),
            (lambda r, j: r["reset_replay"]["probe_top1"].__setitem__(0, 3), "next-token selections differ"),
            (lambda r, j: r["reset_replay"]["probe_logits"].pop(), "missing probe logit"),
            (lambda r, j: r.update(probe_logits=[[v + 100 for v in row] for row in r["probe_logits"]]), "reset logits diverged"),
            (lambda r, j: (r["probe_logits"][0].__setitem__(0, 100),
                           r["reset_replay"]["probe_logits"][0].__setitem__(0, 100)), "selected logit limits exceeded"),
            (lambda r, j: (r.update(probe_logits=[[v + 0.1 for v in row] for row in r["probe_logits"]]),
                           r["reset_replay"].update(probe_logits=r["probe_logits"])), "selected logit limits exceeded"),
            (lambda r, j: (r["probe_logits"][0].__setitem__(0, float("nan")),
                           r["reset_replay"]["probe_logits"][0].__setitem__(0, float("nan"))), "nonfinite"),
            (lambda r, j: r.update(packed_expert_bytes=42), "retained expert storage"),
            (lambda r, j: r.update(device="cuda"), "wrong runtime backend"),
            (lambda r, j: r["timing"].update(decode_seconds=99), "timings exceed Job elapsed"),
            (lambda r, j: j.update(executable_sha256="0" * 64), "Job executable"),
            (lambda r, j: j["arguments"].pop(), "Job executable"),
            (lambda r, j: j.update(pid_absent_after_cleanup=False), "owned cleanup"),
            (lambda r, j: j.update(peak_job_memory_bytes=j["max_job_memory_bytes"] + 1), "excessive peak"),
            (lambda r, j: j.update(started_at_utc="2026-12-01T00:00:00+00:00"), "serial execution"),
        ):
            with self.subTest(error=error):
                self.evidence(packet, change)
                with self.assertRaisesRegex(ValueError, error):
                    q2_cpu.qualify(self.root, path, q2_cpu.digest(path))
        self.evidence(packet)
        job = packet["children"][1]
        with Path(job["combined_log"]).open("ab") as stream:
            stream.write(b"added after Job\n")
        with self.assertRaisesRegex(ValueError, "log differs"):
            q2_cpu.qualify(self.root, path, q2_cpu.digest(path))

    def test_prefill_logit_failure_is_reported_with_later_top1_mismatch(self):
        path, packet = self.packet()

        def mismatch(record, _job):
            for trace in (record, record["reset_replay"]):
                trace["probe_logits"][0][0] += 0.3
                trace["probe_top1"][2] ^= 1

        self.evidence(packet, mismatch, completed=2)
        for arithmetic_only in (False, True):
            with self.subTest(arithmetic_only=arithmetic_only):
                with self.assertRaises(ValueError) as error:
                    q2_cpu.qualify(self.root, path, q2_cpu.digest(path), arithmetic_only=arithmetic_only)
                self.assertIn("first absolute-limit violation at prefill (position 0)", str(error.exception))
                self.assertIn("next-token selections differ at zero-based position 2", str(error.exception))


if __name__ == "__main__":
    unittest.main()
