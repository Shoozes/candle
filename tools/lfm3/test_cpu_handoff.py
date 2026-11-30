"""Model-free controls for the single-w3 CPU evidence handoff."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .compare_probes import compare, read_object
from .ternary.contract import canonical, identity, write_json
from .verify_cpu_handoff import handoff


class CpuHandoffTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        root = self.root
        case_path, admission_path, packed, config, self.weights = (
            root / name for name in ("case.json", "admission.json", "w3.ptq1", "config.json", "weights"))
        for path in (packed, config, self.weights):
            path.write_bytes(path.name.encode())
        case = {"vocab_size": 32, "context": 5, "tokens": [1, 2, 3, 4, 5], "probes": list(range(8)), "max_abs": 0.001,
                "reference": {"device": "cpu", "chunk": 4}, "candidate": {"device": "cpu", "chunk": 4}}
        write_json(case_path, case)
        packed_id = identity(packed)
        tied_role, w3 = "model.embed_tokens.weight", "model.layers.0.feed_forward.w3.weight"
        write_json(admission_path, {"schema": "candle.lfm3.real-checkpoint-admission.v1",
                   "input_paths": {"weights": str(self.weights), "config": str(config)},
                   "candidate": {"source_shard": identity(self.weights), "assets": {"config": identity(config)},
                                 "target": {"dense_dtype": "F32", "device": "Windows CPU", "packed_dtype": "PTQ1_0"},
                                 "tensors": {tied_role: {}, w3: {}}, "tied_embedding_output_role": tied_role,
                                 "replaced_tensor": {"role": w3, "packed": packed_id}},
                   "storage_bytes": {"mixed_f32_dense_weight_bytes": 32}})
        self.packet_path, self.closeout_path = root / "packet.json", root / "closeout.json"
        packet = {"schema": "candle.lfm3.real-w3-cpu-parity.v1", "base": "source", "case": str(case_path),
                  "admission": str(admission_path), "packed_w3": str(packed), "repository": str(root),
                  "files": {str(path): identity(path) for path in (case_path, admission_path, packed)},
                  "acceptance": {"top_ids_exact": 5, "logits": 40, "max_abs_logit": 0.001}}
        common = {"device": "cpu", "dtype": "f32", "context": 5, "chunk": 4, "tokens": case["tokens"],
                  "probes": case["probes"], "top_ids": case["tokens"], "probe_logits": [[1.0] * 8 for _ in range(5)],
                  "cache_check_passed": True}
        reports = {"reference": dict(common, packed_w3={**packed_id, "admission_sha256": identity(admission_path)["sha256"]}),
                   "candidate": dict(common, packed_tensor_count=1, packed_weight_bytes=packed_id["bytes"],
                                     dense_tensor_count=1, dense_weight_bytes=32, shared_embedding_head=True)}
        stages, comparison = {}, compare(reports["reference"], reports["candidate"], case)
        for i, (side, report) in enumerate(reports.items()):
            command = ["--weights", str(self.weights), "--config", str(config), "--packed-w3", str(packed),
                       "--real-admission", str(admission_path)]
            if side == "reference":
                command.extend(("--case", str(case_path)))
            executable = root / f"{side}.exe"
            executable.write_bytes(side.encode())
            exe = identity(executable)
            packet[side] = {"arguments": command, "executable": str(executable), "job_bytes": 12, "timeout_seconds": 900}
            packet["files"][str(executable)] = exe
            log, report_path, job = (root / f"{side}.{suffix}" for suffix in ("log", "report.json", "job.json"))
            write_json(report_path, report)
            log.write_bytes(b"Fixture report\n" + canonical(report))
            log_id = identity(log)
            write_json(job, {"contract": "candle-lfm2-vl-bounded-oracle-v1", "child_exit_code": 0,
                             "termination_reason": "exited", "error": None, "job_assigned": True,
                             "assigned_before_resume": True, "resumed": True, "pid_absent_after_cleanup": True,
                             "started_at_utc": f"2026-11-30T00:0{i}:00Z", "ended_at_utc": f"2026-11-30T00:0{i}:30Z",
                             "arguments_redacted": False, "arguments": command, "working_directory": str(root),
                             "executable_path": str(executable), "executable_bytes": exe["bytes"], "executable_sha256": exe["sha256"],
                             "concurrency_scope": "OwnedJob", "timeout_seconds": 900, "max_job_memory_bytes": 8,
                             "peak_job_memory_bytes": 6, "combined_log_path": str(log),
                             "combined_log_bytes": log_id["bytes"], "combined_log_sha256": log_id["sha256"]})
            stages[side] = {"job_sha256": identity(job)["sha256"], "report_sha256": identity(report_path)["sha256"],
                            "job_cap_bytes": 8, "peak_job_bytes": 6}
            comparison[f"{side}_sha256"] = stages[side]["report_sha256"]
        write_json(self.packet_path, packet)
        self.packet_sha = identity(self.packet_path)["sha256"]
        write_json(self.closeout_path, {"schema": "candle.lfm3.resealed-cpu-parity-closeout.v1", "packet_sha256": self.packet_sha,
                   "source_packet_base": "source", "wrapper_exit": 0, "model_jobs": 2, "cuda_runs": 0, "stages": stages,
                   "comparison": {**comparison, "case_sha256": identity(case_path)["sha256"]}})

    def verify(self):
        return handoff(self.packet_path, self.packet_sha, self.closeout_path, identity(self.closeout_path)["sha256"], self.root)

    def test_seals_candle_trace_as_reference_for_future_device(self):
        receipt = self.verify()
        self.assertEqual(receipt["status"], "cpu-baseline-bound")
        self.assertEqual(receipt["cpu_baseline"]["sha256"], identity(self.root / "candidate.report.json")["sha256"])
        self.assertEqual(receipt["comparison"]["probe_values"], 40)
        self.assertEqual(receipt["assets"]["checkpoint"]["sha256"], identity(self.weights)["sha256"])

    def test_refuses_changed_checkpoint(self):
        self.weights.write_bytes(b"changed weights")
        with self.assertRaisesRegex(ValueError, "admitted input changed"):
            self.verify()

    def test_refuses_detached_job_log(self):
        (self.root / "candidate.log").write_bytes(b"different Job output")
        with self.assertRaisesRegex(ValueError, "combined log differs"):
            self.verify()

    def test_rechecks_job_cleanup_even_with_matching_receipt_digests(self):
        job_path = self.root / "candidate.job.json"
        job, _ = read_object(job_path)
        job_path.write_bytes(canonical(dict(job, pid_absent_after_cleanup=False)))
        closeout, _ = read_object(self.closeout_path)
        closeout["stages"]["candidate"]["job_sha256"] = identity(job_path)["sha256"]
        self.closeout_path.write_bytes(canonical(closeout))
        with self.assertRaisesRegex(ValueError, "successful execution and cleanup"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
