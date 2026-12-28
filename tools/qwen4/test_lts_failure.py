"""Model-free checks for failed-phase readback."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from intake import sha256
from lts_failure import diagnose, main
from qualify_lts import command


class FailureReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.phase = Path(tmp.name).resolve() / "suite3"
        self.phase.mkdir()
        plan = dict(exe="qwen4.exe", config="inputs/config.json", weights="gguf", vocab="vocab",
                    thresholds=dict(min_free_mib=2048, max_cleanup_s=15))
        plan["argv"] = command(plan)
        raw = json.dumps(plan).encode()
        (self.phase.parent / "plan.json").write_bytes(raw)
        self.pin = sha256(raw)
        self.owner = dict(owner_pid=9, started="before", plan=self.pin, phase="suite3",
                          command=plan["argv"], output=str(self.phase))
        self.write("owner", self.owner)
        self.launch = dict(self.owner, launched="now",
                           members=[dict(pid=33, in_job=True, executable_path=plan["exe"])])
        self.cleanup = dict(exit_code=124, active_after_wait=[], process_handle_closed=True,
                            pipes_closed=True)
        self.timing = dict(samples=[[1, 8469, [33]], [2, 1636, [33, 42]], [3, 16512, [42]]],
                           minimum_free_mib=1636, before_mib=22455, after_mib=16512, count=2,
                           reasons=["running reserve or deadline violated"], owned_release=False,
                           release_ms=15110)

    def write(self, name, data):
        (self.phase / (name + ".json")).write_text(json.dumps(data), encoding="utf8")

    def record_stop(self):
        self.write("launch", self.launch)
        self.write("job", dict(self.launch, cleanup=self.cleanup, events=["released"]))
        self.write("timing", self.timing)

    def test_guard_stop_keeps_failure_and_separates_release(self):
        self.record_stop()
        before = {p: p.read_bytes() for p in self.phase.iterdir()}
        with patch("sys.argv", ["report", str(self.phase), self.pin]), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(), 1)
        report = json.loads(out.getvalue())
        self.assertEqual(report["reason"], "vram_reserve")
        self.assertEqual(report["last_running_mib"], 1636)
        self.assertEqual(report["other_gpu_pids"], [42])
        self.assertTrue(report["job_released"] and report["final_gpu_pid_absent"])
        self.assertFalse(report["gpu_release_verified"])
        self.assertEqual(before, {p: p.read_bytes() for p in self.phase.iterdir()})

    def test_postflight_low_does_not_explain_running_stop(self):
        self.timing["samples"][1][1] = 2048
        self.timing["samples"].insert(2, [2.5, 1636, [42]])
        self.record_stop()
        self.assertEqual(diagnose(self.phase, self.pin)["reason"], "deadline")

    def test_worker_departure_is_separate_from_device_headroom(self):
        self.launch["members"][0].update(status="identified", created_at_utc="2026-12-27T07:00:55.1091235Z")
        self.cleanup.update(exit_code=0, forced=False, release_ms=459)
        self.timing.update(before_mib=23098, after_mib=21673, minimum_free_mib=6399, count=3,
                           samples=[[1, 6399, [33, 42]], [2, 7001, [33, 42]], [3, 21435, [42]],
                                    [3.1, 21791, [42]], [7, 21989, [42]], [11, 21673, [42]],
                                    [15, 21673, [42]], [17.68, 21673, [42]]],
                           release_ms=15147,
                           reasons=["GPU release unverified", "VRAM pressure", "concurrent GPU process"])
        self.record_stop()
        report = diagnose(self.phase, self.pin)
        self.assertEqual(report["reason"], "device_memory_recovery")
        self.assertFalse(report["gpu_release_verified"])
        release = report["release"]
        self.assertTrue(release["worker_departure_verified"])
        self.assertAlmostEqual(release["first_postflight_upper_ms"], 567)
        self.assertEqual(release["worker_vram"], dict(status="not_recorded", verified=False))
        self.assertEqual(release["device_change_at_pid_exit_mib"], 14434)
        self.assertEqual(release["device_peak_drop_mib"], 16699)
        self.assertEqual(release["device_required_above_mib"], 22074)
        self.assertEqual(release["device_best_postflight_mib"], 21989)
        self.assertEqual(release["other_gpu_pids"], [42])
        self.assertFalse(release["device_postflight_recovered"])
        self.write("timing", self.timing | dict(release=release | dict(device_postflight_recovered=True)))
        with self.assertRaisesRegex(ValueError, "missing worker memory"):
            diagnose(self.phase, self.pin)

    def test_low_sample_alone_does_not_establish_guard_termination(self):
        self.cleanup.update(exit_code=1, active_after_wait=[33])
        self.record_stop()
        result = diagnose(self.phase, self.pin)
        self.assertFalse(result["job_released"])
        self.assertEqual(result["reason"], "incomplete_worker")

    def test_unconsumed_admission_and_conflicting_launch(self):
        self.write("job", dict(self.owner, events=["claimed", "released"], traces=[], cleanup=None))
        self.write("admission-refused", [[0, 22000, 4, 32 << 30, [42]]])
        self.assertFalse(diagnose(self.phase, self.pin)["launched"])
        self.record_stop()
        with self.assertRaisesRegex(ValueError, "conflicting launch"):
            diagnose(self.phase, self.pin)

    def test_wddm_refusal_has_no_worker(self):
        self.write("job", dict(self.owner, events=["claimed", "released"], traces=[], cleanup=None))
        self.write("wddm-refused", dict(reason="foreign engine execution", plan=self.pin, nonce="w"))
        result = diagnose(self.phase, self.pin)
        self.assertEqual(result["reason"], "wddm_refused")
        self.assertFalse(result["launched"])
        self.record_stop()
        with self.assertRaisesRegex(ValueError, "conflicting launch"):
            diagnose(self.phase, self.pin)

    def test_inconsistent_or_truncated_telemetry(self):
        self.record_stop()
        for changes in (dict(count=True), dict(count=3), dict(samples=[[1, 42]]),
                        dict(after_mib=22000), dict(owned_release=True)):
            self.write("timing", self.timing | changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                diagnose(self.phase, self.pin)

    def test_wrong_pin_swapped_command_or_completed_phase(self):
        self.record_stop()
        with self.assertRaisesRegex(ValueError, "plan changed"):
            diagnose(self.phase, "0" * 64)
        self.write("job", self.launch | dict(command=["other"]))
        with self.assertRaisesRegex(ValueError, "wrong phase"):
            diagnose(self.phase, self.pin)
        self.write("result", {})
        with self.assertRaisesRegex(ValueError, "already has a result"):
            diagnose(self.phase, self.pin)
