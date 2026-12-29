"""Inert, clocked records for the actual WDDM and LTS eligibility checks."""
from contextlib import nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import qualify_lts as lts
import wddm_sensor as sensor
import wddm_timing as w


ENGINES = ["3d", "copy", "videodecode", "videoencode", "compute_0"]
PID = 12
MEMBER = dict(pid=PID, created_at_utc="2026-12-26T10:37:10.5455239Z", status="identified",
              in_job=True, executable_path="fixture.exe")
BIRTH = w._birth(MEMBER)


def tick(ms):
    return ms * 10000


def utc(ms):
    return BIRTH + tick(ms - 16450)


def calibrate(ms):
    q = tick(ms)
    return [[i, q, q, q*100, w.TICKS*100, q] for i in range(len(ENGINES))]


def sample(ms):
    def row(pid, born, first):
        return [pid, born, born, [[i, [kind, 0, first if i == 0 else 0, utc(ms), utc(ms), 1]]
                                  for i, kind in enumerate(ENGINES)]]

    values = [row(99, utc(0), 0)]
    if 16500 <= ms < 17000:
        values.append(row(PID, BIRTH, ms - 16500))
    return dict(event="sample", nonce="trial", index=(ms-1000)//250,
                q0=tick(ms)-1, q1=tick(ms)+1, wall=utc(ms)-1, wall_end=utc(ms)+1,
                clocks=calibrate(ms), collected=utc(ms), values=values, available=30 << 30,
                vram=[24000 << 20, 23000 << 20, 1000 << 20])


def marker(ms, name, **fields):
    return dict(nonce="trial", qpc=tick(ms), utc=utc(ms), event=name, **fields)


def dxg():
    return [
        ["start", "trial", 73, tick(101), utc(101), w.TICKS],
        [110, tick(102), 20, 0x10DE, 123],
        *[[250, tick(103), 20, i, t] for i, t in enumerate([1, 6, 2, 3, 0])],
        [29, tick(104), 77, 20, 99], [32, tick(105), 78, 77, 0],
        [27, tick(16510), 3, 20, PID], [30, tick(16520), 4, 3, 0],
        [175, tick(16600), 4, 2], [176, tick(16900), 4, 2],
        [31, tick(16980), 4, 3, 0], [28, tick(16990), 3, 20, PID],
    ]


class WorkerRelease(unittest.TestCase):
    def setUp(self):
        self.spec = dict(luid=123, physical=0)
        self.job = dict(members=[MEMBER], events=["released"], cleanup=dict(
            active_after_wait=[], pipes_closed=True, process_handle_closed=True,
            forced=False, exit_code=0, release_ms=100))
        self.timing = dict(samples=[[1, 8000, [PID, 99]], [2, 21000, [99]]], count=1,
                           before_mib=23000, minimum_free_mib=8000, after_mib=21000, release_ms=200,
                           owned_release=False, reasons=["GPU release unverified", "concurrent GPU process"],
                           worker_memory=dict(pid=PID, **self.spec, readings=[
                               [1, BIRTH + tick(100), BIRTH, BIRTH, 2, 15000 << 20],
                               [2, BIRTH + tick(1100), None, None, 1, None]]))

    def test_only_measure_the_identified_worker_on_the_right_adapter(self):
        def item(pid, used, node=0, luid=123, status=0, stamp=100):
            raw = SimpleNamespace(first=used, status=status, multi=1,
                                  stamp=SimpleNamespace(dwHighDateTime=0, dwLowDateTime=stamp))
            return SimpleNamespace(name=f"pid_{pid}_luid_0x00000000_0x{luid:08x}_phys_{node}", raw=raw)

        def read(*values):
            return sensor._dedicated(values, 123, 0, PID, 100, 99, 101)

        other = item(91, 8100)
        self.assertEqual(read(other, item(PID, 5), item(PID, 31, node=1)), (2, 5))
        self.assertEqual(read(other, item(PID, 400, luid=124)), (1, None))
        self.assertEqual(read(other, item(PID, 0)), (2, 0))
        for rows in ([], [item(PID, 0, node=1)], [item(PID, 0)]*2, [item(PID, 0, status=2)],
                     [item(PID, -1)], [other, item(PID, 0, stamp=99)], [item(PID, 0, stamp=102)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read(*rows)
        with self.assertRaisesRegex(ValueError, "stale memory collection"):
            sensor._dedicated([other], 123, 0, PID, 100, 600000099, 600000101)

    def test_board_drop_does_not_hide_worker_release_or_earn_timing_credit(self):
        release = w.release_evidence(self.job, self.timing, self.spec)
        self.assertEqual(release["worker_vram"], dict(status="released", verified=True,
                                                     peak_observed_bytes=15000 << 20, postflight="absent"))
        self.assertFalse(release["device_postflight_recovered"])
        self.assertEqual(release["other_gpu_pids"], [99])
        self.assertEqual(w.gpu_timing_errors(23000, self.timing["samples"], 1, {PID}),
                         {"GPU release unverified", "concurrent GPU process"})
        self.timing["samples"][-1][1] = self.timing["after_mib"] = 23000 - 1024
        self.assertFalse(w.release_evidence(self.job, self.timing, self.spec)["device_postflight_recovered"])
        self.timing["samples"][-1][1] = self.timing["after_mib"] = 23000 - 1023
        self.timing["owned_release"] = True
        self.assertTrue(w.release_evidence(self.job, self.timing, self.spec)["device_postflight_recovered"])
        self.assertIn("concurrent GPU process", w.gpu_timing_errors(23000, self.timing["samples"], 1, {PID}))

    def test_no_charged_worker_or_wrong_identity_cannot_prove_release(self):
        for index, field, value in [(0, 5, None), (0, 5, 0), (0, 2, BIRTH-1),
                                    (1, 3, BIRTH+1), (1, 5, 128), (1, 2, BIRTH)]:
            t = deepcopy(self.timing)
            t["worker_memory"]["readings"][index][field] = value
            with self.subTest(index=index, field=field, value=value):
                self.assertFalse(w.release_evidence(self.job, t, self.spec)["worker_vram"]["verified"])
        for change in (dict(pid=99), dict(luid=124), dict(physical=1), dict(readings=[])):
            t = self.timing | dict(worker_memory=self.timing["worker_memory"] | change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                w.release_evidence(self.job, t, self.spec)
        for field, value in [(0, 1.5), (1, BIRTH), (4, 0), (5, -1), (5, False)]:
            t = deepcopy(self.timing)
            t["worker_memory"]["readings"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                w.release_evidence(self.job, t, self.spec)

    def test_late_gapped_missing_or_unclosed_worker_never_released(self):
        for change in (dict(release_ms=15000.01), dict(reasons=["missing GPU telemetry"]),
                       dict(samples=[[1, 8000, []], [2, 21000, []]]),
                       dict(samples=[[1, 8000, [PID]], [2, 21000, [PID]]])):
            self.assertFalse(w.release_evidence(self.job, self.timing | change, self.spec)["worker_vram"]["verified"])
        for change in (dict(active_after_wait=[PID]), dict(pipes_closed=False),
                       dict(process_handle_closed=False), dict(release_ms=201)):
            j = self.job | dict(cleanup=self.job["cleanup"] | change)
            self.assertFalse(w.release_evidence(j, self.timing, self.spec)["worker_vram"]["verified"])

    def test_actual_monitor_keeps_headroom_and_worker_memory_independent(self):
        for final, failed in [(None, False), (0, False), (1234, True), (OSError("sensor"), True)]:
            clock = [1.]
            worker = SimpleNamespace(slot="gpu", process=SimpleNamespace(pid=PID), closing=1.8,
                                     runner=SimpleNamespace(CLEANUP_WAIT_SECONDS=15))
            data = [row[1:] for row in self.timing["worker_memory"]["readings"]]
            if isinstance(final, OSError):
                data[1] = final
            else:
                data[1][-1] = final
            memory = SimpleNamespace(**self.spec)
            with self.subTest(final=final), patch.object(memory, "sample", create=True, side_effect=data), \
                    patch.object(lts.time, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(lts.check, "gpu_sample", side_effect=[(8000, {PID}), (23000, set())]):
                monitor = lts.Monitor(worker, 23000, {}, memory)
                monitor.sample()
                clock[0] = 2.
                t = monitor.postflight(self.job, self.spec)
                self.assertTrue(t["owned_release"])
                self.assertEqual(t["release"], w.release_evidence(self.job, t, self.spec))
                self.assertEqual(t["release"]["worker_vram"]["verified"], not failed)
                self.assertEqual(t["timing_valid"], not failed)


class NvmlAdmission(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        for name, text in (("nvmlSystemGetDriverVersion", b"driver"), ("nvmlDeviceGetUUID", b"GPU-1"),
                           ("nvmlDeviceGetName", b"NVIDIA GeForce RTX 4090")):
            def write(*args, value=text):
                args[-2].value = value
                return 0

            getattr(self.api, name).side_effect = write
        self.sampler = sensor.NvmlSampler(self.api, 1, "GPU-1", "driver")
        self.util = (15, 7)
        self.memory = (24000 << 20, 21504 << 20, 2496 << 20)
        self.ids = [1496, 2340]

        def read(buf, values):
            buf._obj[:] = values
            return 0

        def processes(dev, count, rows):
            count._obj.value = len(self.ids)
            for row, pid in zip(rows, self.ids):
                row.pid = pid
                row.used = (1 << 64) - 1
            return 0

        self.api.nvmlDeviceGetUtilizationRates.side_effect = lambda dev, buf: read(buf, self.util)
        self.api.nvmlDeviceGetMemoryInfo.side_effect = lambda dev, buf: read(buf, self.memory)
        self.api.nvmlDeviceGetComputeRunningProcesses_v3.side_effect = processes

    def test_in_process_unfiltered_and_conservative(self):
        with patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected process")):
            self.assertEqual(self.sampler.info(), ("driver", 15))
            self.assertEqual(self.sampler.sample(), (21504, set(self.ids)))
            self.ids.clear()
            self.memory = (24000 << 20, (21504 << 20)-1, (2496 << 20)+1)
            free, ids = self.sampler.sample()
            self.assertEqual((free, ids), (21503, set()))
            self.assertFalse(w.admitted_sample(free, 0, 30 << 30, [], None))

    def test_bad_telemetry_never_starts_a_child_or_retries(self):
        with patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected process")):
            for ids in ([1, 1], [0], list(range(1, 4098))):
                self.ids = ids
                with self.assertRaises(ValueError):
                    self.sampler.sample()
            method = self.api.nvmlDeviceGetComputeRunningProcesses_v3
            method.reset_mock()
            method.side_effect = lambda *args: 7
            with self.assertRaises(OSError):
                self.sampler.sample()
            method.assert_called_once()
            self.memory = (2000, 2001, 10)
            with self.assertRaisesRegex(ValueError, "memory"):
                self.sampler.sample()
            self.util = (101, 0)
            with self.assertRaisesRegex(ValueError, "utilization"):
                self.sampler.info()
            for field in ("driver", "gpu"):
                with patch.object(self.sampler, field, "stale"), self.assertRaisesRegex(ValueError, "adapter"):
                    self.sampler.info()

    def test_monitor_uses_bound_sampler_through_release(self):
        worker = SimpleNamespace(process=SimpleNamespace(pid=2340), closing=1.8,
                                 runner=SimpleNamespace(CLEANUP_WAIT_SECONDS=15))
        self.sampler.binding = dict(pid=71, born=81)
        with patch.object(lts.time, "monotonic", side_effect=[1., 1.5, 2., 2.1]), \
                patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected process")):
            monitor = lts.Monitor(worker, 21504, {}, sampler=self.sampler)
            monitor.sample()
            self.ids.clear()
            result = monitor.postflight()
        self.assertEqual(result["sampler"], self.sampler.binding)
        self.assertTrue(result["owned_release"])
        self.assertFalse(result["timing_valid"])  # 1496 remains foreign.


class AdmissionProcesses(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        cases = [{} for _ in range(12)]
        cases[0] = dict(name="dev-layout", tokens=4232, decisions=7)
        cases[2] = dict(name="dev-blocks", tokens=5048, decisions=16)
        self.plan = dict(gpu="gpu", driver="pinned", desktop=[], wddm=dict(instances=[]), pins={},
                         diagnostic=w.SHARED, cases=cases)
        self.child, self.parent = self.root / "gpu.exe", self.root / "browser.exe"
        self.child.write_bytes(b"child")
        self.parent.write_bytes(b"parent")
        self.binding = dict(pid=99, born=100, path=str(self.child), parent=11, parent_born=50,
                            parent_path=str(self.parent))
        self.births = {99: 100, 11: 50}
        self.images = {99: SimpleNamespace(exe=lambda: str(self.child), create_time=lambda: 12, ppid=lambda: 11),
                       11: SimpleNamespace(exe=lambda: str(self.parent))}

    def refuse(self, pid=99):
        d = self.root / w.DIAGNOSTIC
        d.mkdir()
        lts.save(d / "owner.json", dict(plan="test"))
        sample = Mock(return_value=(20480, {pid}))
        sampler = SimpleNamespace(binding={}, info=lambda: ("pinned", 0), sample=sample)
        with patch.object(lts.psutil, "virtual_memory", return_value=SimpleNamespace(available=30 << 30)), \
                patch.object(lts.time, "sleep", side_effect=AssertionError("second sample")):
            with self.assertRaisesRegex(RuntimeError, "RTX 4090 admission refused"):
                lts.admit(self.plan, d, sampler)
        sample.assert_called_once()
        refusal = d / "admission-refused.json"
        self.assertEqual(json.loads(refusal.read_bytes())[0][-1], [pid])
        self.assertFalse((d / "admission.json").exists())
        sidecar = d / "admission-processes.json"
        if self.plan["diagnostic"] == w.SHARED_V2:
            self.assertFalse(sidecar.exists())
            return
        record = json.loads(sidecar.read_bytes())
        self.assertEqual(record["refusal"], w.digest(refusal))
        self.assertEqual(record["owner"], w.digest(d / "owner.json"))
        self.assertEqual(record["sample_index"], 0)
        row, = record["processes"]
        self.assertEqual(row["pid"], pid)
        return row

    @unittest.skipUnless(os.name == "nt", "Windows process creation times required")
    def test_real_process_and_parent_with_inert_gpu_sample(self):
        pid = os.getpid()
        parent = lts.psutil.Process(pid).parent()
        observed = self.refuse(pid)
        self.assertTrue(observed["stable"])
        self.assertEqual(observed["parent"], parent.pid)
        self.assertEqual(observed["path_sha256"], w.digest(sys.executable))
        self.assertEqual(observed["parent_path_sha256"], w.digest(parent.exe()))
        times = w.process_times()
        self.assertEqual((observed["born"], observed["parent_born"]), (times[pid], times[parent.pid]))

    def test_unlisted_pair_captured_without_admitting_it(self):
        self.plan["wddm"] = {}
        with patch.object(w, "process_times", return_value=self.births), \
                patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__):
            row = self.refuse()
        self.assertTrue(row["stable"])
        self.assertTrue(self.binding.items() <= row.items())
        self.assertEqual(row["path_sha256"], w.digest(self.child))
        self.assertEqual(row["parent_path_sha256"], w.digest(self.parent))
        self.assertEqual(self.plan["wddm"], {})

    @unittest.skipUnless(os.name == "nt", "Windows process creation times required")
    def test_real_child_exit_during_lookup_refuses(self):
        snapshot = w.process_times
        with subprocess.Popen([sys.executable, "-B", "-c", "import sys; sys.stdin.read()"],
                              stdin=subprocess.PIPE) as child:
            calls = 0

            def observe():
                nonlocal calls
                calls += 1
                if calls == 3:
                    child.communicate(timeout=5)
                return snapshot()

            with patch.object(w, "process_times", side_effect=observe):
                row = self.refuse(child.pid)
            self.assertEqual(child.returncode, 0)
            self.assertEqual(row["parent"], os.getpid())
            self.assertEqual(row["before"], row["born"])
            self.assertNotEqual(row["after"], row["born"])
            self.assertFalse(row["stable"])

    def test_missing_image_hash_keeps_refusal(self):
        self.parent.unlink()
        with patch.object(w, "process_times", return_value=self.births), \
                patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__):
            row = self.refuse()
        self.assertEqual(row["parent_path_error"], "FileNotFoundError")
        self.assertFalse(row["stable"])

    def test_bound_pair_exit_and_reuse_never_admit(self):
        self.plan["wddm"]["instances"] = [self.binding]
        self.plan["pins"] = {str(f): w.digest(f) for f in (self.child, self.parent)}
        # A general desktop entry must not bypass a more specific binding.
        self.plan["desktop"] = [dict(path=str(self.child), sha=w.digest(self.child))]
        for pid in (99, 11):
            for changed in (None, self.births[pid] + 1):
                for index in (0, 1, 2):
                    snapshots = [self.births] * 4
                    snapshots[index] = dict(self.births)
                    if changed is None:
                        del snapshots[index][pid]
                    else:
                        snapshots[index][pid] = changed
                    with self.subTest(pid=pid, changed=changed, index=index), \
                            TemporaryDirectory(dir=self.root) as sub, patch.object(self, "root", Path(sub)), \
                            patch.object(w, "process_times", side_effect=snapshots), \
                            patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__):
                        self.assertFalse(self.refuse()["stable"])

    def test_late_parent_exit_or_child_reuse_invalidates_observation(self):
        for final in ({99: 100}, {99: 101, 11: 50}):
            with self.subTest(final=final), TemporaryDirectory(dir=self.root) as sub, \
                    patch.object(self, "root", Path(sub)), \
                    patch.object(w, "process_times", side_effect=[self.births] * 3 + [final]), \
                    patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__):
                self.assertFalse(self.refuse()["stable"])

    def test_exited_child_or_inaccessible_parent_keeps_refusal(self):
        for err, sequence in (("NoSuchProcess", [lts.psutil.NoSuchProcess(99)]),
                              ("AccessDenied", [self.images[99], lts.psutil.AccessDenied(11)])):
            with self.subTest(err=err), TemporaryDirectory(dir=self.root) as sub, \
                    patch.object(self, "root", Path(sub)), patch.object(w, "process_times", return_value=self.births), \
                    patch.object(lts.psutil, "Process", side_effect=sequence):
                row = self.refuse()
                self.assertFalse(row["stable"])
                self.assertEqual(row["error"], err)

    def test_only_stable_pin_matches(self):
        with patch.object(w, "process_times", return_value=self.births), \
                patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__):
            desktop, refused = lts._observed_processes({99}, self.births, {}, [self.binding])
            self.assertEqual((desktop, refused), ({99: [str(self.child), 12]}, []))
            for wrong in (dict(parent=10), dict(parent_path=str(self.child)), dict(born=98)):
                desktop, refused = lts._observed_processes({99}, self.births, {}, [self.binding | wrong])
                self.assertFalse(desktop)
                self.assertEqual(len(refused), 1)

    def test_v2_keeps_original_refusal(self):
        self.plan["diagnostic"] = w.SHARED_V2
        with patch.object(w, "process_times", side_effect=AssertionError("v3 identity lookup")), \
                patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__):
            self.refuse()

    def configure_pair(self):
        image = self.root / "ms-playwright/chromium-1208/chrome-win64/chrome.exe"
        image.parent.mkdir(parents=True)
        image.write_bytes(b"pinned")
        self.pair = str(image)
        self.plan["wddm"].update(background=["desktop"], playwright_pair=self.pair)
        self.plan["pins"][self.pair] = w.digest(image)
        self.images[99].pid = 99
        self.images[99].exe = self.images[11].exe = lambda: self.pair
        for guard in (patch.dict(os.environ, LOCALAPPDATA=str(self.root)),
                      patch.object(w, "PLAYWRIGHT_SHA256", w.digest(image)),
                      patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__),
                      patch.object(lts.psutil, "virtual_memory", return_value=SimpleNamespace(available=30 << 30))):
            guard.start()
            self.addCleanup(guard.stop)

    def test_transient_pair_recorded_and_replayed(self):
        self.configure_pair()
        folder = self.root / w.DIAGNOSTIC
        folder.mkdir()
        times = iter([0, *[t for t in range(16) for _ in range(2)]])
        samples = [(20480, {99} if i in (5, 6) else set()) for i in range(16)]
        sampler = SimpleNamespace(binding={}, info=lambda: ("pinned", 34), sample=Mock(side_effect=samples))
        with patch.object(w, "process_times", return_value=self.births), \
                patch.object(lts.time, "monotonic", side_effect=times), patch.object(lts.time, "sleep"), \
                patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected process")):
            self.assertEqual(lts.admit(self.plan, folder, sampler), (20480, {}))
        report = json.loads((folder / "admission.json").read_bytes())
        self.assertEqual(w._pair_history(folder, self.plan["wddm"]), {99: (100, 11), 11: (50, None)})
        self.assertEqual([i for i, pairs in enumerate(report["pairs"]) if pairs], [5, 6])
        for change in (dict(parent=99), dict(parent_after=45), dict(parent_path=str(self.parent)),
                       dict(path=str(self.child)), dict(image_sha256="other"), dict(before=98),
                       dict(parent_before=30, parent_born=30, parent_after=30),
                       dict(before=300, born=300, after=300)):
            altered = deepcopy(report["pairs"])
            altered[6][0].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "NVIDIA process"):
                w.check_pair_samples(altered, report["samples"], self.pair)
        with self.assertRaisesRegex(ValueError, "missing GPU"):
            w.check_pair_samples(None, report["samples"], self.pair)

    def test_pair_is_v3_only_and_cannot_be_a_generic_desktop(self):
        self.configure_pair()
        self.assertEqual(w.diagnostic(self.plan, w.DIAGNOSTIC), w.SHARED)
        for phase in ("suite1", "cancel", "recovery"):
            with self.assertRaises(ValueError):
                w.diagnostic(self.plan, phase)
        for change in (dict(diagnostic=w.SHARED_V2), dict(pins={self.pair: "wrong"}),
                       dict(desktop=[dict(path=self.pair)]),
                       dict(wddm=dict(self.plan["wddm"], background=[self.pair])),
                       dict(wddm=dict(self.plan["wddm"], instances=[dict(path=self.pair)])),
                       dict(wddm=dict(self.plan["wddm"], playwright_pair=str(self.child)),
                            pins={str(self.child): w.PLAYWRIGHT_SHA256})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                w.diagnostic(dict(self.plan, **change), w.DIAGNOSTIC)
        Path(self.pair).write_bytes(b"replaced")
        with self.assertRaisesRegex(ValueError, "changed Playwright image"):
            lts.admit(self.plan, self.root / w.DIAGNOSTIC, None)

    def test_pair_live_lookup_fails_closed(self):
        self.configure_pair()
        for target, path in ((99, self.child), (11, self.parent)):
            with self.subTest(target=target), TemporaryDirectory(dir=self.root) as sub, \
                    patch.object(self, "root", Path(sub)), patch.object(w, "process_times", return_value=self.births), \
                    patch.object(self.images[target], "exe", return_value=str(path)):
                self.refuse()
        for changed in ({99: 100}, {11: 50}, {99: 100, 11: 101}, {99: 100, 11: 51}, {99: 101, 11: 50}):
            with self.subTest(changed=changed), TemporaryDirectory(dir=self.root) as sub, \
                    patch.object(self, "root", Path(sub)), \
                    patch.object(w, "process_times", side_effect=[self.births, self.births, changed, changed]):
                self.assertFalse(self.refuse()["stable"])
        with patch.object(w, "process_times", return_value=self.births), \
                patch("wddm_sensor.digest", return_value="changed mid-sample"):
            self.refuse()


class WindowsDesktop(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        system = self.root / "System32"
        system.mkdir()
        self.plan = dict(driver="pin", desktop=[], wddm=dict(nvml="nvml.dll"), pins={})
        self.images, self.births = {}, {}
        for i, (child, parent) in enumerate([("dwm.exe", "winlogon.exe"),
                                             ("WUDFHost.exe", "services.exe")]):
            for image in (system / child, system / parent):
                image.write_bytes(image.name.encode())
                self.plan["pins"][str(image)] = w.digest(image)
            pid, ppid = 50+i, 40+i
            self.births.update({pid: 200+i, ppid: 100+i})
            self.images[pid] = Mock()
            self.images[pid].exe.return_value = str(system / child)
            self.images[pid].ppid.return_value = ppid
            self.images[pid].create_time.return_value = 200+i
            self.images[ppid] = Mock()
            self.images[ppid].exe.return_value = str(system / parent)
            self.plan["desktop"].append(dict(
                path=str(system / child), sha=w.digest(system / child),
                identity=dict(pid=pid, born=200+i, parent=ppid, parent_born=100+i,
                              parent_path=str(system / parent))))
        for guard in (patch.dict(os.environ, SystemRoot=str(self.root)),
                      patch.object(w, "process_times", return_value=self.births),
                      patch.object(lts.psutil, "Process", side_effect=self.images.__getitem__),
                      patch.object(lts.psutil, "virtual_memory", return_value=SimpleNamespace(available=22 << 30))):
            guard.start()
            self.addCleanup(guard.stop)
        self.folder = self.root / "suite1"
        self.folder.mkdir()
        lts.save(self.folder / "owner.json", dict(plan="test"))
        self.sampler = SimpleNamespace(info=lambda: ("pin", 15), binding={},
                                       sample=Mock(return_value=(21504, {50, 51})))

    def test_presence_pinned_through_postflight(self):
        times = [0, *[t for t in range(16) for _ in range(2)]]
        with patch.object(lts.time, "monotonic", side_effect=times), patch.object(lts.time, "sleep"):
            _, desktop = lts.admit(self.plan, self.folder, self.sampler)
        self.assertEqual(set(desktop), {50, 51})
        report = json.loads((self.folder / "admission.json").read_bytes())
        self.assertEqual(len(report["windows_clients"]), 16)
        clients = w.windows_clients(self.plan, None)
        monitor = lts.Monitor(None, 21504, desktop, clients=clients, sampler=self.sampler)
        monitor.sample()
        self.assertFalse(monitor.errors)
        post = dict(samples=monitor.samples, windows_clients=monitor.observations)
        w._check_windows_history(self.plan, None, report, post)
        for field in ("born", "after", "before", "pid", "parent", "parent_born", "parent_after"):
            bad = deepcopy(report)
            bad["windows_clients"][2][1][field] += 1
            with self.assertRaises(ValueError):
                w._check_windows_history(self.plan, None, bad, post)
        with self.assertRaisesRegex(ValueError, "history"):
            w._check_windows_history(self.plan, None, report, dict(post, windows_clients=[]))
        self.births[40] += 1
        monitor.sample()
        self.assertIn("Windows client identity changed", monitor.errors)
        with self.assertRaises(ValueError):
            w._check_windows_history(self.plan, None, report, post)

    def test_second_host_same_parent_is_unreviewed(self):
        self.images[52] = self.images[51]
        self.births[52] = 202
        self.sampler.sample.return_value = 21504, {50, 51, 52}
        with self.assertRaisesRegex(RuntimeError, "no clean"):
            lts.admit(self.plan, self.folder, self.sampler)
        self.sampler.sample.assert_called_once()
        row, = json.loads((self.folder / "admission-processes.json").read_bytes())["processes"]
        self.assertEqual((row["pid"], row["parent"]), (52, 41))

    def test_missing_exact_host_refused(self):
        self.sampler.sample.return_value = 21504, {50}
        with self.assertRaisesRegex(RuntimeError, "no clean"):
            lts.admit(self.plan, self.folder, self.sampler)
        self.sampler.sample.assert_called_once()
        self.assertFalse((self.folder / "admission.json").exists())

    def test_no_role_fallback_or_unpinned_parent(self):
        with self.assertRaises(ValueError):
            w.windows_clients(self.plan, w.SHARED)
        for change in (None, dict(parent_path=self.images[41].exe()),
                       dict(parent_born=200), dict(pid=51), dict(pid=True)):
            altered = deepcopy(self.plan)
            row = altered["desktop"][0]
            if change is None:
                del row["identity"]
            else:
                row["identity"].update(change)
            with self.assertRaises(ValueError):
                w.windows_clients(altered, None)
        Path(self.images[40].exe()).write_bytes(b"replacement")
        with self.assertRaisesRegex(ValueError, "unbound desktop"):
            lts.admit(self.plan, self.folder, self.sampler)
        self.sampler.sample.assert_not_called()


class Timing(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve() / "suite1"
        self.folder.mkdir()
        wire = self.write("../requests.jsonl", {"prompt": "test"})
        reply = self.write("reports.jsonl", dict(
            text="result", generated_token_ids=[7], stop_token=248046, reset_verified=True,
            request_index=0, request_context=dict(request_index=0, position_before=0, prefix_reused_tokens=0,
                                                  prefix_reuse_enabled=False, prefix_reuse_active=False)))
        identity = dict(pid=PID, request_index=0, request_sha256=wire)
        events = [dict(identity, event="acknowledged", position_before=0, prefix_reuse_enabled=False,
                       prompt_ids_sha256="prompt"),
                  dict(identity, event="decision", decision_index=0, token_id=7, elapsed_us=110000),
                  dict(identity, event="decision", decision_index=1, token_id=248046, elapsed_us=150000)]
        (self.folder / "events.jsonl").write_bytes(b"".join(json.dumps(e).encode()+b"\n" for e in events))
        self.plan = dict(gpu="gpu", driver="pinned", argv=["fixture.exe"], exe="fixture.exe",
                         cases=[dict(wire=wire, ids="prompt", decisions=2)], pins={"reader": "hash"},
                         wddm=dict(luid=123, physical=0, observer="reader", engines=ENGINES))
        pin = self.write("../plan.json", self.plan)
        owner = dict(phase="suite1", output=str(self.folder), command=self.plan["argv"],
                     plan=pin, owner_pid=8)
        binding = self.write("owner.json", owner)
        launch = dict(owner, members=[MEMBER])
        launched = self.write("launch.json", launch)
        admission = self.write("admission.json", dict(quiet_s=15, driver="pinned",
                               samples=[[s, 23000, 0, 30 << 30, []] for s in range(16)]))
        trace = dict(index=0, request_sha256=wire, generation="one", decisions=2, output_sha256=reply,
                     ack_ms=10, ttft_ms=120)
        self.job = dict(launch, available_before=30 << 30, available_after=30 << 30,
                        max_processes=1, memory_limit=20 << 30, peak_job_bytes=16 << 30,
                        events=["released"], traces=[trace],
                        cleanup=dict(exit_code=0, active_after_wait=[], process_handle_closed=True,
                                     pipes_closed=True, forced=False, release_ms=100))
        self.timing = dict(owned_release=True, before_mib=23000, after_mib=23000, release_ms=120,
                           samples=[[16.6, 9000, [PID]], [17.05, 23000, []]], count=1,
                           minimum_free_mib=9000, timing_valid=True, reasons=[])
        self.marks = [
            marker(100, "start", binding=binding, observer="hash", gpu="gpu", parent=8, born=utc(0),
                   luid=123, physical=0, counter=w.TIMER, hz=w.TICKS),
            marker(200, "ready", pid=73, origin=tick(170)),
            marker(16300, "preflight", before_mib=23000, prefix=[tick(16280), 8, 8, 0, 0, 0, 0],
                   clocks=calibrate(16281),
                   dxg=dict(events=8, schedule_entries=0, execution=[], reasons=[],
                            clocks=dict(anchors=315, qpc_hz=w.TICKS, max_gap_ticks=tick(250),
                                        bracketed=0, before=0, after=0, reordered=0)),
                   report=dict(first=tick(1000)+1, last=tick(16250)-1, reasons=[], active=[],
                               max_gap_ms=250.0002, samples=62)),
            marker(16400, "launch", plan=pin, phase="suite1", admission=admission),
            marker(16500, "assigned", member=deepcopy(MEMBER), born=BIRTH, launch=launched),
            marker(16600, "request", index=0, wire=wire, ids="prompt"),
            marker(16950, "validated", trace=deepcopy(trace)),
            marker(17100, "cleanup", job=self.write("job.json", self.job), smi=self.write("smi.json", self.timing)),
            marker(17200, "released"),
            marker(18700, "end", exit=0, count=71, errors=[]),
        ]
        self.points = [sample(t) for t in range(1000, 18501, 250)]
        self.events = dxg()

    def write(self, name, data):
        path = self.folder / name
        path.write_bytes(json.dumps(data).encode() + b"\n")
        return w.digest(path)

    def grade(self, *, events=None, points=None, markers=None, lost=0, drained=1):
        events = events if events is not None else self.events
        markers = markers if markers is not None else self.marks
        points = points if points is not None else self.points
        trace = self.folder / "dxg.jsonl"
        entries = sum(r[0] == 0 for r in events)
        footer = ["end", tick(170), tick(18600), tick(18650), utc(18650),
                  *([0]*6), lost, 0, 0, 0, len(events)-1-entries, len(events)-1, 7, drained]
        trace.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in events+[footer]))
        markers[-1]["trace"] = w.digest(trace)
        rows = sorted(markers + points, key=lambda r: r.get("q1", r.get("qpc")))
        (self.folder / "counters.jsonl").write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in rows))
        return w.verify(self.folder, self.plan, self.job, self.timing)

    def rejected(self, **kw):
        try:
            outcome = self.grade(**kw)
        except (ValueError, KeyError, OSError, IndexError, StopIteration):
            return
        self.assertFalse(outcome["timing_valid"], outcome)

    def test_valid_requires_both_sources_and_trailing_coverage(self):
        good = self.grade()
        self.assertTrue(good["timing_valid"], good)
        self.assertEqual(good["pdh"]["active"], [(PID, 0)])
        self.assertEqual(good["dxg"]["execution"], [[PID, 0]])
        self.rejected(points=self.points[1:])
        self.rejected(points=self.points[:-4])
        self.rejected(events=self.events[:-4])
        self.rejected(lost=1)
        self.rejected(drained=0)

    def test_worker_charge_is_replayed_and_cannot_override_timing(self):
        self.job["track_worker_memory"] = True
        self.marks[-3]["job"] = self.write("job.json", self.job)
        self.rejected()  # A new Job cannot omit the charge record.
        self.timing["worker_memory"] = dict(pid=PID, luid=123, physical=0, readings=[
            [16.6, utc(16600), BIRTH, BIRTH, 2, 14000 << 20], [17.05, utc(17050), None, None, 1, None]])
        release = w.release_evidence(self.job, self.timing, self.plan["wddm"])
        self.timing["release"] = release
        self.marks[-3]["smi"] = self.write("smi.json", self.timing)
        self.assertTrue(self.grade()["timing_valid"])
        seq = deepcopy(self.points)
        for row in seq[-7:]:
            row["values"][0][3][0][1][2] += 1
        self.assertIn("foreign engine execution", self.grade(points=seq)["reasons"])
        self.timing["worker_memory"]["readings"][-1][-1] = 512
        self.marks[-3]["smi"] = self.write("smi.json", self.timing)
        self.rejected()  # Recomputing the outer digest cannot validate a forged summary.
        self.timing["release"] = w.release_evidence(self.job, self.timing, self.plan["wddm"])
        self.marks[-3]["smi"] = self.write("smi.json", self.timing)
        self.rejected()

    def test_each_reviewed_engine_and_ambiguous_pid_are_exclusions(self):
        for i, kind in enumerate(ENGINES):
            with self.subTest(kind=kind):
                seq = deepcopy(self.points)
                for s in seq[-7:]:
                    s["values"][0][3][i][1][2] += 1
                self.assertIn("foreign engine execution", self.grade(points=seq)["reasons"])
        seq = deepcopy(self.points)
        seq[-7]["values"][0][1] += 1
        self.rejected(points=seq)
        seq[-7]["values"][0][2] += 1
        self.rejected(points=seq)
        seq[-7]["values"][0][0] = 42
        self.rejected(points=seq)

    def test_late_gpu_range_uses_execution_not_delivery(self):
        events = self.events + [[433, tick(17050), 78, 90, 91, 92],
                                [432, tick(18100), 20, 0, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
                                [0, tick(16900)*100, 92, 0], [0, tick(16800)*100, 92, 1]]
        evidence = self.grade(events=events)
        self.assertIn("foreign scheduler execution", evidence["reasons"])
        self.assertEqual(evidence["dxg"]["clocks"]["reordered"], 1)
        self.assertEqual(evidence["dxg"]["clocks"]["bracketed"], 2)
        events[-1][1] = tick(18400)*100
        self.rejected(events=events)
        self.rejected(events=events[:-1])
        self.rejected(events=self.events[:1]+self.events[2:])
        self.rejected(events=self.events+[[450, tick(17210), 44, 7]])

    def queue_trace(self):
        events = deepcopy(self.events)
        return events[:-4] + [
            [433, tick(16530), 4, 90, 91, 92], [422, tick(16540), 77, 4, 80],
            [450, tick(16600), 80, 2], [451, tick(16900), 80, 2],
            [423, tick(16910), 77, 4, 80], *events[-2:],
            [432, tick(18100), 20, 0, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
            [0, tick(16700)*100, 92, 1], [0, tick(16800)*100, 92, 0],
        ]

    def test_owner_hardware_queue_requires_matching_calibrated_run(self):
        events = self.queue_trace()
        self.rejected(events=events[:-3])
        self.assertTrue(self.grade(events=events)["timing_valid"])
        for column, value in [(2, 33), (3, 1), (4, 1), (5, 0), (8, tick(15000)*100)]:
            altered = deepcopy(events)
            altered[-3][column] = value
            self.rejected(events=altered)
        for entry in events[-2:]:
            entry[1] -= tick(16000)*100
        self.rejected(events=events)

    def test_queue_needs_its_own_context_and_time(self):
        other = self.queue_trace()
        association = next(i for i, row in enumerate(other) if row[0] == 433)
        other[association][2] = 5
        other.insert(association, [30, tick(16525), 5, 3, 0])
        other.insert(-4, [31, tick(16985), 5, 3, 0])
        with self.subTest("same PID and engine, different context"):
            self.rejected(events=other)

        for label, begin, end in [("earlier", 16525, 16550), ("ambiguous", 16625, 16675),
                                  ("zero duration", 16750, 16750)]:
            with self.subTest(label):
                events = self.queue_trace()
                events[-2][1], events[-1][1] = tick(begin)*100, tick(end)*100
                self.rejected(events=events)
        later = self.queue_trace()
        later[-2][1], later[-1][1] = tick(16650)*100, tick(16750)*100
        later[-6:-6] = [[450, tick(16901), 80, 3], [451, tick(16905), 80, 3]]
        with self.subTest("second packet cannot reuse the first run"):
            self.rejected(events=later)

    def test_queue_bounds_require_distinct_unambiguous_runs(self):
        windows = [(200, 260), (100, 180)]  # delivery order can differ
        self.assertTrue(w._covered(windows, [(244, 250), (126, 121)]))
        self.assertFalse(w._covered(windows, [(125, 250)]))
        self.assertFalse(w._covered(windows, [(180, 190), (220, 221)]))
        self.assertFalse(w._covered(windows, [(110, 120), (199, 200)]))
        self.assertFalse(w._covered([(100, 210), (200, 260)], [(110, 120), (220, 230)]))

    def copy_trace(self):
        events = self.queue_trace()
        events[-3][3] = 1
        for row in events:
            if row[0] in (30, 31):
                row[-1] = 1
        points = deepcopy(self.points)
        for point in points:
            for pid, _, _, values in point["values"]:
                if pid == PID:
                    values[1][1][2], values[0][1][2] = values[0][1][2], 0
        return events, points

    def test_delayed_copy_log_keeps_the_original_device_owner(self):
        # Two lifetimes of device 3 on copy node 1. The scheduler log
        # arrives after both retire, with history from the first lifetime.
        events, points = self.copy_trace()
        first = next(i for i, row in enumerate(events) if row[0] == 27)
        history = [
            [27, tick(250), 3, 20, 99], [30, tick(260), 5, 3, 1],
            [433, tick(270), 5, 93, 94, 95],
            [31, tick(800), 5, 3, 1], [28, tick(810), 3, 20, 99],
        ]
        events[first:first] = history
        events[-3][-1] += 2
        events[-2:-2] = [[0, tick(500)*100, 95, 1], [0, tick(600)*100, 95, 0]]
        gate = self.marks[2]
        gate["dxg"]["events"] += len(history)
        gate["prefix"][1:3] = [gate["dxg"]["events"]]*2

        good = self.grade(events=events, points=points)
        self.assertTrue(good["timing_valid"], good)
        self.assertEqual(good["dxg"]["execution"], [[PID, 1]])
        self.assertEqual(good["dxg"]["clocks"]["before"], 2)
        # Same stamps, packet and counters. Only the OS context changes.
        events[-2][2] = events[-1][2] = 95
        bad = self.grade(events=events, points=points)
        self.assertFalse(bad["timing_valid"])
        self.assertIn("foreign scheduler execution", bad["reasons"])
        self.assertIn("hardware execution not time-bound", bad["reasons"])
        self.assertEqual(bad["dxg"]["execution"], [[99, 1]])

    def test_queue_identity_through_retirement(self):
        for label, extra in [
            ("retired queue", [[423, tick(16610), 77, 4, 80], [422, tick(16620), 77, 4, 80]]),
            ("recycled scheduler", [[433, tick(16610), 78, 90, 94, 92]]),
            ("retired context", [[31, tick(16610), 4, 3, 0], [30, tick(16620), 4, 3, 0]]),
            ("sibling queue", [[422, tick(16610), 71, 4, 82], [450, tick(16620), 82, 3],
                               [451, tick(16890), 82, 3], [423, tick(16891), 71, 4, 82]]),
        ]:
            with self.subTest(label):
                events = self.queue_trace()
                events[-7:-7] = extra
                self.rejected(events=events)

    def test_distinguish_open_submissions_from_running_contexts(self):
        submitted = self.queue_trace()
        del submitted[-7]  # no progress fence completion
        self.assertIn("unclosed GPU packets", self.grade(events=submitted)["reasons"])
        running = self.queue_trace()
        running[-3][-1] = 1
        self.assertIn("unclosed scheduler interval", self.grade(events=running[:-1])["reasons"])

    def test_drain_cannot_hide_short_foreign_work(self):
        dma = [[175, tick(17210), 78, 20], [176, tick(17230), 78, 20]]
        queue = [[422, tick(17210), 70, 78, 85], [450, tick(17220), 85, 10],
                 [451, tick(17230), 85, 10], [423, tick(17240), 70, 78, 85]]
        scheduled = [[433, tick(17110), 78, 90, 91, 92],
                     [432, tick(18100), 20, 0, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
                     [0, tick(17500)*100, 92, 1], [0, tick(17750)*100, 92, 0]]
        for extra in (dma, queue, scheduled):
            with self.subTest(kind=extra[0][0]):
                self.rejected(events=self.events + extra)

    def test_copy_engine_requires_both_independent_observations(self):
        events, points = self.copy_trace()
        self.assertTrue(self.grade(events=events, points=points)["timing_valid"])
        with self.subTest("scheduler copy, counter graphics"):
            self.assertIn("owner engine coverage differs", self.grade(events=events)["reasons"])
        with self.subTest("counter copy, scheduler graphics"):
            self.assertIn("owner engine coverage differs", self.grade(events=self.queue_trace(), points=points)["reasons"])

    def test_false_clock_and_vram_evidence(self):
        for change in [dict(q0=1), dict(collected=100), dict(vram=[24000 << 20, 2047 << 20, 21953 << 20]),
                       dict(vram=[24000 << 20, 6000 << 20, 18000 << 20]), dict(values=[])]:
            with self.subTest(change=change):
                seq = list(self.points)
                seq[-7] = dict(seq[-7], **change)
                self.rejected(points=seq)
        seq = deepcopy(self.points)
        seq[5]["values"][0][3][0][1][1] = 9
        self.rejected(points=seq)
        seq = self.points[:5] + self.points[7:]
        self.rejected(points=[dict(s, index=i) for i, s in enumerate(seq)])

    def test_tick_resolution_requires_its_own_clock_bracket(self):
        points = deepcopy(self.points)
        row = points[0]
        row["collected"] -= 1361
        for _, _, _, nodes in row["values"]:
            for _, raw in nodes:
                raw[3] = raw[4] = row["collected"]
        self.rejected(points=points)
        row["pdh_bounds"] = [row["collected"]] * 2
        self.assertTrue(self.grade(points=points)["timing_valid"])
        row["pdh_bounds"][0] += 1
        self.rejected(points=points)

    def test_collection_and_instance_can_straddle_one_observed_tick(self):
        points = deepcopy(self.points)
        row = points[2]
        row["collected"] -= 10000
        row["pdh_bounds"] = [row["collected"], row["collected"] + 10000]
        self.assertTrue(self.grade(points=points)["timing_valid"])
        row["collected"] -= 1
        self.rejected(points=points)

    def test_no_clean_grade_with_missing_or_changed_calibration(self):
        for index in (0, 25, 65, 70):
            points = deepcopy(self.points)
            points[index]["clocks"].pop()
            self.rejected(points=points)
        for column in range(6):
            points = deepcopy(self.points)
            points[65]["clocks"][3][column] += 1000
            self.rejected(points=points)
        markers = deepcopy(self.marks)
        markers[2]["clocks"] = calibrate(16270)
        self.rejected(markers=markers)

    def test_shared_desktop_is_limited_to_one_bound_pair(self):
        plan = dict(diagnostic=w.SHARED, cases=[{} for _ in range(12)])
        plan["cases"][0] = dict(name="dev-layout", tokens=4232, decisions=7)
        plan["cases"][2] = dict(name="dev-blocks", tokens=5048, decisions=16)
        self.assertEqual(w.diagnostic(plan, "dev-blocks"), w.SHARED)
        self.assertEqual(w.diagnostic(dict(plan, diagnostic=w.SHARED_V2), "dev-blocks"), w.SHARED_V2)
        with self.assertRaises(ValueError):
            w.diagnostic(dict(plan, diagnostic="shared-desktop-dev-blocks-v4"), "dev-blocks")
        self.assertEqual(w.SLOTS, (0, 2))
        for phase in ("suite1", "suite2", "suite3", "cancel", "recovery"):
            with self.assertRaises(ValueError):
                w.diagnostic(plan, phase)
        with self.assertRaises(ValueError):
            w.diagnostic(self.plan, "dev-blocks")
        plan["cases"][2]["decisions"] = 32
        with self.assertRaises(ValueError):
            w.diagnostic(plan, "dev-blocks")

    def test_only_new_shared_profile_admits_at_20_gib(self):
        self.assertEqual((lts.GPU_MIN, w.GPU_MIN, w.RESERVE, w.MAX_DROP), (21504, 21504, 2048, 16384))
        for shared, floor in [(None, 21504), (w.SHARED_V2, 21504), (w.SHARED, 20480)]:
            for free in (20479, 20480, 21503, 21504):
                with self.subTest(shared=shared, free=free):
                    self.assertEqual(w.admitted_sample(free, 15, 22 << 30, [], shared), free >= floor)
                    points = self.points[:2]
                    points[0] = dict(points[0], vram=[24000 << 20, free << 20, (24000-free) << 20])
                    report = w.counters(points, ENGINES, w.TICKS, shared=shared)
                    self.assertEqual("low admission memory" in report["reasons"], free < floor)
        with self.assertRaises(ValueError):
            w.admitted_sample(20480, 15, 22 << 30, [], "unknown")

    def test_load_alone_is_diagnostic_only(self):
        sample = (22914, 46, 35461877760, [])
        self.assertTrue(w.admitted_sample(*sample, w.SHARED))
        self.assertTrue(w.admitted_sample(*sample, w.SHARED_V2))
        self.assertFalse(w.admitted_sample(*sample, None))
        for invalid in [(20479, 3, 30 << 30, []), (23000, 3, (22 << 30)-1, []),
                        (23000, 3, 30 << 30, [45]), (23000, 101, 30 << 30, []),
                        (23000, -1, 30 << 30, [])]:
            for shared in (None, w.SHARED_V2, w.SHARED):
                self.assertFalse(w.admitted_sample(*invalid, shared))

    def test_formal_replay_rejects_shared_floor(self):
        admission = json.loads((self.folder / "admission.json").read_bytes())
        admission["samples"][3][1] = 20480
        self.marks[3]["admission"] = self.write("admission.json", admission)
        with self.assertRaisesRegex(ValueError, "original admission"):
            self.grade()

    def test_shared_pair_replays_without_clean_credit(self):
        def line(data):
            return json.dumps(data).encode() + b"\n"

        template = json.loads((self.folder / "reports.jsonl").read_bytes())
        self.folder = self.folder.parent / "dev-blocks"
        self.folder.mkdir()
        wires = [line(dict(prompt=str(i))) for i in range(12)]
        (self.folder.parent / "requests.jsonl").write_bytes(b"".join(wires))
        cases = [dict(wire=w.sha256(raw).hexdigest(), ids=str(i)) for i, raw in enumerate(wires)]
        cases[0].update(name="dev-layout", tokens=4232, decisions=7)
        cases[2].update(name="dev-blocks", tokens=5048, decisions=16)
        self.plan.update(diagnostic=w.SHARED, cases=cases)
        self.plan["wddm"].update(background=["desktop"], system_birth=utc(0))
        for point in self.points:
            point["reviewed"] = [[99, utc(0), "desktop"]]
        owner = dict(phase="dev-blocks", command=self.plan["argv"], output=str(self.folder),
                     plan=self.write("../plan.json", self.plan), owner_pid=8)
        self.marks[0]["binding"] = self.write("owner.json", owner)
        self.timing["before_mib"] = self.marks[2]["before_mib"] = 20480
        self.points[6]["vram"] = [24000 << 20, 20480 << 20, 3520 << 20]
        admission = dict(observation_s=15, driver="pinned", samples=[[s, 20480, 46, 30 << 30, []]
                                                                    for s in range(16)])
        self.marks[3].update(phase=owner["phase"], plan=owner["plan"], admission=self.write("admission.json", admission))
        self.marks[4]["launch"] = self.write("launch.json", dict(owner, members=[MEMBER]))
        self.job.update(owner, traces=[])
        self.marks[5:7] = []
        reports, events = [], []
        for i, slot in enumerate((0, 2)):
            case = cases[slot]
            tokens = [7] * (case["decisions"] - 1)
            reply = line(dict(template, generated_token_ids=tokens, request_index=i,
                              request_context=dict(template["request_context"], request_index=i)))
            reports.append(reply)
            identity = dict(pid=PID, request_index=i, request_sha256=case["wire"])
            events.append(line(dict(identity, event="acknowledged", position_before=0,
                                    prefix_reuse_enabled=False, prompt_ids_sha256=case["ids"])))
            for k, token in enumerate(tokens + [248046]):
                events.append(line(dict(identity, event="decision", decision_index=k,
                                        elapsed_us=50000 + 1000*k, token_id=token)))
            trace = dict(index=i, request_sha256=case["wire"], generation=str(i), decisions=case["decisions"],
                         output_sha256=w.sha256(reply).hexdigest(), ack_ms=10, ttft_ms=50)
            self.job["traces"].append(trace)
            self.marks[-3:-3] = [marker(16600+150*i, "request", index=i, wire=case["wire"], ids=case["ids"]),
                                  marker(16700+150*i, "validated", trace=trace)]
        (self.folder / "reports.jsonl").write_bytes(b"".join(reports))
        (self.folder / "events.jsonl").write_bytes(b"".join(events))
        self.marks[-3].update(job=self.write("job.json", self.job), smi=self.write("smi.json", self.timing))
        self.assertEqual(self.grade()["reasons"], ["shared-desktop diagnostic only"])
        too_low = deepcopy(self.points)
        too_low[6]["vram"][1] -= 1
        too_low[6]["vram"][2] += 1
        with self.assertRaisesRegex(ValueError, "low admission memory"):
            self.grade(points=too_low)
        admission["samples"][4][1] = 20479
        self.marks[3]["admission"] = self.write("admission.json", admission)
        with self.assertRaisesRegex(ValueError, "original admission"):
            self.grade()
        admission["samples"][4][1] = 20480
        self.marks[3]["admission"] = self.write("admission.json", admission)
        self.marks[7]["wire"] = cases[1]["wire"]
        with self.assertRaisesRegex(ValueError, "stale timing request"):
            self.grade()

    def test_active_pair_requires_matching_independent_windows_evidence(self):
        path = "exact-image"
        spec = dict(engines=ENGINES, background=["desktop"], system_birth=utc(0), playwright_pair=path)
        events = dict(execution=[[99, 0]], reasons=["foreign scheduler execution"])
        points = self.points[:62]
        row = dict(path=path, parent_path=path, pid=99, born=utc(0), after=utc(0),
                   parent=11, parent_born=utc(-5), parent_after=utc(-5), image_sha256=w.PLAYWRIGHT_SHA256)
        for p in points:
            p.update(reviewed=[[99, utc(0), path]], pairs=[row])
        points[-1]["values"][0][3][0][1][2] += 1
        grade = w._admission(points, spec, w.TICKS, events, w.SHARED)
        self.assertEqual(grade["reasons"], ["foreign engine execution", "foreign scheduler execution"])
        for bad in ([], [row, row], [dict(row, parent=12)], [dict(row, parent_path="desktop")],
                    [dict(row, parent_after=None)], [dict(row, image_sha256="wrong")],
                    [dict(row, after=utc(1))], [dict(row, pid=11)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                w._admission(points[:-1] + [dict(points[-1], pairs=bad)], spec, w.TICKS, events, w.SHARED)
        with self.assertRaises(ValueError):
            w._admission(points, spec, w.TICKS, events, w.SHARED, {99: (utc(0), 77)})
        with self.assertRaises(ValueError):
            w._admission(points, spec, w.TICKS, events, w.SHARED_V2)

    def test_shared_rendering_keeps_exclusions_and_process_memory_checks(self):
        spec = dict(engines=ENGINES, background=["reviewed"], system_birth=utc(0))
        events = dict(execution=[[99, 0]], reasons=["foreign scheduler execution"])
        points = self.points[:62]
        for p in points:
            p["reviewed"] = [[99, utc(0), "reviewed"]]
        points[-1]["values"][0][3][0][1][2] += 1
        result = w._admission(points, spec, w.TICKS, events, w.SHARED)
        self.assertEqual(result["reasons"], ["foreign engine execution", "foreign scheduler execution"])
        with self.assertRaisesRegex(ValueError, "missed by sampling"):
            w._admission(points, spec, w.TICKS, dict(events, execution=[[95, 2]]), w.SHARED)
        for change in (dict(reviewed=[]), dict(reviewed=[[99, utc(1), "reviewed"]]),
                       dict(reviewed=[[99, utc(0), "other"]]), dict(available=(22 << 30)-1),
                       dict(vram=[24000 << 20, 20479 << 20, 3521 << 20])):
            altered = points[:-1] + [dict(points[-1], **change)]
            with self.assertRaises(ValueError):
                w._admission(altered, spec, w.TICKS, events, w.SHARED)
        spec["instances"] = [dict(pid=99, born=utc(0), path="reviewed")]
        self.assertEqual(w._admission(points, spec, w.TICKS, events, w.SHARED), result)
        spec["instances"][0]["born"] += 1
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            w._admission(points, spec, w.TICKS, events, w.SHARED)

    def test_stale_bindings_original_guard_and_cleanup(self):
        for i, change in [(0, dict(gpu="different")), (0, dict(luid=234)), (0, dict(binding="old")),
                          (1, dict(pid=72)), (2, dict(nonce="old")), (3, dict(plan="old")),
                          (4, dict(born=100)), (5, dict(wire="stale")), (6, dict(trace={})),
                          (7, dict(job="other")), (9, dict(exit=1))]:
            with self.subTest(change=change):
                marks = deepcopy(self.marks)
                marks[i].update(change)
                self.rejected(markers=marks)
        for i in (2, 3, 5, 6, 7, 8):
            self.rejected(markers=self.marks[:i]+self.marks[i+1:])
        self.job["cleanup"]["active_after_wait"] = [PID]
        self.marks[7]["job"] = self.write("job.json", self.job)
        self.rejected()
        self.job["cleanup"]["active_after_wait"] = []
        self.marks[7]["job"] = self.write("job.json", self.job)
        self.timing["timing_valid"] = False
        self.marks[7]["smi"] = self.write("smi.json", self.timing)
        self.assertIn("original timing guard refused", self.grade()["reasons"])

    def test_bound_bytes_and_preflight_cannot_be_replaced(self):
        for change in (dict(prefix=[]), dict(dxg={}), dict(prefix=[tick(16280), 8, 8, 0, 1, 0, 0])):
            with self.subTest(change=change):
                marks = deepcopy(self.marks)
                marks[2].update(change)
                self.rejected(markers=marks)
        points = deepcopy(self.points)
        points[21]["available"] = (22 << 30) - 1
        self.rejected(points=points)
        for name in ("../requests.jsonl", "reports.jsonl", "events.jsonl", "admission.json"):
            with self.subTest(name=name):
                path = self.folder / name
                original = path.read_bytes()
                self.write(name, {"unrelated": True})
                self.rejected()
                path.write_bytes(original)
        self.assertTrue(self.grade()["timing_valid"])

    def test_missing_witness_cannot_start_a_suite(self):
        with self.assertRaisesRegex(ValueError, "manifest"):
            w.recorder(self.folder, {})
        mock = SimpleNamespace(directory=self.folder,
                               query=SimpleNamespace(luid=123, physical=0, counter_type=w.TIMER))
        with self.assertRaisesRegex(ValueError, "wrong WDDM admission"):
            w.before_launch(mock, self.plan, 21503)

    def test_shared_live_check_uses_the_pinned_version(self):
        cases = [{} for _ in range(12)]
        cases[0] = dict(name="dev-layout", tokens=4232, decisions=7)
        cases[2] = dict(name="dev-blocks", tokens=5048, decisions=16)
        rec = SimpleNamespace(directory=self.folder.parent / "dev-blocks", count=0,
                              query=SimpleNamespace(luid=123, physical=0, counter_type=w.TIMER))
        for version, floor in ((w.SHARED_V2, 21504), (w.SHARED, 20480)):
            plan = dict(self.plan, diagnostic=version, cases=cases)
            with patch.object(rec, "prime", create=True, side_effect=RuntimeError("prime")) as prime:
                with self.assertRaisesRegex(ValueError, "wrong WDDM admission"):
                    w.before_launch(rec, plan, floor - 1)
                prime.assert_not_called()
                with self.assertRaisesRegex(RuntimeError, "prime"):
                    w.before_launch(rec, plan, floor)
                prime.assert_called_once_with(1)

    def test_shared_prefix_preserves_line_and_checkpoint_boundaries(self):
        path = self.folder / "dxg.jsonl"
        header = b'["start","trial"]\r\n'
        packet = b"[0,111,123,1]\r\n"
        path.write_bytes(header + packet * 2048 + b"[1,2]\n[unfinished")
        self.assertEqual(list(w._shared_prefix(path, 2049)),
                         [["start", "trial"]] + [[0, 111, 123, 1]] * 2048 + [[1, 2]])
        for bad in (b"", b"[1]", b"[1,\n2]\n", b"[1],[2]\n", b"[1,]\n", b"[true]\n",
                    b"[[1]]\n", b"[1.2]\n", b"\n"):
            path.write_bytes(header + packet * 2048 + bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(w._shared_prefix(path, 2049))

    def test_shared_preflight_keeps_half_second_deadline(self):
        cases = [{} for _ in range(12)]
        cases[0] = dict(name="dev-layout", tokens=4232, decisions=7)
        cases[2] = dict(name="dev-blocks", tokens=5048, decisions=16)
        plan = dict(self.plan, diagnostic=w.SHARED, cases=cases)
        plan["wddm"].update(background=["desktop"], system_birth=utc(0))
        for point in self.points[:62]:
            point["reviewed"] = [[99, utc(0), "desktop"]]
        directory = self.folder.parent / "dev-blocks"
        directory.mkdir()
        for name, rows in (("counters", self.marks[:2]), ("dxg", self.events[:9])):
            (directory / (name + ".jsonl")).write_bytes(
                b"".join(json.dumps(row, separators=(",", ":")).encode() + b"\n" for row in rows))
        header, ready, gate = self.marks[:3]
        query = SimpleNamespace(luid=123, physical=0, counter_type=w.TIMER,
                                calibration=SimpleNamespace(read=lambda _: gate["clocks"]))
        rec = SimpleNamespace(directory=directory, query=query, nonce=header["nonce"], binding=header["binding"],
                              cv=nullcontext(), samples=self.points[:62], count=62, hz=w.TICKS, errors=[],
                              child=SimpleNamespace(pid=ready["pid"], poll=lambda: None), prime=lambda _: None,
                              checkpoint=lambda: gate["prefix"], mark=lambda *a, **kw: None)
        deadline = rec.samples[-1]["q0"] + w.TICKS // 2
        with patch.object(w, "clock", side_effect=[tick(16290)] * 3 + [deadline]):
            w.before_launch(rec, plan, 20480)
        with patch.object(w, "clock", side_effect=[tick(16290)] * 3 + [deadline + 1]):
            with self.assertRaisesRegex(ValueError, "stale WDDM admission"):
                w.before_launch(rec, plan, 20480)

    def test_no_polling_for_a_better_window(self):
        self.plan["desktop"] = []
        reading = Mock(return_value=(22000, {999999999}))
        sampler = SimpleNamespace(binding={}, info=lambda: ("pinned", 0), sample=reading)
        with patch.object(subprocess, "Popen", side_effect=AssertionError("unexpected process")):
            with self.assertRaisesRegex(RuntimeError, "admission"):
                lts.admit(self.plan, self.folder, sampler)
        reading.assert_called_once()
        refusal = json.loads((self.folder / "admission-processes.json").read_bytes())
        self.assertEqual(refusal["processes"][0]["pid"], 999999999)
        self.assertFalse(refusal["processes"][0]["stable"])

    def test_scoring_binds_sampler_to_the_recorder(self):
        path = str(self.folder / "nvml.dll")
        self.plan["wddm"]["nvml"] = path
        self.plan["pins"][path] = "a" * 64
        pin = self.write("../plan.json", self.plan)
        self.job["plan"] = self.marks[3]["plan"] = pin
        self.marks[-3]["job"] = self.write("job.json", self.job)
        for name, mark, key in (("owner.json", 0, "binding"), ("launch.json", 4, "launch")):
            row = json.loads((self.folder / name).read_bytes())
            self.marks[mark][key] = self.write(name, dict(row, plan=pin))
        row = json.loads((self.folder / "admission.json").read_bytes())
        actual = sensor.sampler_binding(self.plan, 8, utc(0))
        self.marks[3]["admission"] = self.write("admission.json", dict(row, sampler=actual))
        self.rejected()
        self.timing["sampler"] = actual
        self.marks[-3]["smi"] = self.write("smi.json", self.timing)
        self.assertEqual(self.grade()["reasons"], ["missing independent worker compute or copy execution"])

        # Add one genuine copy node delimited by independently sampled anchors.
        events = self.events[:-2] + [
            [30, tick(16540), 5, 3, 1], [433, tick(16550), 5, 90, 91, 92],
            [422, tick(16560), 77, 5, 80], [450, tick(16570), 80, 2],
            [451, tick(16950), 80, 2], [423, tick(16960), 77, 5, 80],
            [31, tick(16970), 5, 3, 1], *self.events[-2:],
            [432, tick(18100), 20, 1, 0, tick(300), tick(300)*100, tick(400), tick(400)*100, 2],
            [0, tick(16600)*100, 92, 1], [0, tick(16900)*100, 92, 0],
        ]
        points = deepcopy(self.points)
        points[63]["values"][-1][3][1][1][2] = 1
        points.extend([sample(16600), sample(16900)])
        points[-1]["values"][-1][3][1][1][2] = 1
        points.sort(key=lambda row: row["q0"])
        for i, point in enumerate(points):
            point["index"] = i
        self.marks[-1]["count"] = len(points)
        result = self.grade(events=events, points=points)
        self.assertTrue(result["timing_valid"], result)
        self.rejected(events=events[:-3], points=points)
        inactive = deepcopy(points)
        for point in inactive:
            point["values"][-1][3][1][1][2] = 0
        self.rejected(events=events, points=inactive)
        for key in ("pid", "born", "gpu", "image", "driver", "sha256", "provider"):
            stale = dict(actual, **{key: "changed"})
            self.marks[3]["admission"] = self.write("admission.json", dict(row, sampler=stale))
            self.timing["sampler"] = stale
            self.marks[-3]["smi"] = self.write("smi.json", self.timing)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "sampler"):
                self.grade(events=events, points=points)

    def test_worker_scheduler_cannot_cover_the_wrong_or_overlapping_queue(self):
        parent = dict(node=1, lifetime=17, created=5, retired=90, packets=[[1, 10, 40], [2, 55, 85]])
        runs = [dict(node=1, lifetime=17, start_qpc=[15, 19], end_qpc=[30, 32]),
                dict(node=1, lifetime=17, start_qpc=[59, 61], end_qpc=[68, 70])]
        self.assertTrue(w._copy_coverage(ENGINES, {0, 1}, [parent], runs))
        for bad in ([], runs[:1], [*runs, runs[0]], [runs[0], dict(runs[1], lifetime=18)],
                    [dict(runs[0], start_qpc=[9, 12]), runs[1]], [runs[0], dict(runs[1], end_qpc=[60, 70])]):
            self.assertFalse(w._copy_coverage(ENGINES, {0, 1}, [parent], bad))
        for missing in ({0}, {1}):
            self.assertFalse(w._copy_coverage(ENGINES, missing, [parent], runs))
        for queue in (dict(parent, retired=None), dict(parent, packets=[[1, 10, 62], [2, 55, 85]])):
            self.assertFalse(w._copy_coverage(ENGINES, {0, 1}, [queue], runs))

    @unittest.skipUnless(os.name == "nt", "Windows Job Objects required")
    def test_live_job_released_before_dispatch_on_observer_error(self):
        from test_single_worker import RUNNER

        phase = self.folder.parent / "refusal"
        phase.mkdir()
        worker = lts.NativeWorker(lts.job_runner(RUNNER), uuid.uuid4().hex, phase)
        plan = dict(exe=sys.executable, exe_sha256=w.digest(sys.executable))
        job = dict(phase="suite1", command=[sys.executable], env={}, plan="fixture")
        mock = SimpleNamespace(nonce="fixture")
        with patch.object(lts, "admit", return_value=(23000, {})), \
                patch.object(worker.runner, "query_available_physical_memory", return_value=(0, 30 << 30)), \
                patch.object(w, "before_launch", side_effect=ValueError("foreign engine execution")), \
                patch.object(worker, "launch") as launch:
            with self.assertRaisesRegex(ValueError, "foreign engine execution"):
                lts.launch_job(plan, job, worker, [], False, mock, None)
        launch.assert_not_called()
        self.assertIsNone(worker.job)
        self.assertIsNone(worker.process)
        self.assertEqual(worker.events, ["claimed", "released"])
        self.assertTrue((phase / "wddm-refused.json").is_file())
        self.assertFalse((phase / "launch.json").exists())

    def test_cancel_result_uses_own_job_exit_code(self):
        parent = self.folder.parent
        (parent / "cancel").mkdir()
        plan = dict(exe=sys.executable, exe_sha256=w.digest(sys.executable))
        pin = self.write("../plan.json", plan)
        worker = SimpleNamespace(directory=parent / "cancel", job=None, memory_bytes=20 << 30, index=0, cancelled=True,
                                 cleanup=self.job["cleanup"] | dict(forced=True, exit_code=124),
                                 runner=SimpleNamespace(JOB_TIMEOUT_EXIT_CODE=124),
                                 events=["busy_rejected", "late_delivery_rejected"])
        with patch.object(lts, "checked_inputs", return_value=[]), patch("builtins.print"):
            lts.finish_phase(parent, plan, pin, "cancel", None, worker, self.job, [], [], self.timing)
        self.assertTrue(json.loads((parent / "cancel/result.json").read_bytes())["functional"])
