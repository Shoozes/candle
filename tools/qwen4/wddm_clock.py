"""Bind delayed hardware scheduler timestamps to independently sampled QPC intervals."""
from bisect import bisect_left
import ctypes as c
from struct import Struct
from threading import Lock

from intake import require


# d3dkmdt.h packs D3DKMT_QUERYCLOCKCALIBRATION at one-byte alignment.
_QUERY = Struct("<IIIQQQI")


def _check(status):
    if status:
        raise OSError(f"WDDM clock query failed {status & 0xffffffff:#x}")


class Calibration:
    """Read each physical node directly. No D3D device or command queue."""

    def __init__(self, luid, physical, qpc):
        self.api = c.WinDLL("gdi32.dll", winmode=0x800)
        self.physical, self.qpc = physical, qpc
        self.lock = Lock()
        args = (c.c_uint32 * 3)(luid & 0xffffffff, luid >> 32, 0)
        _check(self.api.D3DKMTOpenAdapterFromLuid(c.byref(args)))
        self.handle = c.c_uint32(args[2])

    def close(self):
        _check(self.api.D3DKMTCloseAdapter(c.byref(self.handle)))

    def read(self, count):
        rows = []
        with self.lock:
            buf = c.create_string_buffer(_QUERY.size)
            for node in range(count):
                _QUERY.pack_into(buf, 0, self.handle.value, node, self.physical, 0, 0, 0, 0)
                lo = self.qpc()
                _check(self.api.D3DKMTQueryClockCalibration(c.byref(buf)))
                hi = self.qpc()
                handle, idx, physical, hz, gpu, cpu, flags = _QUERY.unpack(buf)
                require((handle, idx, physical) == (self.handle.value, node, self.physical)
                        and not flags, "unverified WDDM clock domain")
                rows.append([node, lo, cpu, gpu, hz, hi])
        return rows


class ClockSeries:
    """Conservative intervals in integer ticks. No extrapolation from ETW sync pairs."""

    def __init__(self, nodes, qpc_hz):
        require(type(qpc_hz) is int and qpc_hz > 0 and nodes > 0, "invalid clock dimensions")
        self.qpc_hz = qpc_hz
        self.nodes = [[] for _ in range(nodes)]
        self.max_gap = 0

    def add(self, rows, start, stop):
        require(len(rows) == len(self.nodes), "missing engine calibration")
        for node, row in enumerate(rows):
            idx, lo, cpu, gpu, hz, hi = row
            require(all(type(t) is int for t in row) and node == idx and gpu > 0 and hz > 0
                    and 0 < start <= lo <= cpu <= hi <= stop, "unbound engine calibration")
            start = hi
            points = self.nodes[node]
            if points:
                previous, left, right, freq = points[-1]
                gap = hi - left
                require(right < lo and previous < gpu and freq == hz and 2 * gap <= self.qpc_hz,
                        "scheduler clock gap, reset or frequency change")
                # Each hardware read happened inside its own call. Include
                # quantization of both clocks, never fit a tolerance to the run.
                elapsed = (gpu - previous) * self.qpc_hz
                rounding = self.qpc_hz + hz
                require((lo - right)*hz - rounding <= elapsed <= gap*hz + rounding,
                        "scheduler clock discontinuity")
                self.max_gap = max(self.max_gap, gap)
            points.append((gpu, lo, hi, hz))

    def coverage(self, start, stop):
        require(0 < start < stop and all(len(p) >= 2 and p[0][2] <= start
                and p[-1][1] >= stop for p in self.nodes), "missing scheduler clock bookends")
        return dict(anchors=len(self.nodes)*len(self.nodes[0]),
                    max_gap_ticks=self.max_gap, qpc_hz=self.qpc_hz)

    def bounds(self, node, stamp):
        """An entry outside the sampled epoch is only ordered relative to the nearest edge."""
        require(0 <= node < len(self.nodes) and stamp > 0, "unknown clock or timestamp")
        points = self.nodes[node]
        i = bisect_left(points, (stamp,))
        if i == len(points):
            return points[-1][1], None
        if points[i][0] == stamp:
            return points[i][1], points[i][2]
        return (points[i-1][1] if i else 0), points[i][2]

    def check_pair(self, node, cpu0, gpu0, cpu1, gpu1, when):
        require(0 < cpu0 < cpu1 <= when and 0 < gpu0 < gpu1, "invalid ETW clock pair")
        for cpu, gpu in ((cpu0, gpu0), (cpu1, gpu1)):
            lo, hi = self.bounds(node, gpu)
            require(lo <= cpu and (hi is None or cpu <= hi), "ETW clock domain mismatch")
