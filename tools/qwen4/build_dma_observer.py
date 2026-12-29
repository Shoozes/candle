"""Build a separately pinned Windows diagnostic. Never start an observer.

The standard observer is itself a pinned input to retained captures. Apply
the hooks to a private translation unit and link that one object twice.
Only the inert link is eligible for the offline tests.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent
PRIMARY = "9b34a34b634efe05c75d7aaa5a8716b86fea83eb3a9d66915e8bbfcded4af2c9"
SOURCES = ("wddm_trace.cpp", "dma_packet.h", "dma_observer.h", "build_dma_observer.py",
           "test_dma_observer.cpp")
EVENTS = (27, 28, 29, 30, 31, 32, 110, 175, 176, 177, 178, 179, 180, 185, 250, 262, 263,
          422, 423, 424, 431, 432, 433, 450, 451, 452)
ETW = ("StartTraceW", "OpenTraceW", "EnableTraceEx2", "ProcessTrace", "ControlTraceW", "CloseTrace")
INPUTS = ETW + ("QueryPerformanceCounter", "GetSystemTimePreciseAsFileTime", "GetCurrentProcessId")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extended(primary):
    # Only accept the reviewed source, allowing Git's checkout line endings.
    text = primary.replace(b"\r\n", b"\n")
    if hashlib.sha256(text).hexdigest() != PRIMARY:
        raise ValueError("unreviewed primary trace source")
    src = text.decode()

    def replace(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError("unexpected observer hook " + old)
        src = src.replace(old, new)

    replace("namespace {", '#include "dma_observer.h"\n#include "trace_api.h"\n\nnamespace {')
    replace("constexpr auto keywords = 0x4000843ULL;",
            "constexpr auto keywords = 0x4004843ULL;\ncandle::DmaObserver sidecars;")
    replace("    ++events;", """    try {
        if ((head.Flags & EVENT_HEADER_FLAG_32_BIT_HEADER) || !p.bytes || qpc <= 0)
            throw 1;
        if (sidecars.collect(events, id, version, qpc, p))
            return;
    } catch (...) {
        ++lost;
        return;
    }
    ++events;""")
    replace("    Properties storage = {};", """    if (!sidecars.open(argv[1], GetCurrentProcessId(), tick(), keywords))
        return 8;
    Properties storage = {};""")
    replace("    fflush(stdout);\n    TRACEHANDLE", """    if (fflush(stdout) || ferror(stdout))
        return 8;
    TRACEHANDLE""")
    start, end = src.index("        USHORT events[17]"), src.index("    EVENT_FILTER_DESCRIPTOR desc")
    replace(src[start:end], "        USHORT events[%d];\n    };\n    Filter ids = {TRUE, 0, %d, {%s}};\n"
            % (len(EVENTS), len(EVENTS), ", ".join(map(str, EVENTS))))
    replace("if (status || fflush(stdout) || ferror(stdout))",
            """if (status || lost || p.EventsLost || p.LogBuffersLost || p.RealTimeBuffersLost ||
                        !sidecars.checkpoint() || fflush(stdout) || ferror(stdout))""")
    replace("    auto flush = ControlTraceW", """    const auto beforeFlush = p;
    auto flush = ControlTraceW""")
    replace("    auto stop = ControlTraceW", """    const auto beforeStop = p;
    auto stop = ControlTraceW""")
    replace("    thread.join();", """    thread.join();
    sidecars.preserve(p, beforeFlush);
    sidecars.preserve(p, beforeStop);""")
    replace("    bool ok = finished", """    const bool sealed = sidecars.finish(tick(), events, records,
        lost + p.EventsLost + p.LogBuffersLost + p.RealTimeBuffersLost);
    bool ok = sealed && p.BuffersWritten && finished""")
    # Link the dependencies, never change the callback, filter or controller
    # between the live and inert objects. The native pipe remains real.
    return re.sub(r"\b(" + "|".join(INPUTS) + r")\(", r"inputs.\1(", src)


def build(output):
    if os.name != "nt" or any(os.environ.get(v) for v in ("CL", "_CL_", "LINK", "_LINK_")):
        raise ValueError("use a clean x64 MSVC developer shell")
    paths = {}
    for name in ("cl.exe", "link.exe", "dumpbin.exe"):
        path = shutil.which(name)
        if not path:
            raise FileNotFoundError(f"{name} missing from the x64 developer shell")
        paths[name] = Path(path).resolve(strict=True)
    tools = {name: digest(path) for name, path in paths.items()}
    sources = {name: (ROOT / name).read_bytes() for name in SOURCES}
    code = extended(sources["wddm_trace.cpp"])
    out = output.resolve()
    if out.exists():
        raise FileExistsError(out)
    commands = []

    def invoke(*args):
        commands.append(list(args))
        return subprocess.run([paths[args[0]], *args[1:]], cwd=tmp, capture_output=True, timeout=90, check=True).stdout

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        api = '#pragma once\n#include <windows.h>\n#include <evntrace.h>\nstruct TraceApi {\n'
        api += "".join(f"    decltype(&::{name}) {name};\n" for name in INPUTS)
        api += "};\nextern const TraceApi inputs;\n"
        windows = '#include "trace_api.h"\nconst TraceApi inputs{' + ", ".join(INPUTS) + '};\n'
        generated = {"trace_api.h": api, "windows.cpp": windows, "observer.cpp": code}
        for name, content in generated.items():
            (work / name).write_bytes(content.encode())
        for name in ("dma_packet.h", "dma_observer.h", "test_dma_observer.cpp"):
            (work / name).write_bytes(sources[name])

        dependencies = set()
        flags = ("/nologo", "/std:c++17", "/EHsc", "/MT", "/O2", "/W4", "/WX", "/utf-8")
        for name in ("observer", "windows", "test_dma_observer"):
            dep = name + ".json"
            invoke("cl.exe", *flags, "/c", "/sourceDependencies", dep, name + ".cpp")
            includes = json.loads((work / dep).read_bytes())["Data"]["Includes"]
            dependencies.update(Path(p) for p in includes if Path(p).parent != work)
        common = digest(work / "observer.obj")
        binaries = {}
        for name, backend in (("dma_observer", "windows"), ("inert", "test_dma_observer")):
            exe = name + ".exe"
            libs = ("advapi32.lib",) if name == "dma_observer" else ()
            if digest(work / "observer.obj") != common:
                raise ValueError("observer object changed between links")
            invoke("link.exe", "/nologo", "/WX", "/incremental:no", "/out:" + exe,
                   "observer.obj", backend + ".obj", *libs)
            imports = invoke("dumpbin.exe", "/nologo", "/imports", exe).decode(errors="replace").replace("\r\n", "\n")
            found = [func for func in ETW if re.search(r"\s" + func + r"$", imports, re.M)]
            extra = re.findall(r"nvcuda|cupti|nvml|d3d12|dxgi|LoadLibrary[AW]", imports, re.I)
            if found != (list(ETW) if libs else []) or extra:
                raise ValueError(f"unexpected observer imports {exe}: {found}, {extra}")
            binaries[exe] = dict(sha256=digest(work / exe), trace_imports=found,
                                 imports_sha256=hashlib.sha256(imports.encode()).hexdigest())
        proof = dict(schema="candle.qwen4.dma-observer.v1",
                     sources={k: hashlib.sha256(v).hexdigest() for k, v in sources.items()},
                     generated={name: digest(work / name) for name in generated}, common_object=common,
                     tools=tools, sdk=os.environ.get("WindowsSDKVersion"), msvc=os.environ.get("VCToolsInstallDir"),
                     headers_sha256=hashlib.sha256("".join(sorted(map(digest, dependencies))).encode()).hexdigest(),
                     commands=commands, binaries=binaries, filter_ids=EVENTS, keywords=0x4004843,
                     capture_authorized=False, timing_valid=False)
        if any(digest(ROOT / name) != value for name, value in proof["sources"].items()):
            raise ValueError("source changed during build")
        if any(digest(paths[name]) != value for name, value in tools.items()):
            raise ValueError("toolchain changed during build")
        out.mkdir()
        for name in binaries:
            shutil.copyfile(work / name, out / name)
            if digest(out / name) != binaries[name]["sha256"]:
                raise ValueError("changed output " + name)
        with (out / "build.json").open("x", encoding="utf-8") as f:
            json.dump(proof, f, indent=2)
            f.write("\n")
        return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the two links and build receipt")
    try:
        print(json.dumps(build(parser.parse_args().output)["binaries"]))
    except subprocess.CalledProcessError as error:
        print((error.stdout + error.stderr).decode(errors="replace"))
        raise
