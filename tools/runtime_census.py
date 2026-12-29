#!/usr/bin/env python3
"""Inventory and coverage census for CUDA Runtime API (cuda_runtime_api.h) and Driver API (cuda.h).

Usage:
    python3 tools/runtime_census.py [--cuda-include /usr/local/cuda-13.5/include] [--root .] [--json OUT]

Counts every CUDARTAPI entry point in cuda_runtime_api.h and every canonical CUDAAPI entry point
in cuda.h against the emulator's headers in emu/include/. Nothing is excluded from the denominator.
"""
import argparse
import json
import pathlib
import re
import sys
from collections import defaultdict


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return text


def parse_runtime_header(path):
    if not path.is_file():
        return [], set()
    txt = strip_comments(path.read_text(errors="replace"))
    decls = re.findall(r"\bCUDARTAPI\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", txt)
    return decls, set(decls)


def parse_driver_header(path):
    if not path.is_file():
        return [], set(), set()
    txt = strip_comments(path.read_text(errors="replace"))
    decls = re.findall(r"\bCUDAAPI\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", txt)
    macros = re.findall(r"^\s*#\s*define\s+(cu[A-Za-z0-9_]+)\s+(?:__CUDA_API_PT(?:SZ|DS)\()?((?:cu)[A-Za-z0-9_]+)\)?", txt, flags=re.M)
    canon = {re.sub(r"(_v\d+)?(_ptsz|_ptds)?$", "", n) for n in decls} | {a for a, _ in macros}
    return decls, set(decls), canon


def classify_runtime(name):
    if name in ("cudaGetLastError", "cudaPeekAtLastError"):
        return ("Lane 13", "Error Query")
    if name.startswith("cudaGetError"):
        return ("Lane 6", "Error Strings")
    if name in (
        "cudaLaunchKernel",
        "cudaLaunchKernelExC",
        "cudaLaunchCooperativeKernel",
        "cudaLaunchCooperativeKernelMultiDevice",
        "cudaConfigureCall",
        "cudaSetupArgument",
        "cudaLaunch",
        "cudaFuncGetAttributes",
        "cudaFuncSetAttribute",
        "cudaFuncSetCacheConfig",
        "cudaFuncSetSharedMemConfig",
        "cudaFuncGetName",
        "cudaFuncGetParamInfo",
        "cudaFuncGetParamCount",
        "cudaSetDoubleForDevice",
        "cudaSetDoubleForHost",
        "cudaGetFuncBySymbol",
    ) or name.startswith("cudaOccupancy"):
        return ("Lane 13", "Launch, Function Attributes & Occupancy")
    if name in ("cudaGetDeviceProperties", "cudaGetDeviceProperties_v2", "cudaDeviceGetAttribute"):
        return ("Lane 13", "Device Properties & Attributes")
    if name.startswith("cudaGraph") or name.startswith("cudaUserObject"):
        return ("Lane 6 (Ext)", "CUDA Graphs")
    if any(k in name for k in ("Texture", "Tex", "Surface", "Surf", "ChannelDesc", "MipmappedArray")) or (
        "Array" in name and not name.startswith("cudaGraph")
    ):
        return ("Lanes 8/9", "Texture, Surface & Arrays")
    if "Stream" in name or name in ("cudaLaunchHostFunc", "cudaLaunchHostFunc_v2", "cudaCtxResetPersistingL2Cache"):
        return ("Lane 6", "Streams & Host Callbacks")
    if "Event" in name:
        return ("Lane 6", "Events")
    if any(
        k in name
        for k in (
            "Malloc",
            "Free",
            "Memcpy",
            "Memset",
            "MemGetInfo",
            "MemPrefetch",
            "MemAdvise",
            "MemRange",
            "MemDiscard",
            "MemGetLocation",
            "HostAlloc",
            "HostGet",
            "HostRegister",
            "HostUnregister",
            "PointerGet",
            "MemPool",
            "Symbol",
        )
    ):
        return ("Lane 6", "Memory Allocation, Copies & Queries")
    if any(k in name for k in ("External", "Ipc", "Peer", "GreenCtx", "Library", "Profiler", "DevResource", "DevSmResource", "ExecutionCtx", "Logs")):
        if name == "cudaDeviceCanAccessPeer":
            return ("Lane 6", "Device & Version Management")
        return ("Lane 6 (Ext)", "IPC, Peer, External, GreenCtx, Library & Logs")
    if "Device" in name or name in (
        "cudaRuntimeGetVersion",
        "cudaDriverGetVersion",
        "cudaGetDriverEntryPoint",
        "cudaGetDriverEntryPointByVersion",
        "cudaGetExportTable",
        "cudaChooseDevice",
        "cudaSetValidDevices",
        "cudaKernelSetAttributeForDevice",
    ):
        return ("Lane 6", "Device & Version Management")
    return ("Lane 6 (Ext)", "Other Runtime")


def classify_driver(name):
    if name in ("cuGetErrorName", "cuGetErrorString"):
        return ("Lane 6", "Driver Errors")
    if name in ("cuInit", "cuDriverGetVersion", "cuGetProcAddress", "cuGetExportTable"):
        return ("Lane 6", "Driver Init & Version")
    if name.startswith("cuDevice"):
        return ("Lane 6", "Driver Devices, Attributes & Primary Context")
    if name.startswith("cuCtx"):
        return ("Lane 6", "Driver Contexts")
    if name.startswith("cuStream") or name in ("cuLaunchHostFunc", "cuThreadExchangeStreamCaptureMode"):
        return ("Lane 6", "Driver Streams & Host Callbacks")
    if name.startswith("cuEvent"):
        return ("Lane 6", "Driver Events")
    if name.startswith("cuMem") or name.startswith("cuPointer") or name.startswith("cuMulticast") or name.startswith("cuFabric"):
        return ("Lane 6", "Driver Memory, Copies & Pointers")
    if name.startswith("cuGraph") or name.startswith("cuUserObject"):
        return ("Lane 6 (Ext)", "Driver Graphs")
    if any(name.startswith(p) for p in ("cuModule", "cuLibrary", "cuLink", "cuKernel", "cuFunc", "cuLaunch", "cuOccupancy", "cuParam")):
        return ("Lane 13 / Ext", "Driver Modules, Kernels, Launch & Occupancy")
    if any(name.startswith(p) for p in ("cuArray", "cuMipmappedArray", "cuTex", "cuSurf")):
        return ("Lanes 8/9", "Driver Texture, Surface & Arrays")
    return ("Lane 6 (Ext)", "Driver IPC, External, GreenCtx, TensorMap & Diag")


def build_report(cuda_inc, root):
    rt_decls, rt_ref = parse_runtime_header(cuda_inc / "cuda_runtime_api.h")
    drv_decls, drv_ref_raw, drv_ref_canon = parse_driver_header(cuda_inc / "cuda.h")

    emu_inc = root / "emu" / "include"
    emu_rt_decls, emu_rt = parse_runtime_header(emu_inc / "cuda_runtime_api.h")
    emu_drv_decls, emu_drv_raw, emu_drv_canon = parse_driver_header(emu_inc / "cuda.h")

    rt_present = rt_ref & emu_rt
    drv_present = drv_ref_canon & emu_drv_canon

    rt_extra = sorted(emu_rt - rt_ref)
    drv_extra = sorted(emu_drv_canon - drv_ref_canon)

    def summarize(ref_set, emu_set, classifier):
        buckets = defaultdict(lambda: {"total": 0, "present": 0, "names_present": [], "names_absent": []})
        for n in sorted(ref_set):
            lane, family = classifier(n)
            key = f"{lane} | {family}"
            b = buckets[key]
            b["total"] += 1
            if n in emu_set:
                b["present"] += 1
                b["names_present"].append(n)
            else:
                b["names_absent"].append(n)
        return dict(sorted(buckets.items()))

    return {
        "cuda_include": str(cuda_inc),
        "runtime_api": {
            "raw_declarations": len(rt_decls),
            "denominator_unique": len(rt_ref),
            "present_unique": len(rt_present),
            "emu_declarations": len(emu_rt_decls),
            "extra_not_in_toolkit": rt_extra,
            "by_family": summarize(rt_ref, rt_present, classify_runtime),
        },
        "driver_api": {
            "raw_declarations": len(drv_decls),
            "raw_unique_symbols": len(drv_ref_raw),
            "denominator_canonical": len(drv_ref_canon),
            "present_canonical": len(drv_present),
            "emu_raw_unique_symbols": len(emu_drv_raw),
            "extra_not_in_toolkit": drv_extra,
            "by_family": summarize(drv_ref_canon, drv_present, classify_driver),
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cuda-include", type=pathlib.Path, default=pathlib.Path("/usr/local/cuda-13.5/include"))
    p.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent)
    p.add_argument("--json", type=pathlib.Path)
    args = p.parse_args(argv)

    rep = build_report(args.cuda_include, args.root)
    if args.json:
        args.json.write_text(json.dumps(rep, indent=2) + "\n")

    rt = rep["runtime_api"]
    drv = rep["driver_api"]
    print(f"CUDA Runtime API (cuda_runtime_api.h): {rt['present_unique']}/{rt['denominator_unique']} unique names present ({rt['raw_declarations']} toolkit decls)")
    for k, v in rt["by_family"].items():
        print(f"  {k:55s} {v['present']:3d}/{v['total']:3d}")
    if rt["extra_not_in_toolkit"]:
        print(f"  WARNING extra runtime names not in toolkit: {rt['extra_not_in_toolkit']}")

    print(f"\nCUDA Driver API (cuda.h): {drv['present_canonical']}/{drv['denominator_canonical']} canonical names present ({drv['raw_unique_symbols']} unique symbols, {drv['raw_declarations']} toolkit decls)")
    for k, v in drv["by_family"].items():
        print(f"  {k:55s} {v['present']:3d}/{v['total']:3d}")
    if drv["extra_not_in_toolkit"]:
        print(f"  WARNING extra driver names not in toolkit: {drv['extra_not_in_toolkit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
