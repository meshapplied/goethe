#!/usr/bin/env python3
"""Fake nvidia-smi for test harnesses without a real GPU: one GPU, plenty of
free memory, no compute processes. Not for production use."""
import sys

FREE_MB = 80000
TOTAL_MB = 81920
USED_MB = TOTAL_MB - FREE_MB

def csv_row(fields):
    out = []
    for f in fields:
        if f == "index":
            out.append("0")
        elif f == "uuid":
            out.append("GPU-00000000-0000-0000-0000-000000000000")
        elif f == "name":
            out.append("Fake GPU 0")
        elif f == "compute_cap":
            out.append("9.0")
        elif f in ("memory.total",):
            out.append(str(TOTAL_MB))
        elif f in ("memory.used",):
            out.append(str(USED_MB))
        elif f in ("memory.free",):
            out.append(str(FREE_MB))
        elif f.startswith("pcie.link.gen"):
            out.append("4")
        elif f.startswith("pcie.link.width"):
            out.append("16")
        else:
            out.append("0")
    return ", ".join(out)

def main(argv):
    if argv[:2] == ["topo", "-m"]:
        print("\tGPU0\tCPU Affinity\nGPU0\t X \t0-7")
        return 0
    query_gpu = None
    query_compute_apps = None
    gpu_id = 0
    fmt_noheader = False
    for a in argv:
        if a.startswith("--query-gpu="):
            query_gpu = a.split("=", 1)[1].split(",")
        elif a.startswith("--query-compute-apps="):
            query_compute_apps = a.split("=", 1)[1].split(",")
        elif a.startswith("--id="):
            gpu_id = int(a.split("=", 1)[1])
        elif a.startswith("--format="):
            fmt = a.split("=", 1)[1]
            fmt_noheader = "noheader" in fmt
    if gpu_id != 0:
        sys.stderr.write("No devices were found\n")
        return 6
    if query_compute_apps is not None:
        return 0  # no compute processes on the fake GPU
    if query_gpu is not None:
        if not fmt_noheader:
            print(", ".join(query_gpu))
        print(csv_row(query_gpu))
        return 0
    sys.stderr.write("unsupported invocation for the fake nvidia-smi\n")
    return 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
