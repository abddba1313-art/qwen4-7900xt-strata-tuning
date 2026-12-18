# -*- coding: utf-8 -*-
"""vgpr_dump.py - list VGPR / spill counts of the attn_chunk_kernel instances inside a HIP exe (gfx1100 bundles).

usage: python -X utf8 vgpr_dump.py <strata.exe> [--filter attn_chunk_kernel]

Needs llvm-objdump.exe / llvm-nm.exe / llvm-readelf.exe (LLVM with AMDGPU support). Looked up on PATH first,
then in D:\\StrataSrc\\toolchain\\sdk\\rocm\\lib\\llvm\\bin (override with the LLVM_BIN env var).
"""
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile


def find_tool(name):
    cand = shutil.which(name)
    if cand:
        return cand
    b = os.environ.get("LLVM_BIN", r"D:\StrataSrc\toolchain\sdk\rocm\lib\llvm\bin")
    p = os.path.join(b, name if name.endswith(".exe") else name + ".exe")
    if os.path.exists(p):
        return p
    raise SystemExit(f"tool not found: {name} (set LLVM_BIN)")


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    exe = os.path.abspath(sys.argv[1])
    needle = "attn_chunk_kernel"
    if "--filter" in sys.argv:
        needle = sys.argv[sys.argv.index("--filter") + 1]
    objdump = find_tool("llvm-objdump")
    nm = find_tool("llvm-nm")
    readelf = find_tool("llvm-readelf")

    work = tempfile.mkdtemp(prefix="vgpr_")
    try:
        copy = os.path.join(work, "x.exe")
        shutil.copyfile(exe, copy)
        subprocess.run([objdump, "--offloading", copy], capture_output=True)
        bundles = sorted(glob.glob(os.path.join(work, "x.exe.*gfx1100")))
        hits = []
        for b in bundles:
            r = subprocess.run([nm, b], capture_output=True, text=True, errors="replace")
            if needle in r.stdout:
                hits.append(b)
        print(f"exe: {exe}")
        print(f"gfx1100 bundles: {len(bundles)}, with {needle}: {len(hits)}")
        for b in hits:
            out = subprocess.run([readelf, "-n", b], capture_output=True, text=True, errors="replace").stdout
            cur = None
            rows = []
            for l in out.splitlines():
                m = re.search(r"\.name:\s+(\S+)", l)
                if m:
                    cur = {"name": m.group(1)}
                m = re.search(r"\.vgpr_count:\s+(\d+)", l)
                if m and cur:
                    cur["vgpr"] = int(m.group(1))
                m = re.search(r"\.vgpr_spill_count:\s+(\d+)", l)
                if m and cur:
                    cur["spill"] = int(m.group(1))
                    rows.append(cur)
                    cur = None
            for k in rows:
                n = k["name"]
                if needle in n:
                    short = n[n.find(needle):][:78]
                    print(f"  {short:78s} vgpr={k.get('vgpr')} spill={k.get('spill')}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
