# -*- coding: utf-8 -*-
"""A/B the q4_0-V WMMA prompt-attention patch on the pr7774 (0.1.73) tree.

Arms: STRATA_HIP_WMMA=0 (old FP32 kernel) vs default (patched WMMA kernel).
Same exe, same 47K token ids, same pack, k8v4, one fresh process per arm.
"""
import json
import os
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "cfg-own2.json")
EXE = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-attn.exe"
CWD = os.path.dirname(EXE)
IDS = os.path.join(HERE, "ids47k.txt")

cfg = json.loads(open(CFG, encoding="utf-8").read())
ARMS = [("wmma0", {"STRATA_HIP_WMMA": "0"}), ("wmma1", {})]

PAT_PREFILL = re.compile(r"prompt\s+(\d+)\s+tok.*?([\d.]+)\s+tok/s", re.I)
PAT_TIMING = re.compile(r"qsa attn[^0-9]*([\d.]+)\s*ms", re.I)


def run(tag, extra_env):
    log = os.path.join(HERE, "attn-%s.log" % tag)
    args = [EXE, "--gpu", str(cfg.get("gpu", 1))] + cfg["args"] + [
        "--tokens-file", IDS, "--max-new", "16"]
    env = dict(os.environ)
    env["PATH"] = r"D:\Strata\engine-qwen4-0.1.73-q4lite\rocm\bin;" + env.get("PATH", "")
    env.update(cfg.get("env", {}))
    env.update(extra_env)
    env["STRATA_PREFILL_TIMING"] = "1"
    print("== %s: %s" % (tag, extra_env), flush=True)
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        r = subprocess.run(args, cwd=CWD, env=env, stdout=lf, stderr=subprocess.STDOUT)
    txt = open(log, encoding="utf-8", errors="replace").read()
    pre = PAT_PREFILL.findall(txt)
    tim = PAT_TIMING.findall(txt)
    print("   exit=%s prefill=%s qsa_attn_ms=%s log=%s" % (r.returncode, pre[-2:], tim[-2:], log), flush=True)
    return txt


def main():
    for tag, env in ARMS:
        run(tag, env)


if __name__ == "__main__":
    main()