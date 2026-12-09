# -*- coding: utf-8 -*-
"""Three arms on the same 47K prompt: production exe vs patched exe (WMMA off/on)."""
import json
import os
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "cfg-own2.json")
ENG = r"D:\Strata\engine-qwen4-0.1.73-q4lite"
IDS = os.path.join(HERE, "ids47k.txt")
cfg = json.loads(open(CFG, encoding="utf-8").read())

ARMS = [
    ("prod", os.path.join(ENG, "strata.exe"), {}),
    ("new_wmma0", os.path.join(ENG, "strata-attn.exe"), {"STRATA_HIP_WMMA": "0"}),
    ("new_wmma1", os.path.join(ENG, "strata-attn.exe"), {}),
]

PAT = re.compile(r"^prefill\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s", re.M)
PATD = re.compile(r"^decode\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s", re.M)
PATT = re.compile(r"qsa attn (\d+)")


def run(tag, exe, extra):
    log = os.path.join(HERE, "cmp-%s.log" % tag)
    args = [exe, "--gpu", str(cfg.get("gpu", 1))] + cfg["args"] + ["--tokens-file", IDS, "--max-new", "16"]
    env = dict(os.environ)
    env["PATH"] = os.path.join(ENG, "rocm", "bin") + ";" + env.get("PATH", "")
    env.update(cfg.get("env", {}))
    env.update(extra)
    env["STRATA_PREFILL_TIMING"] = "1"
    print("== %s" % tag, flush=True)
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        r = subprocess.run(args, cwd=ENG, env=env, stdout=lf, stderr=subprocess.STDOUT)
    txt = open(log, encoding="utf-8", errors="replace").read()
    pre = PAT.findall(txt)
    dec = PATD.findall(txt)
    attn = PATT.findall(txt)
    print("   exit=%s prefill=%s decode=%s qsa_attn=%s" % (r.returncode, pre[-1:] , dec[-1:], attn[-1:]), flush=True)


for tag, exe, extra in ARMS:
    run(tag, exe, extra)