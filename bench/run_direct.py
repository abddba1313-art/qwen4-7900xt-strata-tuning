# -*- coding: utf-8 -*-
"""Run strata.exe directly (one-shot) with the deployed config's args, to capture hipBLASLt fallback shapes."""
import json
import os
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CFG = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json.bak-pre-df2"
ids = sys.argv[1] if len(sys.argv) > 1 else r"D:\Strata\_tests\up0228\ids47k.txt"
out = sys.argv[2] if len(sys.argv) > 2 else r"D:\Strata\_tests\up0228\direct-verbose.log"

cfg = json.loads(open(CFG, encoding="utf-8").read())
exe = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata.exe"
cwd = os.path.dirname(exe)
args = [exe, "--gpu", str(cfg.get("gpu", 1))] + cfg["args"] + ["--tokens-file", ids, "--max-new", "8"]
env = dict(os.environ)
env.update(cfg.get("env", {}))
env["STRATA_HIPBLASLT_VERBOSE"] = "1"
env["STRATA_HIPBLASLT_TUNING"] = r"D:\Strata\tools\hip\gfx1100-hipblaslt-100500.txt"
print("running", exe, "cwd", cwd, flush=True)
with open(out, "w", encoding="utf-8", errors="replace") as lf:
    r = subprocess.run(args, cwd=cwd, env=env, stdout=lf, stderr=subprocess.STDOUT)
print("exit", r.returncode, "log", out, flush=True)