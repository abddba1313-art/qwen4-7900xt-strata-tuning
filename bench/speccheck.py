# -*- coding: utf-8 -*-
"""speccheck.py - run the code profile (DFlash2 drafter) and report what the drafter actually produces.

Answers one question: on the tr24 tree, is DFlash2's acceptance 0 because the draft tokens are
garbage (all 0 / repeated), or because the target model rejects sane drafts?
Reads: the serve log's "drafts accepted X of Y" lines + the generated text itself.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-code.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
PORT = 8097
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"

PROMPTS = [
    ("short-zh", "用一句话解释什么是缓存未命中。"),
    ("code", "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring."),
    ("prose", "Explain in three short paragraphs why DDR5-5600 memory bandwidth matters for large language model decoding."),
]

ACCEPT_RE = re.compile(r"drafts accepted (\d+) of (\d+)")


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            data = get("/v1/models")["data"]
            if data and "qwen4" in data[0]["id"].lower():
                return data[0]["id"]
        except Exception:
            pass
        time.sleep(5)
    return None


def main():
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    log = os.path.join(HERE, "speccheck.engine.log")
    cfg["log"] = log
    cfg["port"] = PORT
    prof = os.path.join(HERE, "profile-speccheck.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    p = os.path.join(HERE, "speccheck.json")
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, "speccheck.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", p, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = wait_ready()
        if not model:
            print("engine not ready", flush=True)
            return
        print("model:", model, flush=True)
        for tag, prompt in PROMPTS:
            t0 = time.time()
            r = post({"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": 96, "temperature": 1.0})
            wall = time.time() - t0
            u = r.get("usage", {})
            txt = r["choices"][0]["message"]["content"]
            n = u.get("completion_tokens", 0)
            print(f"\n=== {tag} === wall {wall:.1f}s  {n} tok = {n/wall:.1f} tok/s", flush=True)
            print("OUTPUT:", repr(txt[:300]), flush=True)
            # all-zero / repeated-token detector
            toks = txt.split()
            uniq = len(set(toks)) if toks else 0
            print(f"  words={len(toks)} unique={uniq} "
                  f"{'*** DEGENERATE ***' if (len(toks) > 8 and uniq < len(toks) * 0.25) else 'ok'}", flush=True)
        # acceptance lines from the log
        lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                 if "drafts accepted" in l]
        print(f"\n=== acceptance lines ({len(lines)}) ===", flush=True)
        for l in lines[-6:]:
            m = ACCEPT_RE.search(l)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                print(f"  {a}/{b} = {100.0*a/max(1,b):.1f}%  | {l.strip()[-110:]}", flush=True)
            else:
                print("  ", l.strip()[-150:], flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()


if __name__ == "__main__":
    main()