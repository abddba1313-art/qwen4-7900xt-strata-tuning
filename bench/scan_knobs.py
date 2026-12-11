# -*- coding: utf-8 -*-
"""scan_knobs.py - sweep the engine's draft-policy knobs on the shipped head: does lookup-chaining or a
draft-continuation threshold buy decode speed on real Chinese narration?

The head is fixed (qwen4-rt-chain4b), so every difference here is policy, not weights.  Metric: decode tok/s
and tokens/step from the engine's own line, 6 seeds per arm, each arm a fresh server process.

    python scan_knobs.py --port 8099
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
MTP = r"D:\StrataModels\mtp\qwen4-rt-chain4b"

ARMS = [
    ("base", []),
    ("lookup4", ["--lookup-chain", "4"]),
    ("minp035", ["--spec-min-p", "0.35"]),
]
SEEDS = [11, 12, 13, 21, 22, 23, 31, 32, 33, 41, 42, 43]

LINE_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")
SUF_RE = re.compile(r"suffix drafts: (\d+) windows, (\d+) of (\d+) drafts accepted")


def get(p, port, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, port, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def build(blocks, chars, seed):
    rng = random.Random(seed)
    o = blocks[:]
    rng.shuffle(o)
    out, i = [], 0
    while sum(len(x) + 2 for x in out) < chars:
        out.append(o[i % len(o)])
        i += 1
    return "\n\n".join(out)[:chars]


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8099
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    results = {}
    for arm, extra in ARMS:
        cfg = json.loads(open(BASE, encoding="utf-8").read())
        a = cfg["args"]
        a[a.index("--mtp") + 1] = MTP
        a.extend(extra)
        cfg["port"] = port
        log = os.path.join(HERE, f"knob-{arm}.engine.log")
        cfg["log"] = log
        prof = os.path.join(HERE, f"profile-knob-{arm}.bin")
        if os.path.exists(LEARNED):
            shutil.copyfile(LEARNED, prof)
        cfg["expert_profile_save"] = prof
        cp = os.path.join(HERE, f"knob-{arm}.json")
        json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
        if os.path.exists(log):
            os.remove(log)
        lf = open(os.path.join(HERE, f"knob-{arm}.serve.log"), "w", encoding="utf-8", buffering=1)
        proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(port)],
                                cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            model = None
            for _ in range(240):
                try:
                    d = get("/v1/models", port)["data"]
                    if d:
                        model = d[0]["id"]
                        break
                except Exception:
                    pass
                time.sleep(5)
            if not model:
                print(f"{arm}: not ready", flush=True)
                continue
            probe = build(blocks, 3000, 31)
            u = post({"model": model, "messages": [{"role": "user", "content": probe}],
                      "max_tokens": 4}, port)["usage"]
            cpt = len(probe) / u["prompt_tokens"]
            rows = []
            for sd in SEEDS:
                prompt = build(blocks, int(46_900 * cpt), sd)
                post({"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": 256, "temperature": 1.0}, port)
                time.sleep(1)
            time.sleep(2)
            lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                     if "generated in" in l and "drafts accepted" in l]
            for l in lines[1:]:
                m = LINE_RE.search(l)
                if not m:
                    continue
                acc, tot, gen, tps = int(m.group(9)), int(m.group(10)), int(m.group(6)), float(m.group(8))
                rows.append((acc, tot, tps, gen / max(1, gen - acc)))
            results[arm] = rows
            for i, (acc, tot, tps, ts) in enumerate(rows):
                print(f"  [{arm}] seed{SEEDS[i]}: decode {tps:6.1f} | acc {acc}/{tot} = {100.0*acc/max(1,tot):5.1f}% | {ts:.2f} tok/step", flush=True)
        finally:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            lf.close()
            time.sleep(12)

    print("\n=== summary ===", flush=True)
    for arm, _ in ARMS:
        rows = results.get(arm) or []
        if not rows:
            continue
        acc = sum(r[0] for r in rows); tot = sum(r[1] for r in rows)
        tps = sum(r[2] for r in rows) / len(rows)
        ts = sum(r[3] for r in rows) / len(rows)
        print(f"{arm:9s} decode {tps:6.1f} tok/s | acc {acc}/{tot} = {100.0*acc/max(1,tot):5.1f}% | {ts:.2f} tok/step", flush=True)


if __name__ == "__main__":
    main()