# -*- coding: utf-8 -*-
"""mtp_q8_ab.py - MTP expert precision A/B: Q4_K (production) vs Q8_0.

Same source shard (the 12-07 MTP patch already applied to shard1), same dense.bin (byte-identical),
only the routed experts' format differs: gu_type 12 (Q4_K, 453 MB) vs gu_type 8 (Q8_0, 856 MB).

Measures draft acceptance on the real Chinese corpus from §95, 3 seeds each, 47K context.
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
PORT = 8097
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")

ARMS = [
    ("q8",     r"D:\StrataModels\mtp\qwen4-rt-q8-20261207"),
    ("q8off",  r"D:\StrataModels\mtp\qwen4-rt-q8-official"),
]
SEEDS = [11, 12, 13]

LINE_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                data=json.dumps(body).encode("utf-8"),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            d = get("/v1/models")["data"]
            if d and "qwen4" in d[0]["id"].lower():
                return d[0]["id"]
        except Exception:
            pass
        time.sleep(5)
    return None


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
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    results = {}
    for arm, mtpdir in ARMS:
        cfg = json.loads(open(BASE, encoding="utf-8").read())
        a = cfg["args"]
        a[a.index("--mtp") + 1] = mtpdir
        cfg["port"] = PORT
        log = os.path.join(HERE, f"q8ab-{arm}.engine.log")
        cfg["log"] = log
        prof = os.path.join(HERE, f"profile-q8ab-{arm}.bin")
        if os.path.exists(LEARNED):
            shutil.copyfile(LEARNED, prof)
        cfg["expert_profile_save"] = prof
        cp = os.path.join(HERE, f"q8ab-{arm}.json")
        json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
        if os.path.exists(log):
            os.remove(log)
        lf = open(os.path.join(HERE, f"q8ab-{arm}.serve.log"), "w", encoding="utf-8", buffering=1)
        proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                                cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            model = wait_ready()
            if not model:
                print(f"{arm}: not ready", flush=True)
                continue
            probe = build(blocks, 3000, 31)
            u = post({"model": model, "messages": [{"role": "user", "content": probe}],
                      "max_tokens": 4})["usage"]
            cpt = len(probe) / u["prompt_tokens"]
            print(f"[{arm}] mtp={os.path.basename(mtpdir)} cpt={cpt:.2f}", flush=True)
            rows = []
            for sd in SEEDS:
                prompt = build(blocks, int(46_900 * cpt), sd)
                post({"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": 256, "temperature": 1.0})
                time.sleep(1)
            time.sleep(2)
            lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                     if "generated in" in l and "drafts accepted" in l]
            for l in lines[1:]:      # skip the calibration request
                m = LINE_RE.search(l)
                if not m:
                    continue
                acc, tot, gen = int(m.group(9)), int(m.group(10)), int(m.group(6))
                tps = float(m.group(8))
                steps = max(1, gen - acc)
                rows.append((acc, tot, tps, gen / steps))
            results[arm] = rows
            for i, (acc, tot, tps, ts) in enumerate(rows):
                print(f"  [{arm}] seed{SEEDS[i] if i < len(SEEDS) else i}: decode {tps:6.1f} | "
                      f"acc {acc}/{tot} = {100.0*acc/max(1,tot):5.1f}% | {ts:.2f} tok/step", flush=True)
        finally:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            lf.close()
            time.sleep(12)

    print("\n=== summary ===", flush=True)
    for arm in [a for a, _ in ARMS]:
        rows = results.get(arm) or []
        if not rows:
            continue
        acc = sum(r[0] for r in rows)
        tot = sum(r[1] for r in rows)
        tps = sum(r[2] for r in rows) / len(rows)
        ts = sum(r[3] for r in rows) / len(rows)
        print(f"{arm:4s} decode {tps:6.1f} tok/s | acc {acc}/{tot} = {100.0*acc/max(1,tot):5.1f}% | {ts:.2f} tok/step",
              flush=True)


if __name__ == "__main__":
    main()