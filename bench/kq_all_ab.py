# -*- coding: utf-8 -*-
"""kq_all_ab.py - A/B: STRATA_RDNA_KQ_ALL=1 vs production on the Qwen4 uncensored profile.

Decision supported: whether KQ_ALL=1 is worth adding to the production config env for a decode gain
(RDNA K-quant Wave32 GEMV for Q4_K/Q5_K at ncols 1..3; production cfg has STRATA_RDNA_Q6K=1 already).
Two arms share the same engine exe, pack, MTP head and 6 seeds x 2 rounds, temp 1.0, 46.9K prompt.

usage: python -X utf8 kq_all_ab.py [--port 8099] [--rounds 2]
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

ARMS = [("base", {}), ("kqall", {"STRATA_RDNA_KQ_ALL": "1"})]
SEEDS = [11, 12, 13, 21, 22, 23]
TEMP = 1.0
LINE_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")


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


def run_arm(tag, env_extra, port, blocks, round_i):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["port"] = port
    log = os.path.join(HERE, f"kqa-{tag}-r{round_i}.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, f"profile-kqa-{tag}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    env = cfg.setdefault("env", {})
    env.update(env_extra)
    trace = os.path.join(HERE, f"kqa-{tag}-r{round_i}.trace")
    if os.path.exists(trace): os.remove(trace)
    env["STRATA_SPEC_TRACE"] = trace
    cp = os.path.join(HERE, f"kqa-{tag}-r{round_i}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, f"kqa-{tag}-r{round_i}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(port)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    rows = []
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
            print(f"{tag}: not ready", flush=True)
            return rows
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}],
                  "max_tokens": 4}, port)["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        for sd in SEEDS:
            prompt = build(blocks, int(46_900 * cpt), sd)
            post({"model": model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 256, "temperature": TEMP}, port)
            time.sleep(1)
        time.sleep(2)
        lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                 if "generated in" in l and "drafts accepted" in l]
        for i, l in enumerate(lines[1:]):
            m = LINE_RE.search(l)
            if not m:
                continue
            acc, tot, gen, tps = int(m.group(9)), int(m.group(10)), int(m.group(6)), float(m.group(8))
            rows.append(dict(seed=SEEDS[i] if i < len(SEEDS) else -1, acc=acc, tot=tot, tps=tps,
                             ts=gen / max(1, gen - acc)))
        tr = os.path.join(HERE, f"kqa-{tag}-r{round_i}.trace")
        byT = {}
        if os.path.exists(tr):
            for ln in open(tr, encoding="utf-8", errors="replace"):
                f = ln.split()
                if len(f) > 6 and f[0] == "R":
                    T = int(f[2]); ms = float(f[5])
                    byT.setdefault(T, []).append(ms)
        print(f"[{tag} r{round_i}] trace windows by T: " + " ".join(
            f"T{T}:{len(v)}x{sum(v)/len(v):.1f}ms" for T, v in sorted(byT.items())), flush=True)
        for r in rows:
            print(f"  [{tag} r{round_i}] seed{r['seed']}: decode {r['tps']:6.1f} | acc {r['acc']}/{r['tot']}"
                  f" = {100.0*r['acc']/max(1,r['tot']):5.1f}% | {r['ts']:.2f} tok/step", flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(12)
    return rows


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8099
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 2
    global TEMP
    if "--temp" in sys.argv:
        TEMP = float(sys.argv[sys.argv.index("--temp") + 1])
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    res = {a: [] for a, _ in ARMS}
    for ri in range(rounds):
        for arm, extra in ARMS:
            res[arm] += run_arm(arm, extra, port, blocks, ri)
    print("\n=== summary ===", flush=True)
    for arm, _ in ARMS:
        rows = res[arm]
        if not rows:
            continue
        tps = [r["tps"] for r in rows]
        acc = sum(r["acc"] for r in rows); tot = sum(r["tot"] for r in rows)
        print(f"{arm:6s} n={len(rows)} decode mean {sum(tps)/len(tps):6.1f} min {min(tps):6.1f} max {max(tps):6.1f}"
              f" | acc {100.0*acc/max(1,tot):5.1f}% | tok/step {sum(r['ts'] for r in rows)/len(rows):.3f}", flush=True)
    # paired diff by (round, seed)
    if res["base"] and res["kqall"]:
        a = {r["seed"]: r["tps"] for r in res["base"]}
        b = {r["seed"]: r["tps"] for r in res["kqall"]}
        common = sorted(set(a) & set(b))
        if common:
            d = [(b[s] - a[s]) / a[s] * 100.0 for s in common]
            print("paired diffs %:", " ".join(f"{x:+.1f}" for x in d),
                  f"| median {sorted(d)[len(d)//2]:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
