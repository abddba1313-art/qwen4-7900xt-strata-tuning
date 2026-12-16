# -*- coding: utf-8 -*-
"""hc1024_ab.py - paired A/B of the deployed exe (Q32_THREADS=1024 + loR hoist, md5 5779d653) against
its backup (md5 1c294dce).  Same config otherwise; temp 0 (the change is bitwise equal -> same tokens/accept);
6 seeds x 2 rounds, 46.9K Chinese prompt.
usage: python -X utf8 hc1024_ab.py [--port 8099] [--rounds 2]
"""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
ENG = r"D:\Strata\engine-qwen4-0.1.73-q4lite"
ARMS = [("old", os.path.join(ENG, "strata.exe.bak-pre-hc1024")), ("new", os.path.join(ENG, "strata.exe"))]
SEEDS = [11, 12, 13, 21, 22, 23]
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
    rng = random.Random(seed); o = blocks[:]; rng.shuffle(o); out = []; i = 0
    while sum(len(x) + 2 for x in out) < chars:
        out.append(o[i % len(o)]); i += 1
    return "\n\n".join(out)[:chars]


def run_arm(tag, exe, port, blocks, ri):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["exe"] = exe
    cfg["port"] = port
    log = os.path.join(HERE, f"hc1024-{tag}-r{ri}.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, f"profile-hc1024-{tag}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    cp = os.path.join(HERE, f"hc1024-{tag}-r{ri}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log): os.remove(log)
    lf = open(os.path.join(HERE, f"hc1024-{tag}-r{ri}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(port)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    rows = []
    try:
        model = None
        for _ in range(240):
            try:
                d = get("/v1/models", port)["data"]
                if d: model = d[0]["id"]; break
            except Exception: pass
            time.sleep(5)
        if not model:
            print(f"{tag}: not ready", flush=True); return rows
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4}, port)["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        for sd in SEEDS:
            prompt = build(blocks, int(46_900 * cpt), sd)
            post({"model": model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 256, "temperature": 0.0}, port)
            time.sleep(1)
        time.sleep(2)
        lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                 if "generated in" in l and "drafts accepted" in l]
        for i, l in enumerate(lines[1:]):
            m = LINE_RE.search(l)
            if not m: continue
            acc, tot, gen, tps = int(m.group(9)), int(m.group(10)), int(m.group(6)), float(m.group(8))
            rows.append(dict(seed=SEEDS[i] if i < len(SEEDS) else -1, acc=acc, tot=tot, tps=tps,
                             ts=gen / max(1, gen - acc), ms=float(m.group(7))))
        for r in rows:
            print(f"  [{tag} r{ri}] seed{r['seed']}: decode {r['tps']:6.1f} | acc {r['acc']}/{r['tot']} | {r['ts']:.2f} tok/step", flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close(); time.sleep(12)
    return rows


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8099
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 2
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    res = {a: [] for a, _ in ARMS}
    for ri in range(rounds):
        for arm, exe in ARMS:
            res[arm] += run_arm(arm, exe, port, blocks, ri)
    print("\n=== summary ===", flush=True)
    for arm, _ in ARMS:
        rows = res[arm]
        if not rows: continue
        t = [r["tps"] for r in rows]
        print(f"{arm:4s} n={len(rows)} decode mean {sum(t)/len(t):6.2f} | min {min(t):6.1f} max {max(t):6.1f}", flush=True)
    if res["old"] and res["new"]:
        o = res["old"]; n = res["new"]; k = min(len(o), len(n))
        diffs = [(n[i]["tps"] - o[i]["tps"]) / o[i]["tps"] * 100 for i in range(k)]
        print("paired diffs %:", " ".join(f"{x:+.1f}" for x in diffs), flush=True)
        print("mean diff %.2f%%" % (sum(diffs) / len(diffs)), flush=True)


if __name__ == "__main__":
    main()
