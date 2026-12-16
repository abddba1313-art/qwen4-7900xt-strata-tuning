# -*- coding: utf-8 -*-
"""qsa_rows_ab.py - A/B for STRATA_QSA_ROWS=1 (exact decode block-scorer, ddk103 +3.9% claim) on the production exe.

Arms (production uncensored config incl. --mtp-draft-vocab + --mtp-q4 head, 6 seeds x 2 rounds, temp 1.0, 47K real_zh):
  off    production strata.exe (5779d653), no extra env
  rows   same exe + env STRATA_QSA_ROWS=1

usage: python -X utf8 qsa_rows_ab.py [--port 8097] [--rounds 2] [--temp 1.0]
"""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
EXE_PROD = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata.exe"

ARMS = [
    ("off", EXE_PROD, {}),
    ("rows", EXE_PROD, {"STRATA_QSA_ROWS": "1"}),
]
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


def run_arm(tag, exe_path, env_extra, port, blocks, round_i):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["port"] = port
    cfg["exe"] = exe_path
    log = os.path.join(HERE, f"qsarowsab-{tag}-r{round_i}.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, f"profile-qsarowsab-{tag}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    env = cfg.setdefault("env", {})
    env.update(env_extra)
    trace = os.path.join(HERE, f"qsarowsab-{tag}-r{round_i}.trace")
    if os.path.exists(trace):
        os.remove(trace)
    env["STRATA_SPEC_TRACE"] = trace
    cp = os.path.join(HERE, f"qsarowsab-{tag}-r{round_i}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, f"qsarowsab-{tag}-r{round_i}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(port)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    rows = []
    try:
        model = None
        t0 = time.time()
        for _ in range(240):
            try:
                d = get("/v1/models", port)["data"]
                if d:
                    model = d[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(3)
        if not model:
            print(f"{tag}: not ready", flush=True)
            return rows
        print(f"[{tag} r{round_i}] ready {time.time()-t0:.0f}s exe={os.path.basename(exe_path)} env_extra={env_extra}", flush=True)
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
            pp = float(m.group(5))
            rows.append(dict(seed=SEEDS[i] if i < len(SEEDS) else -1, acc=acc, tot=tot, tps=tps, pp=pp,
                             ts=gen / max(1, gen - acc), round=round_i))
        tr = trace
        byT = {}
        if os.path.exists(tr):
            for ln in open(tr, encoding="utf-8", errors="replace"):
                f = ln.split()
                if len(f) > 6 and f[0] == "R":
                    T = int(f[2]); ms = float(f[5])
                    byT.setdefault(T, []).append(ms)
        print(f"[{tag} r{round_i}] trace windows by T: " + " ".join(
            f"T{T}:{len(v)}x{sum(v)/len(v):.2f}ms" for T, v in sorted(byT.items())), flush=True)
        for r in rows:
            print(f"  [{tag} r{round_i}] seed{r['seed']}: decode {r['tps']:6.1f} | acc {r['acc']}/{r['tot']}"
                  f" = {100.0*r['acc']/max(1,r['tot']):5.1f}% | {r['ts']:.2f} tok/step | pp {r['pp']:.0f}", flush=True)
        rows_byT = byT
        globals().setdefault("BYT_ACC", {})[(tag, round_i)] = rows_byT
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(10)
    return rows


def reweight(base_byT, arm_byT):
    """arm window ms reweighted to the base arm's T distribution"""
    tot = sum(len(v) for v in base_byT.values())
    if not tot:
        return None
    s = 0.0
    for T, vs in base_byT.items():
        if arm_byT.get(T):
            s += len(vs) / tot * (sum(arm_byT[T]) / len(arm_byT[T]))
    return s


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8097
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 2
    global TEMP
    if "--temp" in sys.argv:
        TEMP = float(sys.argv[sys.argv.index("--temp") + 1])
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    res = {a: [] for a, _, _ in ARMS}
    for ri in range(rounds):
        order = ARMS if ri % 2 == 0 else list(reversed(ARMS))
        for arm, exe, extra in order:
            res[arm] += run_arm(arm, exe, extra, port, blocks, ri)
    print("\n=== summary ===", flush=True)
    for arm, _, _ in ARMS:
        rows = res[arm]
        if not rows:
            continue
        tps = [r["tps"] for r in rows]
        pp = [r["pp"] for r in rows]
        acc = sum(r["acc"] for r in rows); tot = sum(r["tot"] for r in rows)
        print(f"{arm:8s} n={len(rows)} decode mean {sum(tps)/len(tps):6.1f} min {min(tps):6.1f} max {max(tps):6.1f}"
              f" | pp mean {sum(pp)/len(pp):6.0f} | acc {100.0*acc/max(1,tot):5.1f}% | tok/step {sum(r['ts'] for r in rows)/len(rows):.3f}", flush=True)
    print("\n=== paired vs off (same round+seed) ===", flush=True)
    base = {(r["round"], r["seed"]): r for r in res["off"]}
    for arm, _, _ in ARMS:
        if arm == "off":
            continue
        b = {(r["round"], r["seed"]): r for r in res[arm]}
        common = sorted(set(base) & set(b))
        if not common:
            continue
        ds = sorted((b[k]["tps"] / b[k]["ts"] - base[k]["tps"] / base[k]["ts"]) /
                    (base[k]["tps"] / base[k]["ts"]) * 100.0 for k in common)
        dtps = [(b[k]["tps"] - base[k]["tps"]) / base[k]["tps"] * 100.0 for k in common]
        dts = [(b[k]["ts"] - base[k]["ts"]) / base[k]["ts"] * 100.0 for k in common]
        print(f"{arm:8s} n={len(common)} steps/s diff mean {sum(ds)/len(ds):+6.2f}% median "
              f"{ds[len(ds)//2]:+6.2f}% [{ds[0]:+.1f}..{ds[-1]:+.1f}] | decode diff mean {sum(dtps)/len(dtps):+6.2f}% | "
              f"tok/step diff mean {sum(dts)/len(dts):+6.2f}%", flush=True)
    # reweighted window times: pool all byT per arm
    print("\n=== window ms by T (all rounds pooled) ===", flush=True)
    accb = globals().get("BYT_ACC", {})
    pooled = {}
    for (tag, ri), byT in accb.items():
        d = pooled.setdefault(tag, {})
        for T, vs in byT.items():
            d.setdefault(T, []).extend(vs)
    for tag in ("off", "rows"):
        if tag in pooled:
            print(tag + ": " + " ".join(f"T{T}:{len(v)}x{sum(v)/len(v):.3f}ms" for T, v in sorted(pooled[tag].items())), flush=True)
    if "off" in pooled and "rows" in pooled:
        base_byT = pooled["off"]; arm_byT = pooled["rows"]
        rb = reweight(base_byT, base_byT); ra = reweight(base_byT, arm_byT)
        print(f"reweighted (base T dist): off {rb:.3f} ms, rows {ra:.3f} ms, delta {100.0*(ra-rb)/rb:+.2f}%", flush=True)


if __name__ == "__main__":
    main()
