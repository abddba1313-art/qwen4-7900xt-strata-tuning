# -*- coding: utf-8 -*-
"""cfg_ab.py - generic A/B harness for any Strata serve config (same protocol as wmma_ab/qsa_rows_ab).

usage: python -X utf8 cfg_ab.py --config <json> --prefix <name> --arms base,qsa,wmma[,fastdec,both] [--port 8097] [--rounds 2] [--seeds 11,12,13,21,22,23]

arms:
  base     config env as-is
  qsa      + STRATA_QSA_ROWS=1
  wmma     + STRATA_HIP_WMMA=1
  fastdec  + STRATA_HIP_FAST_DEC=1
  both     + STRATA_QSA_ROWS=1 + STRATA_HIP_WMMA=1
"""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")

ARM_ENV = {
    "prod": {},     # deployed 0.1.73 (5779d653)
    "ctrl": {},     # same-tree rebuild, default launch_bounds (108 VGPR / 0 spill)
    "occ12": {},    # same-tree rebuild, __launch_bounds__(THREADS,12) (110 VGPR / 0 spill)
}
EXE_OF = {
    "prod": r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata.exe",
    "ctrl": r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-occ-ctrl.exe",
    "occ12": r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-occ-occ12.exe",
}
LINE_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")

CFG_PATH = None
PREFIX = "occ12"
SEEDS = [11, 12, 13, 21, 22, 23]
TEMP = 1.0
BYT_ACC = {}


def getobj():
    d = json.load(open(CFG_PATH, encoding="utf-8"))
    return d


def learned_path(cfg):
    a = cfg.get("args", [])
    for i, x in enumerate(a):
        if x == "--expert-profile" and i + 1 < len(a):
            return a[i + 1]
    return None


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
    cfg = getobj()
    cfg["port"] = port
    cfg["exe"] = EXE_OF[tag]
    log = os.path.join(HERE, f"{PREFIX}-{tag}-r{round_i}.engine.log")
    cfg["log"] = log
    lp = learned_path(cfg)
    if lp and os.path.exists(lp):
        prof = os.path.join(HERE, f"profile-{PREFIX}-{tag}.bin")
        shutil.copyfile(lp, prof)
        cfg["expert_profile_save"] = prof
    env = cfg.setdefault("env", {})
    env.update(env_extra)
    trace = os.path.join(HERE, f"{PREFIX}-{tag}-r{round_i}.trace")
    if os.path.exists(trace):
        os.remove(trace)
    env["STRATA_SPEC_TRACE"] = trace
    cp = os.path.join(HERE, f"{PREFIX}-{tag}-r{round_i}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, f"{PREFIX}-{tag}-r{round_i}.serve.log"), "w", encoding="utf-8", buffering=1)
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
            print(f"[{tag} r{round_i}] not ready", flush=True)
            return rows
        print(f"[{tag} r{round_i}] ready {time.time()-t0:.0f}s env_extra={env_extra} exe={os.path.basename(cfg.get('exe',''))}", flush=True)
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4}, port)["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        for sd in SEEDS:
            prompt = build(blocks, int(46_900 * cpt), sd)
            post({"model": model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 256, "temperature": TEMP}, port)
            time.sleep(1)
        time.sleep(2)
        lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                 if "generated in" in l and "drafts accepted" in l and " = 0 reused + " in l]
        for i, l in enumerate(lines[1:]):
            m = LINE_RE.search(l)
            if not m:
                continue
            acc, tot, gen, tps = int(m.group(9)), int(m.group(10)), int(m.group(6)), float(m.group(8))
            pp = float(m.group(5))
            rows.append(dict(seed=SEEDS[i] if i < len(SEEDS) else -1, acc=acc, tot=tot, tps=tps, pp=pp,
                             ts=gen / max(1, gen - acc), round=round_i))
        byT = {}
        if os.path.exists(trace):
            for ln in open(trace, encoding="utf-8", errors="replace"):
                f = ln.split()
                if len(f) > 6 and f[0] == "R":
                    T = int(f[2]); ms = float(f[5])
                    byT.setdefault(T, []).append(ms)
        print(f"[{tag} r{round_i}] trace T: " + " ".join(f"T{T}:{len(v)}x{sum(v)/len(v):.2f}ms" for T, v in sorted(byT.items())), flush=True)
        for r in rows:
            print(f"  [{tag} r{round_i}] seed{r['seed']}: decode {r['tps']:6.1f} | acc {r['acc']}/{r['tot']}"
                  f" = {100.0*r['acc']/max(1,r['tot']):5.1f}% | {r['ts']:.2f} tok/step | pp {r['pp']:.0f}", flush=True)
        BYT_ACC[(tag, round_i)] = byT
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(10)
    return rows


def reweight(base_byT, arm_byT):
    tot = sum(len(v) for v in base_byT.values())
    if not tot:
        return None, 0.0
    s = 0.0; cov = 0
    for T, vs in base_byT.items():
        if arm_byT.get(T):
            s += len(vs) / tot * (sum(arm_byT[T]) / len(arm_byT[T])); cov += len(vs)
    return s, cov / tot


def main():
    global CFG_PATH, PREFIX, SEEDS, TEMP
    av = sys.argv
    CFG_PATH = av[av.index("--config") + 1]
    PREFIX = av[av.index("--prefix") + 1]
    arm_names = av[av.index("--arms") + 1].split(",") if "--arms" in av else ["base"]
    port = int(av[av.index("--port") + 1]) if "--port" in av else 8097
    rounds = int(av[av.index("--rounds") + 1]) if "--rounds" in av else 2
    if "--seeds" in av:
        SEEDS = [int(x) for x in av[av.index("--seeds") + 1].split(",")]
    if "--temp" in av:
        TEMP = float(av[av.index("--temp") + 1])
    ARMS = [(a, ARM_ENV[a]) for a in arm_names]
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    res = {a: [] for a, _ in ARMS}
    for ri in range(rounds):
        order = ARMS if ri % 2 == 0 else list(reversed(ARMS))
        for arm, extra in order:
            res[arm] += run_arm(arm, extra, port, blocks, ri)
    print("\n=== summary ===", flush=True)
    for arm, _ in ARMS:
        rows = res[arm]
        if not rows:
            continue
        tps = [r["tps"] for r in rows]; pp = [r["pp"] for r in rows]
        acc = sum(r["acc"] for r in rows); tot = sum(r["tot"] for r in rows)
        print(f"{arm:9s} n={len(rows)} decode mean {sum(tps)/len(tps):6.1f} | pp mean {sum(pp)/len(pp):6.0f}"
              f" min {min(pp):6.0f} max {max(pp):6.0f} | acc {100.0*acc/max(1,tot):5.1f}%"
              f" | tok/step {sum(r['ts'] for r in rows)/len(rows):.3f}", flush=True)
    print("\n=== paired vs base (same round+seed) ===", flush=True)
    base = {(r["round"], r["seed"]): r for r in res.get("base", [])}
    for arm, _ in ARMS:
        if arm == "base":
            continue
        b = {(r["round"], r["seed"]): r for r in res[arm]}
        common = sorted(set(base) & set(b))
        if not common:
            continue
        ds = sorted((b[k]["tps"] / b[k]["ts"] - base[k]["tps"] / base[k]["ts"]) /
                    (base[k]["tps"] / base[k]["ts"]) * 100.0 for k in common)
        dtps = [(b[k]["tps"] - base[k]["tps"]) / base[k]["tps"] * 100.0 for k in common]
        dpp = [(b[k]["pp"] - base[k]["pp"]) / base[k]["pp"] * 100.0 for k in common]
        print(f"{arm:9s} n={len(common)} steps/s diff mean {sum(ds)/len(ds):+6.2f}% | pp diff mean {sum(dpp)/len(dpp):+6.2f}%"
              f" | decode diff mean {sum(dtps)/len(dtps):+6.2f}%", flush=True)
    print("\n=== window ms by T (pooled) + reweighted to base ===", flush=True)
    pooled = {}
    for (tag, ri), byT in BYT_ACC.items():
        d = pooled.setdefault(tag, {})
        for T, vs in byT.items():
            d.setdefault(T, []).extend(vs)
    if "base" not in pooled:
        return
    rb, _ = reweight(pooled["base"], pooled["base"])
    for arm, _ in ARMS:
        if arm not in pooled:
            continue
        ra, cov = reweight(pooled["base"], pooled[arm])
        print(f"{arm:9s} reweighted {ra:.3f} ms (cov {cov*100:.1f}%) delta {100.0*(ra-rb)/rb:+.2f}% | " + " ".join(
            f"T{T}:{len(v)}x{sum(v)/len(v):.3f}" for T, v in sorted(pooled[arm].items())), flush=True)


if __name__ == "__main__":
    main()
