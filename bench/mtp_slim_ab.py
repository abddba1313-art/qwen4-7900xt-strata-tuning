# -*- coding: utf-8 -*-
"""mtp_slim_ab.py - A/B: MTP draft-head slimming for the Qwen4 uncensored production profile.

Decision supported: whether to add --mtp-draft-vocab (106,299-token subset) and/or --mtp-q4
(proj / head / all) to the production config for a decode gain without hurting acceptance.

Arms (same exe, pack, MTP chain4b, 6 seeds x 2 rounds, temp 1.0, 46.9K real_zh prompt):
  base          production config as-is
  vocab         + --mtp-draft-vocab (106,299 ids, 170.3 MiB draft head instead of 417 MB full)
  vocab_q4proj  + --mtp-q4 proj   (10 draft projections Q8_0 -> Q4_0, 21.5 MiB)
  vocab_q4head  + --mtp-q4 head   (subset draft head as Q4_0, 116.8 MiB read/step vs 170.3)
  vocab_q4all   + --mtp-q4 all    (proj + head)

usage: python -X utf8 mtp_slim_ab.py [--port 8097] [--rounds 2] [--temp 1.0]
"""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
VOC = r"D:\StrataSrc\pr7774\src\terminal\data\draft_vocab.bin"

ARMS = [
    ("base", []),
    ("vocab", ["--mtp-draft-vocab", VOC]),
    ("vocab_q4proj", ["--mtp-draft-vocab", VOC, "--mtp-q4", "proj"]),
    ("vocab_q4head", ["--mtp-draft-vocab", VOC, "--mtp-q4", "head"]),
    ("vocab_q4all", ["--mtp-draft-vocab", VOC, "--mtp-q4", "all"]),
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


def run_arm(tag, extra_args, port, blocks, round_i):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["port"] = port
    log = os.path.join(HERE, f"mtss-{tag}-r{round_i}.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, f"profile-mtss-{tag}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    cfg["args"] = cfg["args"] + extra_args
    env = cfg.setdefault("env", {})
    trace = os.path.join(HERE, f"mtss-{tag}-r{round_i}.trace")
    if os.path.exists(trace):
        os.remove(trace)
    env["STRATA_SPEC_TRACE"] = trace
    cp = os.path.join(HERE, f"mtss-{tag}-r{round_i}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, f"mtss-{tag}-r{round_i}.serve.log"), "w", encoding="utf-8", buffering=1)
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
        # record the draft-head / q4 load lines that prove the arm took effect
        for l in open(log, encoding="utf-8", errors="replace").read().splitlines():
            if ("draft head over" in l) or ("--mtp-q4" in l):
                print(f"  [{tag} r{round_i}] LOAD: {l[:180]}", flush=True)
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
                             ts=gen / max(1, gen - acc), round=round_i, ready_s=time.time() - t0))
        tr = trace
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
        time.sleep(10)
    return rows


def main():
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8097
    rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 2
    global TEMP
    if "--temp" in sys.argv:
        TEMP = float(sys.argv[sys.argv.index("--temp") + 1])
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    res = {a: [] for a, _ in ARMS}
    for ri in range(rounds):
        order = ARMS if ri % 2 == 0 else list(reversed(ARMS))   # alternate order across rounds
        for arm, extra in order:
            res[arm] += run_arm(arm, extra, port, blocks, ri)
    print("\n=== summary ===", flush=True)
    for arm, _ in ARMS:
        rows = res[arm]
        if not rows:
            continue
        tps = [r["tps"] for r in rows]
        acc = sum(r["acc"] for r in rows); tot = sum(r["tot"] for r in rows)
        print(f"{arm:12s} n={len(rows)} decode mean {sum(tps)/len(tps):6.1f} min {min(tps):6.1f} max {max(tps):6.1f}"
              f" | acc {100.0*acc/max(1,tot):5.1f}% | tok/step {sum(r['ts'] for r in rows)/len(rows):.3f}", flush=True)
    print("\n=== paired vs base (same round+seed) ===", flush=True)
    base = {(r["round"], r["seed"]): r for r in res["base"]}
    for arm, _ in ARMS[1:]:
        b = {(r["round"], r["seed"]): r for r in res[arm]}
        common = sorted(set(base) & set(b))
        if not common:
            continue
        dtps = [(b[k]["tps"] - base[k]["tps"]) / base[k]["tps"] * 100.0 for k in common]
        dts = [(b[k]["ts"] - base[k]["ts"]) / base[k]["ts"] * 100.0 for k in common]
        print(f"{arm:12s} n={len(common)} decode diff mean {sum(dtps)/len(dtps):+6.2f}% median "
              f"{sorted(dtps)[len(dtps)//2]:+6.2f}% [{min(dtps):+.1f}..{max(dtps):+.1f}] | "
              f"tok/step diff mean {sum(dts)/len(dts):+6.2f}%", flush=True)


if __name__ == "__main__":
    main()
