# -*- coding: utf-8 -*-
"""Test --conversation-spill-persist: write a parked conversation to SSD, restart, resume from it."""
import json, os, random, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
BASE = r"D:\Strata\strata-qwen4-gsq-iq3s-512k-uncensored.json"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
PORT = 8097
SPILL_DIR = os.path.join(HERE, "spilltest")


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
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


def make_cfg(tag):
    cfg = json.load(open(BASE, encoding="utf-8"))
    cfg["port"] = PORT
    args = list(cfg.get("args", []))
    # force spill-friendly settings
    def setarg(name, val):
        if name in args:
            args[args.index(name) + 1] = str(val)
        else:
            args.extend([name, str(val)])
    setarg("--conversation-cache-mib", 384)
    setarg("--conversation-spill-mib", 1024)
    setarg("--conversation-spill-dir", SPILL_DIR)
    if "--conversation-spill-persist" not in args:
        args.append("--conversation-spill-persist")
    cfg["args"] = args
    log = os.path.join(HERE, f"spill-{tag}.engine.log")
    cfg["log"] = log
    lp = None
    for i, a in enumerate(args):
        if a == "--expert-profile" and i + 1 < len(args):
            lp = a if False else args[i + 1]
    if lp and os.path.exists(lp):
        prof = os.path.join(HERE, f"profile-spill-{tag}.bin")
        shutil.copyfile(lp, prof)
        cfg["expert_profile_save"] = prof
    cp = os.path.join(HERE, f"spill-{tag}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    return cp, log


def run_engine(tag, action):
    cp, log = make_cfg(tag)
    lf = open(os.path.join(HERE, f"spill-{tag}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = None
        t0 = time.time()
        while time.time() - t0 < 240:
            if proc.poll() is not None:
                print(f"[{tag}] exited rc={proc.returncode}")
                return
            try:
                d = get("/v1/models")["data"]
                if d:
                    model = d[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(2)
        print(f"[{tag}] ready {time.time()-t0:.0f}s model={model}", flush=True)
        if model:
            action(model)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(5)
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log) else []
    print(f"[{tag}] --- key log lines ---")
    for l in lines:
        if any(k in l for k in ("conversation cache:", "prompt ", "SSD tier", "spill")):
            print("  " + l[:300])


def main():
    if os.path.exists(SPILL_DIR):
        shutil.rmtree(SPILL_DIR, ignore_errors=True)
    os.makedirs(SPILL_DIR, exist_ok=True)
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    state = {}

    def phase_a(model):
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        P = build(blocks, int(6000 * cpt), 123)
        state["P"] = P
        t0 = time.time()
        r1 = post({"model": model, "messages": [{"role": "user", "content": P}], "max_tokens": 16, "temperature": 0.0})
        t1 = time.time()
        print(f"[A] prompt1 wall {t1-t0:.2f}s usage {r1['usage']}", flush=True)
        # let the park/spill happen; a second distinct conversation is parked too and forces eviction pressure
        time.sleep(2)
        Q = build(blocks, int(6000 * cpt), 456)
        t0 = time.time()
        r2 = post({"model": model, "messages": [{"role": "user", "content": Q}], "max_tokens": 4, "temperature": 0.0})
        print(f"[A] prompt2 wall {time.time()-t0:.2f}s usage {r2['usage']}", flush=True)
        time.sleep(1)
        R = build(blocks, int(6000 * cpt), 789)
        t0 = time.time()
        r3 = post({"model": model, "messages": [{"role": "user", "content": R}], "max_tokens": 4, "temperature": 0.0})
        print(f"[A] prompt3 wall {time.time()-t0:.2f}s usage {r3['usage']}", flush=True)
        time.sleep(8)

    def phase_b(model):
        P = state["P"]
        t0 = time.time()
        r = post({"model": model, "messages": [{"role": "user", "content": P}], "max_tokens": 4, "temperature": 0.0})
        t1 = time.time()
        print(f"[B] replay prompt wall {t1-t0:.2f}s usage {r['usage']}", flush=True)
        time.sleep(1)

    run_engine("a", phase_a)
    run_engine("b", phase_b)
    print("--- spill dir ---")
    for root, dirs, files in os.walk(SPILL_DIR):
        for f in files:
            p = os.path.join(root, f)
            print(f"  {os.path.relpath(p, HERE)} {os.path.getsize(p)}")


if __name__ == "__main__":
    main()
