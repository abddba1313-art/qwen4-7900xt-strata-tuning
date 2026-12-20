# -*- coding: utf-8 -*-
"""par_src.py - concurrent test through the source-tree server (supports STRATA_COALESCE_PREFILL etc.)."""
import json, os, random, re, shutil, subprocess, sys, threading, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\Strata\app\control\python\python.exe"
SRC_ROOT = r"D:\StrataSrc\pr7774\src"
SRC_SERVER = os.path.join(SRC_ROOT, "terminal", "serve", "server.py")
BASE = r"D:\Strata\strata-qwen4-gsq-iq3s-512k-uncensored.json"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
PORT = 8097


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
    av = sys.argv
    arg = lambda k, d=None: av[av.index(k) + 1] if k in av else d
    tag = arg("--tag", "src")
    n = int(arg("--n", "8"))
    gen = int(arg("--gen", "256"))
    chars = int(arg("--prompt-chars", "6000"))
    port = int(arg("--port", str(PORT)))
    maxctx = arg("--max-context", "32768")
    prefill = arg("--prefill", "2048")
    envs = [av[i + 1] for i, x in enumerate(av) if x == "--env"]

    cfg = json.load(open(BASE, encoding="utf-8"))
    if arg("--exe"):
        cfg["exe"] = arg("--exe")
    cfg["port"] = port
    args = list(cfg.get("args", []))
    for i, a in enumerate(args):
        if a == "--max-context" and i + 1 < len(args):
            args[i + 1] = maxctx
        if a == "--prefill" and i + 1 < len(args):
            args[i + 1] = prefill
    vram_res = arg("--vram-reserve")
    if vram_res:
        if "--vram-reserve-mib" in args:
            args[args.index("--vram-reserve-mib") + 1] = vram_res
        else:
            args += ["--vram-reserve-mib", vram_res]
    if "--batch" in args:
        args[args.index("--batch") + 1] = str(n)
    else:
        args += ["--batch", str(n)]
    if "--no-prefill-borrow" not in args and "--no-borrow" in av:
        args.append("--no-prefill-borrow")
    cfg["args"] = args
    for kv in envs:
        k, _, v = kv.partition("=")
        cfg.setdefault("env", {})[k] = v
    log = os.path.join(HERE, f"src-{tag}.engine.log")
    cfg["log"] = log
    lp = None
    for i, a in enumerate(args):
        if a == "--expert-profile" and i + 1 < len(args):
            lp = args[i + 1]
    if lp and os.path.exists(lp):
        prof = os.path.join(HERE, f"profile-src-{tag}.bin")
        shutil.copyfile(lp, prof)
        args[args.index("--expert-profile") + 1] = prof
        cfg["args"] = args
        cfg["expert_profile_save"] = prof
    cp = os.path.join(HERE, f"src-{tag}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, f"src-{tag}.serve.log"), "w", encoding="utf-8", buffering=1)
    senv = dict(os.environ)
    for kv in envs:
        k, _, v = kv.partition("=")
        senv[k] = v
    proc = subprocess.Popen([PY, SRC_SERVER, "--engine", "strata", "--config", cp, "--port", str(port)],
                            cwd=SRC_ROOT, stdout=lf, stderr=subprocess.STDOUT, env=senv,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = None
        t0 = time.time()
        for _ in range(180):
            if proc.poll() is not None:
                print("process exited rc=", proc.returncode, flush=True)
                break
            try:
                d = get("/v1/models", port)["data"]
                if d:
                    model = d[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(2)
        print(f"[{tag}] ready {time.time()-t0:.0f}s model={model}", flush=True)
        if not model:
            return
        blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4}, port)["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        time.sleep(1)

        def one_request(seed):
            prompt = build(blocks, int(chars * cpt), seed)
            t0 = time.time()
            resp = post({"model": model, "messages": [{"role": "user", "content": prompt}],
                         "max_tokens": gen, "temperature": 1.0}, port)
            t1 = time.time()
            us = resp["usage"]
            return dict(wall=t1 - t0, pt=us["prompt_tokens"], ct=us["completion_tokens"])

        r = one_request(41)
        print(f"[{tag}] solo: wall {r['wall']:.1f}s pt {r['pt']} ct {r['ct']}", flush=True)
        time.sleep(2)
        out = [None] * n
        bar = threading.Barrier(n)

        def th(i):
            bar.wait()
            out[i] = one_request(100 + i)

        ths = [threading.Thread(target=th, args=(i,)) for i in range(n)]
        t0 = time.time()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        tw = time.time() - t0
        for i, r in enumerate(out):
            print(f"[{tag}] conc{i}: wall {r['wall']:.1f}s pt {r['pt']} ct {r['ct']}", flush=True)
        tot = sum(r["ct"] for r in out)
        print(f"[{tag}] conc total wall {tw:.1f}s, sum ct {tot}, aggregate decode {tot/tw:.1f} tok/s "
              f"| per-req decode {[round(r['ct']/r['wall'],1) for r in out]}", flush=True)
        time.sleep(2)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(8)
    print(f"[{tag}] --- engine log ---", flush=True)
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log) else []
    for l in lines:
        if any(k in l for k in ("generated in", "strata batch:", "co-read", "coalesce", "BCO", "expert cache ", "slot sessions", "batch windows of up to", "decode expert cache hit rate", "reads beside", "read on a thread")):
            print("   " + l[:300], flush=True)


if __name__ == "__main__":
    main()
