# -*- coding: utf-8 -*-
"""hc_profile.py - one serve boot on the production uncensored config with STRATA_VERIFY_PROFILE=1 and
STRATA_DECODE_TIMING=1; sends one 46.9K prompt (max_tokens 64) and dumps the engine's decode-timing and
GPU-stages (ms/window) lines. Used to confirm the hc0/hc1 (norm/down/up) time on the current exe."""
import json, os, random, re, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
PORT = 8099


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def build(blocks, chars, seed):
    rng = random.Random(seed); o = blocks[:]; rng.shuffle(o); out = []; i = 0
    while sum(len(x) + 2 for x in out) < chars:
        out.append(o[i % len(o)]); i += 1
    return "\n\n".join(out)[:chars]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "hcp"
    blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["port"] = PORT
    log = os.path.join(HERE, f"{tag}.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, f"profile-{tag}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    env = cfg.setdefault("env", {})
    env["STRATA_VERIFY_PROFILE"] = "1"
    env["STRATA_DECODE_TIMING"] = "1"
    cp = os.path.join(HERE, f"{tag}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log): os.remove(log)
    lf = open(os.path.join(HERE, f"{tag}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = None
        for _ in range(240):
            try:
                d = get("/v1/models")["data"]
                if d: model = d[0]["id"]; break
            except Exception: pass
            time.sleep(5)
        if not model:
            print("not ready", flush=True); return
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        prompt = build(blocks, int(46_900 * cpt), 11)
        r = post({"model": model, "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 64, "temperature": 0.0})
        print("usage:", r.get("usage"), flush=True)
        time.sleep(3)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close(); time.sleep(3)
    txt = open(log, encoding="utf-8", errors="replace").read()
    for ln in txt.splitlines():
        if ("decode timing" in ln or "GPU stages" in ln or "hc0" in ln or "hc1" in ln
                or "generated in" in ln):
            print(ln[:4000], flush=True)


if __name__ == "__main__":
    main()
