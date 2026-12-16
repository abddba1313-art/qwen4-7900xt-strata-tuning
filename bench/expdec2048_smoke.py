# -*- coding: utf-8 -*-
"""expdec2048_smoke.py - start the patched engine exe (strata-expdec2048.exe) with the prod uncensored config on port 8080,
ask one short question, dump the expdec log lines. Two arms: env default, and +STRATA_EXPDEC_DOWN=1.
"""
import json, os, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
EXE = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-expdec2048.exe"
PORT = 8080


def get(p, timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def arm(tag, env_extra):
    cfg = json.load(open(BASE, encoding="utf-8"))
    cfg["port"] = PORT
    log = os.path.join(HERE, f"expdec2048-smoke-{tag}.engine.log")
    cfg["log"] = log
    cfg["exe"] = EXE
    cfg.setdefault("env", {}).update(env_extra)
    cp = os.path.join(HERE, f"expdec2048-smoke-{tag}.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    sf = open(os.path.join(HERE, f"expdec2048-smoke-{tag}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=sf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = None
        t0 = time.time()
        for _ in range(240):
            try:
                d = get("/v1/models")["data"]
                if d:
                    model = d[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(2)
        print(f"[{tag}] ready {time.time()-t0:.0f}s model={model} env_extra={env_extra}", flush=True)
        if not model:
            return
        r = post({"model": model, "messages": [{"role": "user", "content": "用两句话说明为什么天空是蓝色的"}], "max_tokens": 120})
        ch = r["choices"][0]
        print(f"[{tag}] answer: {(ch['message'].get('content') or '')[:120]} usage={r.get('usage')}", flush=True)
        time.sleep(1)
        lines = open(log, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log) else []
        for l in lines:
            if "expdec" in l or "generated in" in l:
                print("   " + l[:240])
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        sf.close()
        time.sleep(6)


arm("default", {})
arm("down1", {"STRATA_EXPDEC_DOWN": "1"})
p = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-Process strata* -ErrorAction SilentlyContinue | Measure-Object).Count"],
                   capture_output=True, text=True)
print("leftover strata:", p.stdout.strip())
