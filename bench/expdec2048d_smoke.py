# -*- coding: utf-8 -*-
"""quick smoke: default env (em=8) + STRATA_EXPDEC_DOWN=1 on the patched exe; expect expdec_down_iq_kernel lines only."""
import json, os, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = r"D:\Strata\_tests\up0228"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
EXE = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-expdec2048.exe"
PORT = 8080


def get(p, timeout=5):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


cfg = json.load(open(BASE, encoding="utf-8"))
cfg["port"] = PORT
cfg["exe"] = EXE
log = os.path.join(HERE, "expdec2048-smoke-em8down.engine.log")
cfg["log"] = log
cfg.setdefault("env", {}).update({"STRATA_EXPDEC_DOWN": "1"})
cp = os.path.join(HERE, "expdec2048-smoke-em8down.json")
json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
if os.path.exists(log):
    os.remove(log)
sf = open(os.path.join(HERE, "expdec2048-smoke-em8down.serve.log"), "w", encoding="utf-8", buffering=1)
proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                        cwd=r"D:\Strata\app\control", stdout=sf, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW)
try:
    m = None
    for _ in range(240):
        try:
            d = get("/v1/models")["data"]
            if d:
                m = d[0]["id"]
                break
        except Exception:
            pass
        time.sleep(2)
    print("ready model=", m, flush=True)
    b = json.dumps({"model": m, "messages": [{"role": "user", "content": "说一句你好"}], "max_tokens": 16}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=b,
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=300) as r:
        print(r.read()[:150], flush=True)
    time.sleep(1)
    ls = open(log, encoding="utf-8", errors="replace").read().splitlines()
    ed = [l for l in ls if "strata expdec" in l]
    print("expdec lines:", len(ed))
    for l in ed:
        print("  ", l[:200])
finally:
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    sf.close()
    time.sleep(4)
