# -*- coding: utf-8 -*-
"""mtp_slim_smoke.py - start each MTP-slim arm once, verify load log + a short request.

Arms:
  base          production config
  vocab         --mtp-draft-vocab data/draft_vocab.bin
  vocab_q4proj  + --mtp-q4 proj
  vocab_q4head  + --mtp-q4 head
  vocab_q4all   + --mtp-q4 all
"""
import json, os, shutil, subprocess, sys, time, urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
VOC = r"D:\StrataSrc\pr7774\src\terminal\data\draft_vocab.bin"

ARMS = [
    ("base", []),
    ("vocab", ["--mtp-draft-vocab", VOC]),
    ("vocab_q4proj", ["--mtp-draft-vocab", VOC, "--mtp-q4", "proj"]),
    ("vocab_q4head", ["--mtp-draft-vocab", VOC, "--mtp-q4", "head"]),
    ("vocab_q4all", ["--mtp-draft-vocab", VOC, "--mtp-q4", "all"]),
]
PORT = 8097


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


KEYS = ("draft head over", "--mtp-q4", "draft layer loaded", "drafts accepted", "generated in")


def main():
    for tag, extra in ARMS:
        cfg = json.loads(open(BASE, encoding="utf-8").read())
        cfg["port"] = PORT
        log = os.path.join(HERE, f"mtsmoke-{tag}.engine.log")
        cfg["log"] = log
        prof = os.path.join(HERE, f"profile-mtsmoke-{tag}.bin")
        if os.path.exists(LEARNED):
            shutil.copyfile(LEARNED, prof)
        cfg["expert_profile_save"] = prof
        cfg["args"] = cfg["args"] + extra
        cp = os.path.join(HERE, f"mtsmoke-{tag}.json")
        json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
        if os.path.exists(log):
            os.remove(log)
        lf = open(os.path.join(HERE, f"mtsmoke-{tag}.serve.log"), "w", encoding="utf-8", buffering=1)
        proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                                cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            model = None
            t0 = time.time()
            for _ in range(120):
                try:
                    d = get("/v1/models")["data"]
                    if d:
                        model = d[0]["id"]
                        break
                except Exception:
                    pass
                time.sleep(2)
            if not model:
                print(f"[{tag}] NOT READY ({time.time()-t0:.0f}s)", flush=True)
                continue
            r = post({"model": model, "messages": [{"role": "user", "content": "用一句话解释瑞利散射。"}],
                      "max_tokens": 32, "temperature": 0.0})
            txt = r["choices"][0]["message"].get("content", "")
            print(f"[{tag}] ready {time.time()-t0:.0f}s | reply: {txt[:60]!r}", flush=True)
            for l in open(log, encoding="utf-8", errors="replace").read().splitlines():
                if any(k in l for k in KEYS):
                    print(f"   {l[:220]}", flush=True)
        finally:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            lf.close()
            time.sleep(8)


if __name__ == "__main__":
    main()
