# -*- coding: utf-8 -*-
"""WDDM spill check: sample strata.exe GPU shared memory while a 16K prompt runs."""
import json, os, shutil, subprocess, sys, time, urllib.request, statistics

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
BASE = r"D:\Strata\strata-qwen4-gsq-iq3s-512k-uncensored.json"
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")
PORT = 8097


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
    import random
    rng = random.Random(seed)
    o = blocks[:]
    rng.shuffle(o)
    out, i = [], 0
    while sum(len(x) + 2 for x in out) < chars:
        out.append(o[i % len(o)])
        i += 1
    return "\n\n".join(out)[:chars]


def strata_pid():
    ps = r"Get-Process strata -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty Id"
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
    s = (r.stdout or "").strip()
    return int(s) if s.isdigit() else None


def main():
    cfg = json.load(open(BASE, encoding="utf-8"))
    cfg["port"] = PORT
    args = list(cfg.get("args", []))
    log = os.path.join(HERE, "wddm-prod.engine.log")
    cfg["log"] = log
    lp = None
    for i, a in enumerate(args):
        if a == "--expert-profile" and i + 1 < len(args):
            lp = args[i + 1]
    if lp and os.path.exists(lp):
        prof = os.path.join(HERE, "profile-wddm.bin")
        shutil.copyfile(lp, prof)
        cfg["expert_profile_save"] = prof
    cp = os.path.join(HERE, "wddm-prod.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, "wddm-prod.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    csv = os.path.join(HERE, "wddm-gpu.csv")
    stop = os.path.join(HERE, "wddm-gpu.stop")
    for f in (csv, stop):
        if os.path.exists(f):
            os.remove(f)
    sp = None
    try:
        pid = None
        t0 = time.time()
        while time.time() - t0 < 180:
            if proc.poll() is not None:
                print("server exited rc=", proc.returncode)
                return
            pid = strata_pid()
            if pid:
                break
            time.sleep(0.2)
        print("strata pid", pid, "after", round(time.time() - t0, 1), "s")
        if pid:
            sp = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                                   os.path.join(HERE, "gpu_sample.ps1"), "-TargetPid", str(pid),
                                   "-Out", csv, "-StopFile", stop], creationflags=subprocess.CREATE_NO_WINDOW)
        model = None
        t0 = time.time()
        while time.time() - t0 < 240:
            try:
                d = get("/v1/models")["data"]
                if d:
                    model = d[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(2)
        print("ready", round(time.time() - t0, 1), "s model=", model)
        if not model:
            return
        blocks = [b.strip() for b in open(CORPUS, encoding="utf-8").read().split("\n\n") if len(b.strip()) > 150]
        # warm-up (also measures chars per token)
        probe = build(blocks, 3000, 31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        print("cpt", round(cpt, 3), "warm tokens", u["prompt_tokens"])
        time.sleep(3)
        marks = {"baseline_start": int(time.time() * 1000)}
        time.sleep(3)
        marks["req_start"] = int(time.time() * 1000)
        prompt = build(blocks, int(16000 * cpt), 77)
        r0 = time.time()
        resp = post({"model": model, "messages": [{"role": "user", "content": prompt}],
                     "max_tokens": 64, "temperature": 1.0})
        r1 = time.time()
        marks["req_end"] = int(time.time() * 1000)
        us = resp["usage"]
        print("request wall", round(r1 - r0, 2), "s prompt_tokens", us["prompt_tokens"], "completion", us["completion_tokens"])
        time.sleep(2)
        marks["after"] = int(time.time() * 1000)
        json.dump(marks, open(os.path.join(HERE, "wddm-marks.json"), "w"), indent=1)
    finally:
        open(stop, "w").write("stop")
        try:
            if sp:
                sp.wait(timeout=5)
        except Exception:
            pass
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(4)
    # analyse samples
    if os.path.exists(csv) and os.path.exists(os.path.join(HERE, "wddm-marks.json")):
        marks = json.load(open(os.path.join(HERE, "wddm-marks.json")))
        rows = []
        for line in open(csv):
            p = line.strip().split(",")
            if len(p) == 3:
                rows.append((int(p[0]), float(p[1]), float(p[2])))
        def stats(a, b):
            s = [r for r in rows if a <= r[0] <= b]
            if not s:
                return None
            d = [x[1] for x in s]
            h = [x[2] for x in s]
            return dict(n=len(s), ded_med=round(statistics.median(d), 1), ded_max=round(max(d), 1),
                        shr_med=round(statistics.median(h), 1), shr_max=round(max(h), 1))
        print("samples", len(rows), "span", rows[0][0] if rows else 0, rows[-1][0] if rows else 0)
        print("baseline", stats(marks["baseline_start"], marks["req_start"]))
        print("request ", stats(marks["req_start"], marks["req_end"]))
        print("after   ", stats(marks["req_end"], marks["after"]))
        print("all     ", stats(0, 10**15))
    else:
        print("no samples/marks")
    print("--- log key lines ---")
    lines = open(log, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log) else []
    for l in lines:
        if any(k in l for k in ("prompt ", "borrows", "VRAM free", "WDDM", "budget", "expert cache", "batch:")):
            print("  " + l[:280])


if __name__ == "__main__":
    main()
