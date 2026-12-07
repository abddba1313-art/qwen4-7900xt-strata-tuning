# -*- coding: utf-8 -*-
"""A/B for the 512k-port work: prefill block-input taps, --lookup-chain K, layer-major prefill.

One fresh engine boot per arm; same synthetic ~46.9K prompt; speed from the engine log line
("strata serve: prompt N tokens = ... read in ... (X tok/s), M generated in ... (Y tok/s)").
Arms:
  A  base config (new exe: prefill block-input taps)
  B  base + --lookup-chain 3
  C  base + layer-major prefill envs
  D  C + --lookup-chain 3
Also runs a copy task (repeat a passage) on A and B to see chained-draft effect.
"""
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PROFILE_SRC = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
PROFILE_TMP = os.path.join(HERE, "profile-512kport.bin")
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
PORT = 8099

TEMPLATES = [
    "Clause {i}.1 specifies a tolerance of {a:.3f} millimeters under ambient load scenario {g}.",
    "Section {i}.2 records calibration constant {b} measured at {c} degrees Celsius.",
    "Paragraph {i}.3 assigns inspector {d} to verify bracket assembly {e} before shipment.",
    "Item {i}.4 notes that sample {f} passed the vibration sweep at {h} cycles per second.",
    "Note {i}.5 requires the logbook entry for unit {j} to be countersigned by the duty engineer.",
]


def para(rng, i):
    return " ".join(
        TEMPLATES[rng.randrange(5)].format(
            i=i, g=rng.choice("abcdefg"), a=rng.uniform(0.1, 9.9), b=rng.randint(1000, 9999),
            c=rng.randint(-40, 120), d=rng.randint(10, 99), e=rng.randint(100, 999),
            f=rng.randint(1000, 9999), h=rng.randint(20, 900), j=rng.randint(1, 60)))


def build_prompt(seed, tokens, cpt):
    rng = random.Random(seed)
    chars, out, total, i = int(tokens * cpt), [], 0, 0
    while total < chars:
        p = para(rng, i)
        out.append(p)
        total += len(p) + 2
        i += 1
    return "\n\n".join(out)[:int(tokens * 1.01 * cpt)]


def post(body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def free_ram_gb():
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB"],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return -1


def make_cfg(tag, extra_args=None, extra_env=None):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    log = os.path.join(HERE, tag + ".engine.log")
    cfg["log"] = log
    cfg["port"] = PORT
    cfg["expert_profile_save"] = PROFILE_TMP
    if extra_env:
        cfg.setdefault("env", {}).update(extra_env)
    if extra_args:
        cfg["args"].extend(extra_args)
    p = os.path.join(HERE, tag + ".json")
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    return p, log


def wait_health(timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            get("/health", 5)
            return True
        except Exception:
            time.sleep(5)
    return False


def log_lines(log):
    try:
        return open(log, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return []


SPEED_RE = re.compile(r"prompt (\d+) tokens = .*?read in \d+ ms \(([\d.]+) tok/s\), (\d+) generated in \d+ ms \(([\d.]+) tok/s\).*?drafts accepted (\d+) of (\d+)")


def speeds(log):
    out = []
    for ln in log_lines(log):
        m = SPEED_RE.search(ln)
        if m:
            out.append(dict(prompt=int(m.group(1)), prefill=float(m.group(2)),
                            gen=int(m.group(3)), decode=float(m.group(4)),
                            acc=int(m.group(5)), drafts=int(m.group(6))))
    return out


def copy_task(model, passage):
    body = {"model": model,
            "messages": [{"role": "user",
                          "content": "Copy the passage below exactly. Output only the passage.\n\n" + passage}],
            "max_tokens": 256}
    t0 = time.time()
    r = post(body)
    return time.time() - t0, r["usage"]["completion_tokens"]


def run(tag, seed, extra_args=None, extra_env=None, copy=False, tok_target=46900):
    print(f"=== {tag} args={extra_args} env={extra_env} ===", flush=True)
    for _ in range(120):
        if free_ram_gb() > 46:
            break
        time.sleep(5)
    print(f"free RAM before start: {free_ram_gb():.1f} GB", flush=True)
    cfg, log = make_cfg(tag, extra_args, extra_env)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, tag + ".serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cfg, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        if not wait_health():
            print(f"{tag}: engine did not become healthy", flush=True)
            for ln in log_lines(log)[-15:]:
                print("  " + ln, flush=True)
            return None
        model = None
        for _ in range(180):
            try:
                data = get("/v1/models")["data"]
                if data:
                    model = data[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(5)
        if not model:
            print(f"{tag}: no model listed", flush=True)
            return None
        rng0 = random.Random(99)
        probe = " ".join(para(rng0, i) for i in range(40))
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        prompt = build_prompt(seed, tok_target, cpt)
        t0 = time.time()
        r1 = post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8})
        print(f"{tag}: R1 prompt_tokens={r1['usage']['prompt_tokens']} wall={time.time()-t0:.1f}s", flush=True)
        time.sleep(2)
        t0 = time.time()
        r2 = post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64})
        print(f"{tag}: R2 wall={time.time()-t0:.1f}s completion_tokens={r2['usage']['completion_tokens']}", flush=True)
        if copy:
            rng1 = random.Random(7)
            passage = "\n\n".join(para(rng1, i) for i in range(90))
            time.sleep(2)
            wall, n = copy_task(model, passage)
            print(f"{tag}: copy wall={wall:.1f}s completion_tokens={n} ({n/wall:.1f} tok/s end-to-end)", flush=True)
        time.sleep(2)
        ss = speeds(log)
        for s in ss:
            print(f"{tag}: LOG prompt={s['prompt']} prefill={s['prefill']} tok/s gen={s['gen']} decode={s['decode']} tok/s acc={s['acc']}/{s['drafts']}", flush=True)
        for ln in log_lines(log):
            if "lookup chain" in ln:
                print(f"{tag}: {ln}", flush=True)
        return ss
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(10)



STOCK = r"D:\StrataModels\dflash2\qwen4-35b-a3b-dflash2.q4_0-selq4.pack"
CF = r"D:\StrataModels\dflash2\cf-drafter\qwen4-cf-dflash2.q4_0-selq4.pack"

def code_prompt(chars):
    out=[]; n=0; i=0
    while n < chars:
        s = ("def compute_%d(x, y, scale=%d):\n"
             "    value = x * %d + y * %d\n"
             "    if value > %d:\n"
             "        return value - %d\n"
             "    return value + scale\n\n") % (i, i % 97 + 1, i % 31 + 2, i % 17 + 3, i * 7 % 1000, i % 13)
        out.append(s); n += len(s); i += 1
    return "".join(out)[:chars]

def run_cf(tag, pack, temp, mode, spec="4"):
    trace = os.path.join(HERE, tag + ".trace")
    if os.path.exists(trace): os.remove(trace)
    env = {"STRATA_SPEC_TRACE": trace}
    for _ in range(120):
        if free_ram_gb() > 46: break
        time.sleep(5)
    cfgp, log = make_cfg(tag, None, env)
    cfg = json.load(open(cfgp, encoding="utf-8"))
    a = cfg["args"]
    for i in range(len(a) - 1):
        if a[i] == "--draft-model": a[i+1] = pack
        if a[i] == "--spec": a[i+1] = spec
    json.dump(cfg, open(cfgp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log): os.remove(log)
    lf = open(os.path.join(HERE, tag + ".serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cfgp, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        if not wait_health():
            print(tag, "no health"); return
        model = None
        for _ in range(180):
            try:
                d = get("/v1/models")["data"]
                if d: model = d[0]["id"]; break
            except Exception: pass
            time.sleep(5)
        probe = " ".join(para(random.Random(99), i) for i in range(40))
        cpt = len(probe) / post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4, "temperature": 0.0})["usage"]["prompt_tokens"]
        prompt = build_prompt(20261207, 46900, cpt) if mode == "prose" else code_prompt(int(46900 * cpt))
        post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8, "temperature": temp})
        for i in range(3):
            time.sleep(1)
            post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 256, "temperature": temp})
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], creationflags=subprocess.CREATE_NO_WINDOW, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close(); time.sleep(10)
    rows=[]
    for ln in open(trace, encoding="utf-8", errors="replace"):
        f=ln.split()
        if f and f[0]=="R":
            try: rows.append((int(f[2]), int(f[3]), float(f[5])))
            except Exception: pass
    dec=rows[2:]
    ms=sum(r[2] for r in dec); tok=sum(1+r[1] for r in dec)
    print(f"{tag}: win={len(dec)} meanT={sum(r[0] for r in dec)/max(len(dec),1):.2f} meanA={sum(r[1] for r in dec)/max(len(dec),1):.2f} meanMs={ms/max(len(dec),1):.2f} tok/s={1000*tok/ms if ms else 0:.1f}", flush=True)


if __name__ == "__main__":
    run_cf("C6p", CF, 1.0, "prose", "6")
    run_cf("C6c", CF, 1.0, "code", "6")
