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



def run_temp():
    tag = "T"
    for _ in range(120):
        if free_ram_gb() > 46:
            break
        time.sleep(5)
    print(f"free RAM before start: {free_ram_gb():.1f} GB", flush=True)
    cfg, log = make_cfg(tag)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, tag + ".serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cfg, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        if not wait_health():
            print("engine did not become healthy", flush=True)
            return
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
        rng0 = random.Random(99)
        probe = " ".join(para(rng0, i) for i in range(40))
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4, "temperature": 0.0})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        prompt = build_prompt(20261207, 46900, cpt)
        passage = "\n\n".join(para(random.Random(7), i) for i in range(90))
        for temp in (0.7, 0.0):
            time.sleep(2)
            r = post({"model": model, "temperature": temp, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8})
            print(f"T{temp}: R1 prompt_tokens={r['usage']['prompt_tokens']}", flush=True)
            time.sleep(2)
            r = post({"model": model, "temperature": temp, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64})
            print(f"T{temp}: R2 completion_tokens={r['usage']['completion_tokens']}", flush=True)
            time.sleep(2)
            t0 = time.time()
            r = post({"model": model, "temperature": temp, "max_tokens": 256,
                      "messages": [{"role": "user", "content": "Copy the passage below exactly. Output only the passage.\n\n" + passage}]})
            wall = time.time() - t0
            n = r["usage"]["completion_tokens"]
            print(f"T{temp}: copy {n} tok in {wall:.1f}s = {n/wall:.1f} tok/s end-to-end", flush=True)
        time.sleep(2)
        ss = speeds(log)
        for s in ss:
            print(f"LOG prompt={s['prompt']} prefill={s['prefill']} gen={s['gen']} decode={s['decode']} acc={s['acc']}/{s['drafts']}", flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(10)


if __name__ == "__main__":
    run_temp()
