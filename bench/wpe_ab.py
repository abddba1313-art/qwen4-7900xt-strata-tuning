# -*- coding: utf-8 -*-
"""wpe_ab.py - A/B the STRATA_NH_WPE_ALL build (waves_per_eu(6) on every format/direction)
against the baseline exe, same config, same 46,900-token prompt, prefill only.

Arms:
  A : D:\\StrataSrc\\wpe-A-baseline.exe   (original nh_wpe: 6 only for !GU && Q2_0)
  B : D:\\StrataSrc\\build-tr24\\strata.exe (STRATA_NH_WPE_ALL=1: 6 everywhere)

Each arm: 3 rounds, fresh process per round, max_tokens 8, prefill line only.
"""
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_CFG = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
PORT = 8098
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"

ARMS = {
    "A": r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-b68.exe",
    "B": r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata-wpe.exe",
}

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


def wait_ready(timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            data = get("/v1/models")["data"]
            if data and "qwen4" in data[0]["id"].lower():
                return data[0]["id"]
        except Exception:
            pass
        time.sleep(5)
    return None


LINE_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)")


def real_prefill(lines):
    for ln in reversed(lines):
        m = LINE_RE.search(ln)
        if m and int(m.group(3)) > 20000:
            return m
    return None


def run_round(tag, exe, rnd, seed=11):
    cfg = json.loads(open(BASE_CFG, encoding="utf-8").read())
    cfg["exe"] = exe
    cfg["log"] = os.path.join(HERE, f"wpe-{tag}-{rnd}.engine.log")
    prof = os.path.join(HERE, f"profile-wpe-{tag}-{rnd}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    cfg["port"] = PORT
    p = os.path.join(HERE, f"wpe-{tag}-{rnd}.json")
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(cfg["log"]):
        os.remove(cfg["log"])
    lf = open(os.path.join(HERE, f"wpe-{tag}-{rnd}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", p, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = wait_ready()
        if not model:
            print(f"{tag}{rnd}: engine not ready", flush=True)
            return None
        probe = " ".join(para(random.Random(99), i) for i in range(40))
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        prompt = build_prompt(seed, 46900, cpt)
        t0 = time.time()
        post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8})
        wall = time.time() - t0
        lines = [ln for ln in open(cfg["log"], encoding="utf-8", errors="replace").read().splitlines()
                 if "generated in" in ln]
        mp = real_prefill(lines)
        if not mp:
            print(f"{tag}{rnd}: no prefill line", flush=True)
            return None
        print(f"{tag}{rnd}: prefill {int(mp.group(3))} tok {int(mp.group(4))} ms = "
              f"{float(mp.group(5)):.1f} tok/s  (wall {wall:.1f}s)", flush=True)
        return float(mp.group(5))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(12)


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    order = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B"]
    res = {"A": [], "B": []}
    for rnd in range(1, rounds + 1):
        for tag in order:
            for _ in range(90):
                if free_ram_gb() > 46:
                    break
                time.sleep(5)
            v = run_round(tag, ARMS[tag], rnd)
            if v:
                res[tag].append(v)
        print(f"-- after round {rnd}: " +
              " | ".join(f"{k} {[round(x,1) for x in v]}" for k, v in res.items()), flush=True)
    print("=== summary ===", flush=True)
    for k, v in res.items():
        if v:
            print(f"{k}: n={len(v)} mean={sum(v)/len(v):.1f} min={min(v):.1f} max={max(v):.1f}", flush=True)
    if res["A"] and res["B"]:
        a, b = sum(res["A"]) / len(res["A"]), sum(res["B"]) / len(res["B"])
        print(f"B/A = {b/a:.4f}  ({(b/a-1)*100:+.2f}%)", flush=True)


if __name__ == "__main__":
    main()