# -*- coding: utf-8 -*-
"""A/B: engine 0.1.73 (PR7774 q4_lite, deployed) vs upstream v0.2.28 (engine 0.1.75).

Same config shape (MTP spec3, GSQ IQ3_XXS, k8v4, 512K), same synthetic ~46K prompt,
one fresh engine boot per arm. Speed = engine log line (prompt ... tok/s, generated ... tok/s).
The learned table is redirected to a temp copy so synthetic routing never pollutes it.
"""
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json.bak-pre-df2"
PROFILE_SRC = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
PROFILE_TMP = os.path.join(HERE, "profile-up0228.bin")
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
PORT = 8099

E73 = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata.exe"
E75 = r"D:\StrataSrc\dl-0228\Strata-0.2.28\dist\strata-windows-x64-hip\strata.exe"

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


def make_cfg(tag, exe, extra_env=None):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    log = os.path.join(HERE, tag + ".engine.log")
    cfg["exe"] = exe
    cfg["log"] = log
    cfg["expert_profile_save"] = PROFILE_TMP
    cfg["port"] = PORT
    if extra_env:
        cfg["env"].update(extra_env)
    args = cfg["args"]
    p = os.path.join(HERE, tag + ".json")
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    return p, log


def wait_health(timeout=900):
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


def prompt_lines(log):
    return [ln for ln in log_lines(log) if "prompt" in ln and "reused" in ln and "tok/s" in ln]


def run(tag, exe, seed, tok_target=46900, extra_env=None):
    print(f"=== {tag}  exe={exe} ===", flush=True)
    for _ in range(60):
        if free_ram_gb() > 48:
            break
        time.sleep(5)
    print(f"free RAM before start: {free_ram_gb():.1f} GB", flush=True)
    cfg, log = make_cfg(tag, exe, extra_env)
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
        if "qwen4" not in model.lower():
            print(f"{tag}: wrong listener on port {PORT}: model={model}", flush=True)
            return None
        rng0 = random.Random(99)
        probe = " ".join(para(rng0, i) for i in range(40))
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        prompt = build_prompt(seed, tok_target, cpt)
        t0 = time.time()
        r1 = post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8})
        print(f"{tag}: R1 prompt_tokens={r1['usage']['prompt_tokens']} wall={time.time() - t0:.1f}s", flush=True)
        time.sleep(2)
        t0 = time.time()
        r2 = post({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 64})
        print(f"{tag}: R2 wall={time.time() - t0:.1f}s completion_tokens={r2['usage']['completion_tokens']}", flush=True)
        time.sleep(2)
        lines = prompt_lines(log)
        for ln in lines[-2:]:
            print(f"{tag}: LOG {ln}", flush=True)
        return lines[-2:]
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(10)


def main():
    if os.path.exists(PROFILE_SRC) and not os.path.exists(PROFILE_TMP):
        shutil.copyfile(PROFILE_SRC, PROFILE_TMP)
    seed = 20261207
    order = (sys.argv[1] if len(sys.argv) > 1 else "73,75").split(",")
    arms = {"73": ("E73", E73, None), "75": ("E75", E75, None),
            "75n": ("E75n", E75, {"STRATA_GFX11_WMMA_DEFAULTS": "0"}),
            "75p": ("E75p", E75, {"STRATA_HIPBLASLT_TABLE": "off"})}
    for key in order:
        tag, exe, env = arms[key.strip()]
        run(tag, exe, seed, extra_env=env)


if __name__ == "__main__":
    main()