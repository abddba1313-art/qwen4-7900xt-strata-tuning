# -*- coding: utf-8 -*-
"""spec_scan.py - spec length x drafter sweep on the uncensored profile.

Question: the spec=4 default was set when MTP acceptance was 45%; after the 12-07 drafter
brought it to 63%, is 4 still the best window? Also: does DFlash2 prefer a different length
than MTP on the same content?

Each arm: same pack, same 46,900-token prompt, 256 generated, temp 1.0, STRATA_SPEC_COST=0
(fixed window, so the sweep measures `--spec` itself and not the cost policy).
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
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
PORT = 8095
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
DF2 = r"D:\StrataModels\dflash2\cf-drafter\qwen4-cf-dflash2.q4_0-selq4.pack"
VOCAB = r"D:\StrataModels\dflash2\qwen4-draft_vocab.bin"

TEMPLATES = [
    "Clause {i}.1 specifies a tolerance of {a:.3f} millimeters under ambient load scenario {g}.",
    "Section {i}.2 records calibration constant {b} measured at {c} degrees Celsius.",
    "Paragraph {i}.3 assigns inspector {d} to verify bracket assembly {e} before shipment.",
    "Item {i}.4 notes that sample {f} passed the vibration sweep at {h} cycles per second.",
    "Note {i}.5 requires the logbook entry for unit {j} to be countersigned by the duty engineer.",
]


def para(rng, i):
    return " ".join(TEMPLATES[rng.randrange(5)].format(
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


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=3600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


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
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")


def make_cfg(drafter, spec):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    a = cfg["args"]
    i = a.index("--spec")
    a[i + 1] = str(spec)
    if drafter == "df2":
        if "--mtp" in a:
            j = a.index("--mtp")
            del a[j:j + 2]
        a += ["--draft", "dflash2", "--draft-model", DF2,
              "--draft-fallback", "none", "--draft-conf", "0.0",
              "--draft-tap", "block-input", "--mtp-draft-vocab", VOCAB]
    env = cfg.get("env") or {}
    env["STRATA_SPEC_COST"] = "0"          # fixed window: measure --spec itself
    cfg["env"] = env
    return cfg


def run_arm(drafter, spec, rnd=1):
    tag = f"{drafter}{spec}"
    cfg = make_cfg(drafter, spec)
    log = os.path.join(HERE, f"ss-{tag}.engine.log")
    cfg["log"] = log
    cfg["port"] = PORT
    prof = os.path.join(HERE, f"profile-ss-{tag}.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    p = os.path.join(HERE, f"ss-{tag}.json")
    json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    lf = open(os.path.join(HERE, f"ss-{tag}.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", p, "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = wait_ready()
        if not model:
            print(f"{tag}: not ready", flush=True)
            return None
        probe = " ".join(para(random.Random(99), i) for i in range(40))
        u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        prompt = build_prompt(11, 46900, cpt)
        post({"model": model, "messages": [{"role": "user", "content": prompt}],
              "max_tokens": 256, "temperature": 1.0})
        lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                 if "generated in" in l and "drafts accepted" in l]
        m = LINE_RE.search(lines[-1]) if lines else None
        if not m:
            print(f"{tag}: unparsed", flush=True)
            return None
        pf = 0.0
        for ln in reversed(lines):
            mp = LINE_RE.search(ln)
            if mp and int(mp.group(3)) > 20000:
                pf = float(mp.group(5))
                break
        gen, tps = int(m.group(6)), float(m.group(8))
        acc, tot = int(m.group(9)), int(m.group(10))
        steps = max(1, gen - acc)
        tpstep = gen / steps
        print(f"{tag}: spec {spec} | decode {tps:.1f} tok/s | acc {acc}/{tot} = {100.0*acc/max(1,tot):.1f}% "
              f"| {tpstep:.2f} tok/step | prefill {pf:.0f}", flush=True)
        return (tag, tps, acc, tot, tpstep, pf)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()
        time.sleep(12)


def main():
    plan = []
    for d in ("mtp", "df2"):
        for s in (3, 4, 5, 6):
            plan.append((d, s))
    if len(sys.argv) > 1:
        plan = []
        for a in sys.argv[1].split(","):
            d = a.rstrip("0123456789")
            plan.append((d, int(a[len(d):])))
    res = []
    for d, s in plan:
        r = run_arm(d, s)
        if r:
            res.append(r)
    print("\n=== summary (decode tok/s, acceptance, tok/step) ===", flush=True)
    for tag, tps, acc, tot, ts, pf in res:
        print(f"{tag:7s} {tps:7.1f} tok/s  acc {100.0*acc/max(1,tot):5.1f}%  {ts:.2f} tok/step  prefill {pf:.0f}", flush=True)
    if res:
        best = max(res, key=lambda x: x[1])
        print(f"\nbest: {best[0]} {best[1]:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()