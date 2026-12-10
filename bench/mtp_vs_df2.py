# -*- coding: utf-8 -*-
"""mtp_vs_df2.py - uncensored profile: MTP (current) vs DFlash2 (the code profile's drafter).

Same pack, same 46,900-token prompt, same exe. Measures prefill (must not regress) and decode.
Does NOT touch the production json: each arm gets its own temp config.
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
PORT = 8096
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"
DF2 = r"D:\StrataModels\dflash2\cf-drafter\qwen4-cf-dflash2.q4_0-selq4.pack"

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


def make_cfg(arm):
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    a = cfg["args"]
    if arm == "df2":
        if "--mtp" in a:
            i = a.index("--mtp")
            del a[i:i + 2]
        i = a.index("--spec")
        a[i + 1] = "6"
        a += ["--draft", "dflash2", "--draft-model", DF2,
              "--draft-fallback", "none", "--draft-conf", "0.0",
              "--draft-tap", "block-input",
              "--mtp-draft-vocab", r"D:\StrataModels\dflash2\qwen4-draft_vocab.bin"]
    cfg["args"] = a
    return cfg


def run_arm(arm, rounds=2):
    vals = []
    for rnd in range(1, rounds + 1):
        cfg = make_cfg(arm)
        log = os.path.join(HERE, f"mv-{arm}-{rnd}.engine.log")
        cfg["log"] = log
        cfg["port"] = PORT
        prof = os.path.join(HERE, f"profile-mv-{arm}-{rnd}.bin")
        if os.path.exists(LEARNED):
            shutil.copyfile(LEARNED, prof)
        cfg["expert_profile_save"] = prof
        p = os.path.join(HERE, f"mv-{arm}-{rnd}.json")
        json.dump(cfg, open(p, "w", encoding="utf-8"), ensure_ascii=False)
        if os.path.exists(log):
            os.remove(log)
        lf = open(os.path.join(HERE, f"mv-{arm}-{rnd}.serve.log"), "w", encoding="utf-8", buffering=1)
        proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", p, "--port", str(PORT)],
                                cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            model = wait_ready()
            if not model:
                print(f"{arm}{rnd}: not ready", flush=True)
                continue
            probe = " ".join(para(random.Random(99), i) for i in range(40))
            u = post({"model": model, "messages": [{"role": "user", "content": probe}], "max_tokens": 4})["usage"]
            cpt = len(probe) / u["prompt_tokens"]
            prompt = build_prompt(11, 46900, cpt)
            t0 = time.time()
            r = post({"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": 256, "temperature": 1.0})
            wall = time.time() - t0
            lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
                     if "generated in" in l and "drafts accepted" in l]
            mp = None
            for ln in reversed(lines):
                m = LINE_RE.search(ln)
                if m and int(m.group(3)) > 20000:
                    mp = m
                    break
            m = LINE_RE.search(lines[-1]) if lines else None
            if not m:
                print(f"{arm}{rnd}: unparsed", flush=True)
                continue
            pf = float(mp.group(5)) if mp else 0.0
            gen, tps, acc, tot = int(m.group(6)), float(m.group(8)), int(m.group(9)), int(m.group(10))
            print(f"{arm}{rnd}: prefill {pf:.1f} tok/s | decode {tps:.1f} tok/s "
                  f"({gen} tok) | acc {acc}/{tot} = {100.0*acc/max(1,tot):.1f}% | wall {wall:.1f}s", flush=True)
            vals.append((pf, tps, acc, tot))
        finally:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            lf.close()
            time.sleep(12)
    return vals


def main():
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    res = {}
    arms = sys.argv[2].split(",") if len(sys.argv) > 2 else ["mtp", "df2"]
    for arm in arms:
        print(f"=== {arm} ===", flush=True)
        res[arm] = run_arm(arm, rounds)
    print("\n=== summary ===", flush=True)
    for arm, vals in res.items():
        if vals:
            pf = [v[0] for v in vals]
            tps = [v[1] for v in vals]
            print(f"{arm}: prefill mean {sum(pf)/len(pf):.1f} | decode mean {sum(tps)/len(tps):.1f}", flush=True)
    if res.get("mtp") and res.get("df2"):
        a = sum(v[1] for v in res["mtp"]) / len(res["mtp"])
        b = sum(v[1] for v in res["df2"]) / len(res["df2"])
        pa = sum(v[0] for v in res["mtp"]) / len(res["mtp"])
        pb = sum(v[0] for v in res["df2"]) / len(res["df2"])
        print(f"decode df2/mtp = {b/a:.4f} ({(b/a-1)*100:+.2f}%)", flush=True)
        print(f"prefill df2/mtp = {pb/pa:.4f} ({(pb/pa-1)*100:+.2f}%)", flush=True)


if __name__ == "__main__":
    main()