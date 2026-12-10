# -*- coding: utf-8 -*-
"""realprobe.py - MTP draft acceptance on REAL Chinese technical text.

The §93 sweep used synthetic English clause templates. This one uses 21,097 chars of real
Chinese technical discussion harvested from longctx-proxy session snapshots (the assistant-side
text the user actually reads), plus the user's own short questions from this session.

Why it matters: acceptance is decided by content type (prose vs code vs short Q&A), and the
synthetic corpus may flatter or punish MTP in ways real text does not.
"""
import glob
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
CORPUS = os.path.join(HERE, "corpus", "real_zh.txt")

# the user's own wording from this session - short-question arm
QUESTIONS = [
    "预填充和 decode 必须用同一条路径吗？",
    "看来只有自己训练更高效的 dflash2 或者 mtp 这一条路了",
    "租个高效的服务器跑几个小时要多少钱？是不是更划算？",
    "先预测训练顺利的成果 decode 能到多少？",
    "叙述性长文本生成是什么",
    "彻底没招了 还有训练mtp的必要吗？",
    "我刚试了一下 code 版本 速度并不快",
    "这方子有没有问题，帮我核一下四查十对",
    "把上面所有轮次对话给我说人话总结",
    "把 spec 扫描结果记进档",
]

LINE_RE = re.compile(
    r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\), "
    r"(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)")


def get(p, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{p}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, timeout=1800):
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


def load_corpus():
    t = open(CORPUS, encoding="utf-8").read()
    blocks = [b.strip() for b in t.split("\n\n") if len(b.strip()) > 150]
    return blocks


def build(blocks, target_chars, seed=7):
    """Assemble roughly target_chars of real text; wrap around if the corpus is shorter."""
    rng = random.Random(seed)
    order = blocks[:]
    rng.shuffle(order)
    out, i = [], 0
    while sum(len(x) + 2 for x in out) < target_chars:
        out.append(order[i % len(order)])
        i += 1
    return "\n\n".join(out)[:target_chars]


def start(cfg_path):
    lf = open(os.path.join(HERE, "rp-serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cfg_path,
                             "--port", str(PORT)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    return proc, lf


def parse_log(log):
    lines = [l for l in open(log, encoding="utf-8", errors="replace").read().splitlines()
             if "generated in" in l and "drafts accepted" in l]
    out = []
    for l in lines:
        m = LINE_RE.search(l)
        if m:
            out.append(dict(pf=float(m.group(5)), gen=int(m.group(6)), tps=float(m.group(8)),
                            acc=int(m.group(9)), tot=int(m.group(10))))
    return out


def main():
    blocks = load_corpus()
    total = sum(len(b) for b in blocks)
    print(f"corpus: {len(blocks)} blocks, {total} chars", flush=True)

    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["port"] = PORT
    log = os.path.join(HERE, "rp.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, "profile-rp.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    cp = os.path.join(HERE, "rp.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)

    proc, lf = start(cp)
    arms = []
    try:
        model = wait_ready()
        if not model:
            print("engine not ready", flush=True)
            return
        # warmup / char-per-token calibration on real text
        probe = build(blocks, 3000, seed=31)
        u = post({"model": model, "messages": [{"role": "user", "content": probe}],
                  "max_tokens": 4})["usage"]
        cpt = len(probe) / u["prompt_tokens"]
        print(f"calibration: {len(probe)} chars = {u['prompt_tokens']} tok -> {cpt:.2f} char/tok", flush=True)

        plan = [
            ("Q-short", None, 12),      # user's own short questions, concatenated
            ("zh-8K",   8_000,  12),
            ("zh-21K",  total,  12),
            ("zh-47K",  int(46_900 * cpt), 12),
        ]
        for name, chars, n in plan:
            if name == "Q-short":
                prompt = "\n".join(f"用户：{q}" for q in QUESTIONS) + "\n\n请逐条回答。"
            else:
                prompt = build(blocks, chars)
            r = post({"model": model, "messages": [{"role": "user", "content": prompt}],
                      "max_tokens": n * 20, "temperature": 1.0})
            us = r["usage"]
            time.sleep(1)
        time.sleep(2)
        recs = parse_log(log)
        # match by request order (4 requests issued)
        names = [p[0] for p in plan]
        for nm, rec in zip(names, recs):
            acc, tot = rec["acc"], rec["tot"]
            steps = max(1, rec["gen"] - acc)
            print(f"{nm:9s} prompt {rec['pf']:6.0f} tok/s | decode {rec['tps']:6.1f} tok/s | "
                  f"acc {acc}/{tot} = {100.0*acc/max(1,tot):5.1f}% | {rec['gen']/steps:.2f} tok/step",
                  flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()


if __name__ == "__main__":
    main()