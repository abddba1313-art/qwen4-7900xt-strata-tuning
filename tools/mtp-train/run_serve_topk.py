# -*- coding: utf-8 -*-
"""run_serve_topk.py - collect (residual, top-20, sampled token) from the SERVED path.

The `generate` CLI answered a bare text fragment with a degenerate loop (3000 tokens, a handful of distinct
ids), which made those dumps useless for distillation.  The serve path applies the chat template and the
production sampler, so the answers - and the draft's residuals - look like what the engine actually serves.

    python run_serve_topk.py --out data/srv0.bin --port 8098
"""
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

HERE = r"D:\StrataSrc\mtp-train"
BASE = r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json"
PY = r"D:\Strata\app\control\python\python.exe"
SERVE = r"D:\Strata\app\control\strata.py"
LEARNED = r"D:\Strata\app\control\data\expert-profile-learned-strata-qwen4-gsq-iq3xxs-512k.bin"

QUESTIONS = [
    "用大约两千字解释 TCP 拥塞控制从慢启动到 BBR 的演进，每一步说明为什么需要它。",
    "写一篇关于锂离子电池衰减机理的技术说明，覆盖 SEI 生长、析锂、正极结构退化三类。",
    "详细说明分布式系统的 Raft 选主流程，包括任期、日志匹配、成员变更的边界情况。",
    "从编译器角度讲清楚 SSA 形式的构造与销毁，以及循环不变式外提怎么在 SSA 上做。",
    "解释债券久期与凸性的数学来源，并举一个利率上行 100bp 的数值例子。",
    "写一段关于中国宋代市舶司制度的历史综述，讲清其职能、税收与对海外贸易的影响。",
    "说明如何用 Rust 的所有权模型实现一个无锁队列，指出内存序上的关键点。",
    "分析一道随机过程的题：泊松过程叠加后的等待时间分布，并给出推导过程。",
    "写一份 Kubernetes 生产集群的容量规划方案，包含节点规格、调度策略与扩容阈值。",
    "解释蛋白质折叠预测里注意力机制的作用，以及 AlphaFold2 的 Evoformer 结构。",
]


def get(path, port, timeout=10):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as r:
        return json.loads(r.read())


def post(body, port, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else os.path.join(HERE, "data", "srv0.bin")
    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else 8098
    cfg = json.loads(open(BASE, encoding="utf-8").read())
    cfg["port"] = port
    cfg["args"][cfg["args"].index("--mtp") + 1] = r"D:\StrataModels\mtp\qwen4-rt-chain4b"
    log = os.path.join(HERE, "srv-topk.engine.log")
    cfg["log"] = log
    prof = os.path.join(HERE, "profile-srv-topk.bin")
    if os.path.exists(LEARNED):
        shutil.copyfile(LEARNED, prof)
    cfg["expert_profile_save"] = prof
    cfg.setdefault("env", {})["STRATA_MTP_TOPK"] = out
    cp = os.path.join(HERE, "srv-topk.json")
    json.dump(cfg, open(cp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(log):
        os.remove(log)
    if os.path.exists(out):
        os.remove(out)
    lf = open(os.path.join(HERE, "srv-topk.serve.log"), "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen([PY, SERVE, "serve", "--engine", "strata", "--config", cp, "--port", str(port)],
                            cwd=r"D:\Strata\app\control", stdout=lf, stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        model = None
        for _ in range(240):
            try:
                d = get("/v1/models", port)["data"]
                if d:
                    model = d[0]["id"]
                    break
            except Exception:
                pass
            time.sleep(5)
        if not model:
            print("serve did not come up", flush=True)
            return
        print("model", model, flush=True)
        for i, q in enumerate(QUESTIONS):
            r = post({"model": model, "messages": [{"role": "user", "content": q}],
                      "max_tokens": 2000, "temperature": 1.0}, port)
            u = r.get("usage", {})
            print(f"  q{i}: completion {u.get('completion_tokens')} tokens", flush=True)
        print("dump:", out, os.path.getsize(out) if os.path.exists(out) else "missing", flush=True)
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        lf.close()


if __name__ == "__main__":
    main()