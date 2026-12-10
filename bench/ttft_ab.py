# -*- coding: utf-8 -*-
"""ttft_ab.py - time to first token on a multi-turn conversation, production config vs extra prompt cache.

The realistic TTFT case is not the first request: it is turn 2..N of one conversation, where the client resends
the history.  What that costs is decided by how far back the engine must re-read to find a checkpoint
(--prompt-cache, --prompt-cache-every, --prompt-cache-tail).  Turn 1 is measured too, as the reference.

usage: ttft_ab.py [extra args for arm B...]
"""
import json, os, pathlib, socket, subprocess, sys, time, urllib.request

HERE = pathlib.Path(r"D:\Strata\_tests\up0228")
ENG = pathlib.Path(r"D:\Strata\engine-qwen4-0.1.73-q4lite")
ROOT = pathlib.Path(r"D:\Strata")
PY = ROOT / "app" / "control" / "python" / "python.exe"
CTL = ROOT / "app" / "control" / "strata.py"
CFG = pathlib.Path(r"D:\Strata\strata-qwen4-gsq-iq3xxs-512k-uncensored.json")
PORT = 8099
extra_b = sys.argv[1:]

# a long history: ~24,000 Chinese characters (about the same number of tokens)
para = ("本地推理引擎的首字延迟由两部分组成，一部分是重新计算，另一部分是算得慢。"
        "前者可以把秒级降到毫秒级，后者只能省掉两三成。所以顺序是先保证缓存命中，再去调预填充的吞吐。")
HIST = (para * 300)[:24000]


def start(cfg_path, port, tag):
    cfg = json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    env = dict(os.environ)
    env["PATH"] = str(ENG / "rocm" / "bin") + os.pathsep + env.get("PATH", "")
    env.update(cfg.get("env", {}))
    env["STRATA_HIP_WMMA"] = "0"
    args = [str(PY), str(CTL), "serve", "--engine", "strata", "--config", str(cfg_path), "--port", str(port)]
    log = open(HERE / f"ttft-{tag}.serve.log", "w", encoding="utf-8", errors="replace")
    p = subprocess.Popen(args, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 300:
        if p.poll() is not None:
            raise RuntimeError(f"server exited rc={p.returncode}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2):
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                    if r.status == 200:
                        return p, time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("server did not come up")


def ask(messages, port, max_tokens=8):
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": max_tokens,
                       "temperature": 0, "stream": True,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                if first is None:
                    first = time.time() - t0
    return first, time.time() - t0


def run(tag, cfg_path, port):
    p, up = start(cfg_path, port, tag.replace(" ", ""))
    try:
        msgs = [{"role": "user", "content": HIST}]
        f1, t1 = ask(msgs, port)
        msgs.append({"role": "assistant", "content": "明白了，继续说。"})
        msgs.append({"role": "user", "content": "请把上面这段的意思用一句话说清楚。"})
        f2, t2 = ask(msgs, port)
        # a third turn: the history grew by the two turns above
        msgs.append({"role": "assistant", "content": "首字延迟的瓶颈在重算与吞吐。"})
        msgs.append({"role": "user", "content": "再短一点。"})
        f3, t3 = ask(msgs, port)
        # turn 4: the client EDITS its last message (Cherry Studio's edit-and-resend): same history up to the
        # last turn, then a different tail - the engine must re-read from the nearest checkpoint before the change
        edit = msgs[:-1] + [{"role": "user", "content": "再短一点，只留一句。"}]
        f4, t4 = ask(edit, port)
        # turn 5: a brand-new, short conversation (nothing parked to resume)
        fresh = [{"role": "user", "content": "用一句话说明什么是首字延迟。"}]
        f5, t5 = ask(fresh, port)
        print(f"{tag}: up {up:.1f}s | t1 {f1:.2f}s | t2(resume) {f2:.2f}s | t3 {f3:.2f}s | "
              f"t4(edit) {f4:.2f}s | t5(new) {f5:.2f}s", flush=True)
        return f1, f2, f3, f4, f5
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        time.sleep(3)


a = run("A", r"D:\Strata\_ttft_A.json", 8099)
if "--skip-b" not in sys.argv:
    b = run("B", r"D:\Strata\_ttft_B.json", 8098)
    print(f"resume {a[1]:.2f}->{b[1]:.2f}s | edit {a[3]:.2f}->{b[3]:.2f}s | new {a[4]:.2f}->{b[4]:.2f}s")