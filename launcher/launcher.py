"""Strata 统一启动器：选配置、起服务、看日志。配置从 D:\\Strata\\strata-*.json 自动发现。"""
import json
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\Strata")
CONTROL = ROOT / "app" / "control"
PY = CONTROL / "python" / "python.exe"
LOG = ROOT / "launcher-live.log"


def configs():
    """[(显示名, 路径)]：读 --max-context 和 rope-scale，起不来就只显示文件名。"""
    out = []
    # 与 setup.model_config_files / strata_mcp 一致：.shared-settings.json 是网页聊天的共享设置
    # 存档（POST /settings 落盘），匹配 strata-*.json 但不是配置（无 exe/args），不该进可选列表。
    for p in sorted(p for p in ROOT.glob("strata-*.json")
                    if not p.name.endswith(".shared-settings.json")):
        try:
            a = json.loads(p.read_text(encoding="utf-8"))["args"]
            ctx = int(a[a.index("--max-context") + 1])
            rope = a[a.index("--rope-scale") + 1] if "--rope-scale" in a else None
            name = f"{ctx // 1024}K" + (f"  (yarn x{rope})" if rope else "  (原生)")
        except (ValueError, KeyError, OSError):
            name = "?"
        out.append((f"{name}   {p.stem}", p))
    return out


WARMUP_PROMPT = ("这是启动预热请求，仅用于触发首次内核编译与自适应调优，不需要真正回答。" * 10)  # ~400 tok


def warmup_body(model):
    # enable_thinking 走 chat_template_kwargs 是 serve 端约定（frontend.py:553），
    # 同时绕开 .shared-settings.json 里的 reasoning_effort（with_shared 只在请求没带时填）
    return json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": WARMUP_PROMPT}],
        "max_tokens": 8,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")


def warmup(port, model, stop, deadline=1800):
    """服务起来后打一发 ~400 token / max_tokens=8 / 关 thinking 的请求，
    吃掉首次 HIP 内核编译 + autotune 的一次性代价。引擎没就绪（连不上 / 503 / 409）
    就每 5 秒重试。返回 (ok, 一句话结果)。"""
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    body = warmup_body(model)
    t0, last = time.time(), "未发出"
    while time.time() - t0 < deadline and not stop.is_set():
        try:
            req = urllib.request.Request(url, data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=600) as r:  # svc.load() 会等引擎装载，read 放宽到 10 分钟
                d = json.loads(r.read().decode("utf-8"))
            u = d.get("usage", {})
            return True, (f"prompt {u.get('prompt_tokens', '?')} tok / "
                          f"gen {u.get('completion_tokens', '?')} tok，{time.time() - t0:.1f}s")
        except urllib.error.HTTPError as e:
            if e.code not in (409, 503):  # 只有 ModelBusy/EngineStarting 值得等，其余 4xx 是请求本身写错
                return False, f"HTTP {e.code}: {e.read()[:160].decode('utf-8', 'replace')}"
            last = f"HTTP {e.code}"
        except (urllib.error.URLError, ConnectionError, OSError) as e:
            last = str(getattr(e, "reason", e))[:120]  # 端口还没绑定
        stop.wait(5)
    return False, "已取消" if stop.is_set() else f"超时 {deadline}s，最后错误：{last}"


def command(cfg, port):
    # 走 strata.py：它在导入任何重模块前 handover 到 `strata update` 装的新控制面。
    # 直接跑 serve/server.py 会一直用 app/control 里那份旧的（曾是 0.1.47 配 0.1.57 引擎）。
    return [str(PY), str(CONTROL / "strata.py"), "serve", "--engine", "strata",
            "--config", str(cfg), "--port", str(port)]


def engine_env(ple_guard):
    """服务进程（含其引擎子进程）的环境变量。
    ple_guard=True → 注入 STRATA_PLE_BATCH=0：阻断上游 #3431（gfx1100 + Windows HIP，
    批量 PLE 块约 1/8 次启动让 >64-token 的 prompt 整场静默读错，日志无异常）。
    serve 起引擎用 env=dict(os.environ) 起步（server.py:3352），handover 也原样带 env
    （handover.py:_child_env 只删 PYTHON* 键），七份 json 的 env 块均未设此键、不会覆盖。
    代价（#3431 作者实测）：短 prompt 读速约 -6~12%，decode 不动。"""
    env = dict(os.environ)
    if ple_guard:
        env["STRATA_PLE_BATCH"] = "0"
    else:
        env.pop("STRATA_PLE_BATCH", None)  # 勾掉 = 回到出厂默认（该路径开）
    return env


class App:
    def __init__(self, root):
        self.root = root
        self.proc = None
        self.pos = 0
        self.warm_stop = None   # 每次启动一个新的 Event，旧的预热线程靠它终止
        self.warm_state = None  # None / "run" / "ok" / "fail"
        self.ready_line = ""
        root.title("Strata 启动器")
        root.geometry("900x560")

        top = tk.Frame(root)
        top.pack(fill="x", padx=10, pady=(10, 4))

        self.items = configs()
        self.box = tk.Listbox(top, height=len(self.items) or 1, exportselection=False)
        for name, _ in self.items:
            self.box.insert("end", name)
        if self.items:
            self.box.selection_set(0)
        self.box.pack(side="left", fill="x", expand=True)

        side = tk.Frame(top)
        side.pack(side="right", padx=(10, 0))
        tk.Label(side, text="端口").pack(anchor="w")
        self.port = tk.Entry(side, width=8)
        self.port.insert(0, "8080")
        self.port.pack(anchor="w", pady=(0, 6))
        self.start_btn = tk.Button(side, text="启动", width=8, command=self.start)
        self.start_btn.pack(pady=2)
        self.stop_btn = tk.Button(side, text="停止", width=8, command=self.stop, state="disabled")
        self.stop_btn.pack(pady=2)
        self.warm_var = tk.BooleanVar(value=True)
        tk.Checkbutton(side, text="启动后自动预热", variable=self.warm_var).pack(anchor="w")
        # #3431：gfx1100+Windows 批量 PLE 块约 1/8 次启动静默读错长 prompt；勾上=注入 STRATA_PLE_BATCH=0 阻断
        self.ple_var = tk.BooleanVar(value=False)   # 0.1.73 自带 #3431 根因修复（generate.cpp 的栈隔离默认开）
        tk.Checkbutton(side, text="防 #3431 静默读错（0.1.73 已修，默认关；开了预填慢 20%）", variable=self.ple_var).pack(anchor="w")

        self.status = tk.Label(root, text="未运行", anchor="w", fg="#444")
        self.status.pack(fill="x", padx=10)

        self.text = tk.Text(root, wrap="none", bg="#111", fg="#ddd", insertbackground="#ddd")
        self.text.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(300, self.poll)

    def log(self, s):
        self.text.insert("end", s)
        self.text.see("end")

    def start(self):
        sel = self.box.curselection()
        if not sel or not self.items:
            return
        cfg = self.items[sel[0]][1]
        try:
            port = int(self.port.get())
        except ValueError:
            self.log("端口必须是数字\n")
            return
        LOG.write_text("", encoding="utf-8")
        self.pos = 0
        self.logf = open(LOG, "w", encoding="utf-8", errors="replace")
        # 无窗口、独立进程组：停止时用 taskkill /T 才能连引擎一起收掉
        ple = self.ple_var.get()
        self.proc = subprocess.Popen(command(cfg, port), cwd=str(CONTROL), env=engine_env(ple),
                                     stdout=self.logf, stderr=subprocess.STDOUT,
                                     creationflags=subprocess.CREATE_NO_WINDOW)
        self.log(f"[#3431 防护] STRATA_PLE_BATCH={'0（已开）' if ple else '默认（该路径仍开批量 PLE）'}\n")
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.config(text=f"启动中… {cfg.name}  端口 {port}", fg="#0a6")
        self.ready_line = ""
        self.warm_state = None
        if self.warm_var.get():
            try:  # model_name 只用于请求体，缺了也不影响（serve 单驻模型，认当前槽位）
                model = json.loads(cfg.read_text(encoding="utf-8")).get("model_name", "")
            except (OSError, ValueError):
                model = ""
            self.warm_stop = threading.Event()
            self.warm_state = "run"
            threading.Thread(target=self._warmup, args=(port, model, self.warm_stop),
                             daemon=True).start()

    def _warmup(self, port, model, stop):
        ok, msg = warmup(port, model, stop)
        self.root.after(0, lambda: self._warm_done(ok, msg, stop))

    def _warm_done(self, ok, msg, stop):
        if stop is not self.warm_stop:  # 停止/重启后迟到的旧线程结果，丢弃
            return
        self.log(f"\n[预热{'OK' if ok else '失败'}] {msg}\n")
        self.warm_state = "ok" if ok else "fail"
        self._status()

    def _status(self):
        if not self.ready_line:  # 还没到 ready，别覆盖“启动中/失败”
            return
        suf = {"run": "  — 预热中…", "ok": "  — 已预热", "fail": "  — 预热失败"}.get(self.warm_state, "")
        self.status.config(text=f"运行中 — {self.ready_line}{suf}",
                           fg="#b60" if self.warm_state == "fail" else "#080")

    def poll(self):
        if self.proc is not None and LOG.exists():
            with open(LOG, "r", encoding="utf-8", errors="replace") as f:
                f.seek(self.pos)
                chunk = f.read()
                self.pos = f.tell()
            if chunk:
                self.log(chunk)
                if "ready: http" in chunk:
                    self.ready_line = chunk[chunk.index("ready: http"):].split("\n")[0]
                    self._status()
                elif "not be ready" in chunk or "already in use" in chunk:
                    self.status.config(text="启动失败，见日志", fg="#b00")
        if self.proc is not None and self.proc.poll() is not None:
            if self.stop_btn["state"] == "normal":
                self.log(f"\n[进程已退出，返回码 {self.proc.returncode}]\n")
            self._reset()
        self.root.after(300, self.poll)

    def stop(self):
        # 服务进程会再拉起引擎子进程，只杀父进程会留下孤儿（本次排障踩过）
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                       creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.log("\n[已停止]\n")
        self._reset()

    def _reset(self):
        self.proc = None
        if self.warm_stop is not None:  # 服务停了/进程退了，预热线程没必要再等
            self.warm_stop.set()
            self.warm_stop = None
        self.warm_state = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        if self.status.cget("fg") != "#b00":
            self.status.config(text="未运行", fg="#444")

    def close(self):
        if self.proc is not None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                           creationflags=subprocess.CREATE_NO_WINDOW,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.root.destroy()


def selftest():
    items = configs()
    assert items, "没有发现任何 strata-*.json"
    for name, p in items:
        assert p.is_file() and "K" in name, name
    cmd = command(items[0][1], 8080)
    assert cmd[0].endswith("python.exe") and "--port" in cmd and "8080" in cmd
    b = json.loads(warmup_body("m").decode("utf-8"))
    assert b["max_tokens"] == 8 and b["chat_template_kwargs"]["enable_thinking"] is False
    assert len(b["messages"][0]["content"]) > 200
    # #3431 防护注入：勾选=有 STRATA_PLE_BATCH=0，不勾=不带此键（回出厂默认）；且不污染真实 os.environ
    saved = os.environ.pop("STRATA_PLE_BATCH", None)
    try:
        assert engine_env(True)["STRATA_PLE_BATCH"] == "0"
        assert "STRATA_PLE_BATCH" not in engine_env(False)
        assert "STRATA_PLE_BATCH" not in os.environ  # 只造副本，不改本进程环境
    finally:
        if saved is not None:
            os.environ["STRATA_PLE_BATCH"] = saved
    print("selftest ok:", [n for n, _ in items])


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        root = tk.Tk()
        App(root)
        root.mainloop()