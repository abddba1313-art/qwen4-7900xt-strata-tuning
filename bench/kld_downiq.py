# -*- coding: utf-8 -*-
"""kld_downiq.py - teacher-forced KLD gate for STRATA_PF_DOWN_IQ.

Reference arm  = STRATA_PF_DOWN_IQ=0  (dequantize + FP16 GEMM for the IQ2/IQ3 downs)
Test arm       = STRATA_PF_DOWN_IQ=1  (native_h11p pair kernel, the build's default)

Same token stream, one position per run, --max-new 1 (exactly 24 + 4*n_vocab bytes).
Usage: python -X utf8 kld_downiq.py 0,8,16,24,32,40,48,56
"""
import os
import struct
import subprocess
import sys
import json
import numpy as np

EXE = r"D:\Strata\engine-qwen4-0.1.73-q4lite\strata.exe"
PACK = r"D:\StrataModels\packs\qwen4-35b-gsq-iq3xxs-trunk40"
NAT = r"E:\models\qwen4-35b\qwen4-35b-gsq-iq3xxs-trunk40.gguf"
PLE = r"E:\models\qwen4-35b\Qwen4-35B-A3B-engram-Q8_0.gguf_file"
EP = r"E:\models\qwen4-35b\expert-profile-40x256.bin"
WORK = r"D:\Strata\_tests\kld"
TUNE = r"D:\Strata\tools\hip\gfx1100-hipblaslt-100500.txt"

PROMPT = open(os.path.join(WORK, "pg.txt")).read().replace(",", " ").split()
CONT = """760 1156 6587 728 310 1910 23066 303 6681 4097 4105 11 1179 10033 303 799 777
11316 3069 353 14135 1782 4105 13 271 9764 728 10453 264 4097 36093 40719 13 14147 25 198 12
328 9419 1017 11 4099 11 1204 513 488 7285 1892 421 579 220 21 4105 25 21251 7 16 8 1017 7
17 8 4099 7""".split()

ARMS = {"off": {"STRATA_PF_DOWN_IQ": "0"}, "on": {"STRATA_PF_DOWN_IQ": "1"}}


def run(ids, arm, out):
    pf = os.path.join(WORK, f"pf_{arm}.txt")
    with open(pf, "w") as f:
        f.write(" ".join(map(str, ids)))
    env = dict(os.environ)
    env["HIP_VISIBLE_DEVICES"] = "1"
    env["STRATA_HIPBLASLT_TUNING"] = TUNE
    env["STRATA_LOGITS_DUMP"] = out
    env.update(ARMS[arm])
    cmd = [EXE, "--pack", PACK, "--native", NAT, "--native-dense-gguf", NAT,
           "--ple-gguf", PLE, "--expert-profile", EP] + \
          ["--kv", "int8", "--max-context", "1024", "--prefill", "1024", "--spec", "2",
           "--tokens-file", pf, "--max-new", "1"]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if not os.path.exists(out):
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
    d = open(out, "rb").read()
    nv = struct.unpack("<q", d[8:16])[0]
    if len(d) != 24 + nv * 4:
        raise RuntimeError(f"unexpected dump size {len(d)} vs {24 + nv * 4}")
    return np.frombuffer(d[24:], dtype=np.float32)


def logsoftmax(x):
    m = x.max()
    z = x - m
    return z - np.log(np.exp(z).sum())


def main():
    positions = [int(x) for x in sys.argv[1].split(",")]
    os.makedirs(os.path.join(WORK, "dumps"), exist_ok=True)
    rows = []
    for i in positions:
        ids = PROMPT + CONT[:i]
        res = {}
        for arm in ("off", "on"):
            out = os.path.join(WORK, "dumps", f"diq_{arm}_{i}.bin")
            if os.path.exists(out):
                os.remove(out)
            res[arm] = run(ids, arm, out)
        ref, tst = res["off"], res["on"]
        lr, lt = logsoftmax(ref.astype(np.float64)), logsoftmax(tst.astype(np.float64))
        pr = np.exp(lr)
        kld = float((pr * (lr - lt)).sum())
        top1_r, top1_t = int(ref.argmax()), int(tst.argmax())
        nxt = int(CONT[i]) if i < len(CONT) else -1
        rows.append({"pos": i, "kld": kld, "argmax_ref": top1_r, "argmax_tst": top1_t,
                     "next": nxt, "maxd": float(np.abs(ref - tst).max())})
        print(f"pos {i:3d} KLD {kld:.6f}  argmax ref {top1_r} tst {top1_t} expect {nxt} "
              f"{'OK' if top1_r == top1_t == nxt else ('TOP1-DIFF' if top1_r != top1_t else 'top1-vs-cont')}  "
              f"max|dlogit| {np.abs(ref - tst).max():.2f}", flush=True)
    k = np.array([r["kld"] for r in rows])
    print(f"=== n={len(rows)}  KLD mean {k.mean():.6f}  median {np.median(k):.6f}  "
          f"p99 {np.percentile(k,99):.6f}  max {k.max():.6f}  "
          f"top1 same {sum(1 for r in rows if r['argmax_ref']==r['argmax_tst'])}/{len(rows)}", flush=True)
    json.dump(rows, open(os.path.join(WORK, "downiq_gate.json"), "w"), indent=1)


if __name__ == "__main__":
    main()