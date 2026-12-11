# -*- coding: utf-8 -*-
"""export_mtp.py - turn the finetuned weights back into a Strata rt pack.

The engine reads dense.bin (q8_0 for the nine big projections, bf16 for the hyper-connection mixes, f32 for the
norms that already carry Gemma's 1+w) and experts.bin (Q8_0 blocks, [gate | up | down] per expert).  This writes
exactly that, from whatever safetensors train_mtp.py saved.

    python export_mtp.py --src data/mtp-ft-500.safetensors --out D:\\StrataModels\\mtp\\qwen4-rt-ft
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, NFF, NEXP, read_dense

Q8 = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
      "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.indexer.index_qk_proj.weight",
      "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
      "mlp.shared_expert.down_proj.weight"}


def quant_q8_0(x):
    """ggml reference: 32-value blocks, fp16 d = amax/127, round-half-to-even."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    out = np.empty((rows, cols // 32, 34), dtype=np.uint8)
    b = x.reshape(rows, cols // 32, 32)
    amax = np.abs(b).max(-1)
    d = (amax / 127.0).astype(np.float16)
    inv = np.where(d.astype(np.float32) > 0, 1.0 / d.astype(np.float32), 0.0)
    q = np.rint(b * inv[..., None]).clip(-127, 127).astype(np.int8)
    out[..., :2] = d.view(np.uint8).reshape(rows, cols // 32, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def bf16_bytes(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32) >> 16
    return u.astype(np.uint16).tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\StrataSrc\mtp-train\data\mtp-ft-500.safetensors")
    ap.add_argument("--ref", default=r"D:\StrataModels\mtp\qwen4-rt-q8-20261207")
    ap.add_argument("--out", default=r"D:\StrataModels\mtp\qwen4-rt-ft")
    a = ap.parse_args()

    from safetensors.numpy import load_file
    w = dict(load_file(a.src))      # names are already the pack's (underscores belong to them)
    ref = read_dense(a.ref)                       # for the tensor order and the norm values' kind
    os.makedirs(a.out, exist_ok=True)

    lines, off = [], 0
    with open(os.path.join(a.out, "dense.bin"), "wb") as f:
        for name in ref:
            arr = w.get(name, ref[name]).astype(np.float32)
            if "norm" in name and (arr.ndim == 1 or arr.shape[0] == 1):
                arr = arr.reshape(-1)                      # norms are 1-D f32, possibly (1,N) after training
                raw, kind, rows, cols = arr.tobytes(), "f32", 1, arr.size
            elif name in Q8:
                raw, kind, (rows, cols) = quant_q8_0(arr), "q8_0", arr.shape
            else:
                raw, kind, (rows, cols) = bf16_bytes(arr), "bf16", arr.shape
            pad = (-off) % 256
            f.write(b"\0" * pad); off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)
    open(os.path.join(a.out, "dense.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"dense.bin {off} B, {len(lines)} tensors")

    g = w["mlp.experts.gate"].astype(np.float32)
    u = w["mlp.experts.up"].astype(np.float32)
    d = w["mlp.experts.down"].astype(np.float32)
    blob = None
    with open(os.path.join(a.out, "experts.bin"), "wb") as f:
        for e in range(NEXP):
            part = quant_q8_0(g[e]) + quant_q8_0(u[e]) + quant_q8_0(d[e])
            blob = len(part) if blob is None else blob
            f.write(part)
    open(os.path.join(a.out, "experts.txt"), "w", encoding="utf-8").write(
        f"format native\ngu_type 8\nd_type 8\nn_expert {NEXP}\nn_embd {H}\nn_ff {NFF}\nblob_bytes {blob}\n")
    print(f"experts.bin {NEXP * blob} B, blob {blob}")
    print("pack ->", a.out)


if __name__ == "__main__":
    main()