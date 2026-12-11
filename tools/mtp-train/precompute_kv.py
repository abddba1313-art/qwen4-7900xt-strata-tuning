# -*- coding: utf-8 -*-
"""precompute_kv.py - the draft layer's own K/V for every cell of a chunk, so training can run the
windowed attention the engine actually runs.

The engine's draft attention is dense over the cells its K/V holds (draft_kv fills them for the prompt,
each decoder round appends one), so a training forward that ignores them is a different layer.  This
writes, per chunk, the RAW k_proj/v_proj outputs (k before its per-head RMSNorm and rope, v as is) so the
trainable k_norm/q_norm stay live in the training loop.

    python precompute_kv.py --chunks 6            # data/kv-000.npz ...
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, NH, HD, NKV, MtpRef, load_embedding, rms
from mtp_fwd import hc_down, hc_up
from train_mtp import load_records

BATCH = 4096


def kv_for_chunk(m, R, tok, out_path):
    n = R.shape[0]
    k_all = np.empty((n, NKV, HD), np.float16)
    v_all = np.empty((n, NKV, HD), np.float16)
    mixed_all = np.empty((n, H), np.float16)
    for b0 in range(0, n, BATCH):
        b1 = min(n, b0 + BATCH)
        Rb, tb = R[b0:b1], tok[b0:b1]
        emb = load_embedding(tb.tolist())
        Rp, _ = m.front(Rb, emb)
        T = b1 - b0
        Rp_a, xn, lo, _ = hc_down(m, "attn_hyper_connection", Rp.reshape(T, HC, H))
        mixed = hc_up(m, "attn_hyper_connection", xn, lo)
        k_all[b0:b1] = (mixed @ m["self_attn.k_proj.weight"].T).reshape(T, NKV, HD)
        v_all[b0:b1] = (mixed @ m["self_attn.v_proj.weight"].T).reshape(T, NKV, HD)
        mixed_all[b0:b1] = mixed
        print(f"  {b0:>6}/{n}", end="\r", flush=True)
    np.savez(out_path, k=k_all, v=v_all, tok=tok.astype(np.int32))
    print(f"  -> {out_path}  {n} cells")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--pat", default="chunk-*.bin")
    ap.add_argument("--outdir", default=r"D:\StrataSrc\mtp-train\data")
    a = ap.parse_args()
    m = MtpRef(load_experts=False)
    files = sorted(glob.glob(os.path.join(a.datadir, a.pat)))[:a.chunks]
    for f in files:
        tag = os.path.basename(f).replace(".bin", "")
        out = os.path.join(a.outdir, f"kv-{tag}.npz")
        if os.path.exists(out):
            print(f"skip {out}")
            continue
        recs = load_records(f)
        R = np.concatenate([r[0] for r in recs], axis=0)
        tok = np.concatenate([r[1] for r in recs], axis=0)
        print(f"{os.path.basename(f)}: {R.shape[0]} cells")
        kv_for_chunk(m, R, tok, out)


if __name__ == "__main__":
    main()