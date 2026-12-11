# -*- coding: utf-8 -*-
"""compare_attn.py - the one stage compare_trace.py could not check: the QSA attention.

The draft layer's attention is dense over every cell its own K/V holds, so a round at cell p reads the
K/V of cells 0..p - not just its own row.  This rebuilds that K/V from the dumped per-cell residuals
(the same front + attention hyper-connection read the engine's draft_kv does for the prompt), then runs
cell p's query through it and compares with the engine's own attn / bo trace.

Inputs: data/tr1.bin (trace), data/tr1.bin.dump (STRATA_MTP_DUMP: per-cell R + next token).
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, NH, HD, NKV, EPS, MtpRef, load_embedding, rms
from mtp_fwd import hc_down, hc_up
from compare_trace import read_trace, rel, corr, rope_neox
from q6k_head import Q6KHead

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 1e7


def read_dump(path):
    d = open(path, "rb").read()
    n, hcn = struct.unpack_from("<qq", d, 0)
    tok = np.frombuffer(d, dtype=np.int32, count=n, offset=16).copy()
    R = np.frombuffer(d, dtype=np.float32, count=n * hcn, offset=16 + 4 * n).reshape(n, hcn).copy()
    return tok, R


def kv_of(m, R, tok, base=BASE):
    """front + attn hyper-connection read -> k (rms per kv head, partial NEOX rope at pos = cell), v."""
    emb = load_embedding(tok.tolist())
    T = R.shape[0]
    Rp, _ = m.front(R, emb)
    Rp_a, xn, lo, _ = hc_down(m, "attn_hyper_connection", Rp.reshape(T, HC, H))
    mixed = hc_up(m, "attn_hyper_connection", xn, lo)
    k = (mixed @ m["self_attn.k_proj.weight"].T).reshape(T, NKV, HD)
    v = (mixed @ m["self_attn.v_proj.weight"].T).reshape(T, NKV, HD)
    k = rms(k, m["self_attn.k_norm.weight"].reshape(1, 1, HD)).reshape(T * NKV, HD)
    k = np.stack([rope_neox(k[i:i + 1], i // NKV, base=base)[0] for i in range(T * NKV)])
    return k.reshape(T, NKV, HD), v, mixed


def main():
    tr = read_trace(os.path.join(HERE, "data", "tr1.bin"))
    r0 = tr[0]
    st = r0["stages"]
    p = r0["p"]
    tok, R = read_dump(os.path.join(HERE, "data", "tr1.bin.dump"))
    print(f"dump: {R.shape[0]} cells, trace round0 p={p}, engine attn mean|.| {np.abs(st[4]).mean():.4f}")

    m = MtpRef(load_experts=True)
    k, v, mixed_all = kv_of(m, R, tok)
    print(f"rebuilt K/V for cells 0..{k.shape[0]-1}; mixed mean|.| {np.abs(mixed_all).mean():.4f}")

    # the round's own cell (p) is NOT in the prompt dump: its input residual is the round's R_in
    from compare_trace import read_drafts
    dr = read_drafts(os.path.join(HERE, "data", "tr1.bin.drafts"))
    R_in = dr[0]["R"].astype(np.float32)          # [1, HCN]
    kp, vp, mixed_p = kv_of(m, R_in, np.array([int(r0["tok"][0])], np.int32))
    k = np.concatenate([k, kp], axis=0)
    v = np.concatenate([v, vp], axis=0)
    print(f"cell {p} appended: k now {k.shape[0]} cells")
    x = mixed_p
    qfull = (x @ m["self_attn.q_proj.weight"].T).reshape(1, NH, 2, HD)
    q = qfull[:, :, 0, :].reshape(NH, HD)
    g = qfull[0, :, 1, :]
    q = rms(q, m["self_attn.q_norm.weight"].reshape(1, HD))
    q = rope_neox(q, p, base=BASE)

    nk = k.shape[0]
    kb = k[:nk]
    vb = v[:nk]
    reps = NH // NKV
    kb = np.repeat(kb, reps, axis=1)              # [ncell, NH, HD]  (q / (NH/NKV) mapping)
    vb = np.repeat(vb, reps, axis=1)
    kk = kb.transpose(1, 0, 2)                    # [NH, ncell, HD]
    vv = vb.transpose(1, 0, 2)
    scores = np.einsum("hd,hcd->hc", q, kk) / np.sqrt(HD)
    pr = np.exp(scores - scores.max(axis=-1, keepdims=True))
    pr /= pr.sum(axis=-1, keepdims=True)
    o = np.einsum("hc,hcd->hd", pr, vv)           # [NH, HD]
    attn = o[None].reshape(1, NH * HD)
    print(f"4 attn   rel% {rel(attn, st[4]):>8.3f}  corr {corr(attn, st[4]):>9.6f}")
    for tag, a in (("pre-gate", attn), ("gated", attn.reshape(NH, HD) * (1 / (1 + np.exp(-g))))):
        bo = a.reshape(1, NH * HD) @ m["self_attn.o_proj.weight"].T
        print(f"5 bo({tag}) rel% {rel(bo, st[5]):>8.3f}  corr {corr(bo, st[5]):>9.6f}")


if __name__ == "__main__":
    main()