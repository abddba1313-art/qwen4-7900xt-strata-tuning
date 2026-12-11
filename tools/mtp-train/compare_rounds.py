# -*- coding: utf-8 -*-
"""compare_rounds.py - the whole alignment evidence in one table: every traced draft round, end to end.

For round k at cell p_k the window is the prompt dump's cells plus every earlier round's own input residual
(STRATA_MTP_DRAFTS), so the K/V the query reads is the one the engine had.  Reports the attention output,
the o_proj output, the final logits (Q6_K head) and whether the argmax equals the engine's draft.

    python compare_rounds.py
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, NH, HD, NKV, MtpRef, load_embedding, rms
from mtp_fwd import hc_down, hc_up
from compare_trace import read_trace, read_drafts, rel, corr, rope_neox
from q6k_head import Q6KHead

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = 1e7


def read_dump(path):
    d = open(path, "rb").read()
    n, hcn = struct.unpack_from("<qq", d, 0)
    tok = np.frombuffer(d, dtype=np.int32, count=n, offset=16).copy()
    R = np.frombuffer(d, dtype=np.float32, count=n * hcn, offset=16 + 4 * n).reshape(n, hcn).copy()
    return tok, R


def kv_raw(m, R, tok):
    """front + attn hyper-connection read -> the raw k_proj / v_proj rows (no norm, no rope)."""
    T = R.shape[0]
    emb = load_embedding(np.asarray(tok).tolist())
    Rp, _ = m.front(R, emb)
    _, xn, lo, _ = hc_down(m, "attn_hyper_connection", Rp.reshape(T, HC, H))
    mixed = hc_up(m, "attn_hyper_connection", xn, lo)
    k = (mixed @ m["self_attn.k_proj.weight"].T).reshape(T, NKV, HD)
    v = (mixed @ m["self_attn.v_proj.weight"].T).reshape(T, NKV, HD)
    return k, v, mixed


def main():
    tr = read_trace(os.path.join(HERE, "data", "tr1.bin"))
    dr = read_drafts(os.path.join(HERE, "data", "tr1.bin.drafts"))
    tok_d, R_d = read_dump(os.path.join(HERE, "data", "tr1.bin.dump"))
    m = MtpRef(load_experts=False)
    head = Q6KHead()

    k_all, v_all, mix_all = kv_raw(m, R_d, tok_d)
    tok_all = list(np.asarray(tok_d).tolist())

    print(f"{'round':>5} {'p':>5} {'attn rel%':>10} {'bo rel%':>9} {'logits rel%':>12} {'argmax':>7} "
          f"{'engine':>7} {'draft':>6}  match")
    n_ok = 0
    for k, r in enumerate(tr):
        p = r["p"]
        # extend the window with this round's own cell (its input residual is the round's R_in)
        R_in = dr[k]["R"].astype(np.float32)
        tok_r = np.array([int(r["tok"][0])], np.int32)
        kn, vn, mn = kv_raw(m, R_in, tok_r)
        k_all = np.concatenate([k_all, kn], axis=0)
        v_all = np.concatenate([v_all, vn], axis=0)
        mix_all = np.concatenate([mix_all, mn], axis=0)
        tok_all.append(int(tok_r[0]))

        cell = k_all.shape[0] - 1
        x = mix_all[cell][None, :]
        qf = (x @ m["self_attn.q_proj.weight"].T).reshape(1, NH, 2, HD)
        q = rms(qf[:, :, 0, :].reshape(NH, HD), m["self_attn.q_norm.weight"].reshape(1, HD))
        q = rope_neox(q, cell, base=BASE)
        g = qf[0, :, 1, :]
        kk = rms(k_all, m["self_attn.k_norm.weight"].reshape(1, 1, HD)).reshape(-1, HD)
        kk = np.stack([rope_neox(kk[i:i + 1], i // NKV, base=BASE)[0] for i in range(kk.shape[0])])
        kk = kk.reshape(-1, NKV, HD)
        reps = NH // NKV
        kb = np.repeat(kk, reps, axis=1).transpose(1, 0, 2)      # [NH, cells, HD]
        vb = np.repeat(v_all, reps, axis=1).transpose(1, 0, 2)
        sc = np.einsum("hd,hcd->hc", q, kb) / np.sqrt(HD)
        pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        attn = np.einsum("hc,hcd->hd", pr, vb).reshape(1, NH * HD)
        bo = (attn.reshape(NH, HD) * (1 / (1 + np.exp(-g)))).reshape(1, -1) @ m["self_attn.o_proj.weight"].T

        st = r["stages"]
        lg = head.logits(st[8][:H])       # head fed with the engine's own mixer output (row 0 when T>1)
        am = int(np.argmax(lg))
        ok = am == int(r["drafts"][0])
        n_ok += ok
        print(f"{k:>5} {p:>5} {rel(attn, st[4]):>10.3f} {rel(bo, st[5]):>9.3f} {rel(lg, st[9]):>12.3f} "
              f"{am:>7} {int(np.argmax(st[9])):>7} {int(r['drafts'][0]):>6}  {'YES' if ok else 'no'}")
    print(f"\n{n_ok}/{len(tr)} rounds: the argmax of this forward equals the engine's draft")


if __name__ == "__main__":
    main()