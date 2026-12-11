# -*- coding: utf-8 -*-
"""fidelity.py - does a pack still reproduce the engine's draft on the traced rounds?

Rebuilds the window K/V with THAT pack's own weights (front + attention hyper-connection read), runs the
four traced rounds through it and compares the argmax with the engine's draft.
"""
import os, struct, sys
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
    T = R.shape[0]
    emb = load_embedding(np.asarray(tok).tolist())
    Rp, _ = m.front(R, emb)
    _, xn, lo, _ = hc_down(m, "attn_hyper_connection", Rp.reshape(T, HC, H))
    mixed = hc_up(m, "attn_hyper_connection", xn, lo)
    k = (mixed @ m["self_attn.k_proj.weight"].T).reshape(T, NKV, HD)
    v = (mixed @ m["self_attn.v_proj.weight"].T).reshape(T, NKV, HD)
    return k, v, mixed

def run(pack):
    tr = read_trace(os.path.join(HERE, "data", "tr1.bin"))
    dr = read_drafts(os.path.join(HERE, "data", "tr1.bin.drafts"))
    tok_d, R_d = read_dump(os.path.join(HERE, "data", "tr1.bin.dump"))
    m = MtpRef(pack=pack, load_experts=False)
    head = Q6KHead()
    k_all, v_all, mix_all = kv_raw(m, R_d, tok_d)
    hits = 0
    rows = []
    for kk, r in enumerate(tr):
        R_in = dr[kk]["R"].astype(np.float32)
        kn, vn, mn = kv_raw(m, R_in, np.array([int(r["tok"][0])], np.int32))
        k_all = np.concatenate([k_all, kn]); v_all = np.concatenate([v_all, vn]); mix_all = np.concatenate([mix_all, mn])
        cell = k_all.shape[0] - 1
        x = mix_all[cell][None, :]
        qf = (x @ m["self_attn.q_proj.weight"].T).reshape(1, NH, 2, HD)
        q = rms(qf[:, :, 0, :].reshape(NH, HD), m["self_attn.q_norm.weight"].reshape(1, HD))
        q = rope_neox(q, cell, base=BASE)
        g = qf[0, :, 1, :]
        kk2 = rms(k_all, m["self_attn.k_norm.weight"].reshape(1, 1, HD)).reshape(-1, HD)
        kk2 = np.stack([rope_neox(kk2[i:i+1], i // NKV, base=BASE)[0] for i in range(kk2.shape[0])]).reshape(-1, NKV, HD)
        reps = NH // NKV
        kb = np.repeat(kk2, reps, axis=1).transpose(1, 0, 2)
        vb = np.repeat(v_all, reps, axis=1).transpose(1, 0, 2)
        sc = np.einsum("hd,hcd->hc", q, kb) / np.sqrt(HD)
        pr = np.exp(sc - sc.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        attn = np.einsum("hc,hcd->hd", pr, vb)
        bo = (attn * (1 / (1 + np.exp(-g)))).reshape(1, -1) @ m["self_attn.o_proj.weight"].T
        st = r["stages"]
        lg = head.logits(st[8][:H])
        am = int(np.argmax(lg)); ok = am == int(r["drafts"][0]); hits += ok
        rows.append(f"p{r['p']}:{am}{'=' if ok else '!='}{int(r['drafts'][0])} (attn {rel(attn.reshape(1,-1), st[4]):.2f}%, bo {rel(bo, st[5]):.2f}%)")
        # also: the pack's own end-to-end (its forward, its head)
        attn_raw = attn.reshape(1, NH*HD)
        m2 = m
    print(f"{os.path.basename(pack):>22}  {hits}/{len(tr)}  " + "  ".join(rows))

if __name__ == "__main__":
    for p in sys.argv[1:]:
        run(p)
