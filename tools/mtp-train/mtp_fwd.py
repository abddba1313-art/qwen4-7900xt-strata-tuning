# -*- coding: utf-8 -*-
"""mtp_fwd.py - the complete MTP draft layer in NumPy, transcribed from engine/src/core/mtp.cpp.

Sources of truth:
  * fused_gr.hpp's header comment      -> the hyper-connection read/up math
  * mtp.hpp's header comment           -> the layer topology
  * mtp.cpp record_front / record_rest -> the call order and every tensor name

Dense attention is exact here: mtp.hpp states the layer's attention is dense over every cell it has seen, and
identical to the model's sparse selection below 2,051 cells.  A 119-token probe is far below that.

    python mtp_fwd.py            # front + one full layer from the dumped R, argmax vs the engine's draft
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import (H, HC, NH, HD, NKV, NFF, NEXP, TOPK, EPS, MtpRef,
                     load_embedding, rms, silu, softmax, rope)

HC_LR = 256          # hc_lowrank, config.json's hc_lowrank
PACK_MODEL = r"D:\StrataModels\packs\qwen4-35b-gsq-iq3xxs-trunk40"


def hc_down(m, prefix, R, bo_prev=None, inj_prev=None):
    """fused_gr_down, verbatim from fused_gr.hpp:
         R'    = R + bo_prev * 2*sigmoid(inj_prev/hc)          (only when a previous half is folded in)
         rs[c] = rsqrt(mean(R'[c]^2) + eps)
         xn    = R' * w_norm * rs
         lo[k] = silu((w_down[k] . xn) / hc)
         inject[c] = w_inject[c] . xn
    R: [T, HC, N].  Returns (Rp, xn, lo, inject).
    """
    T = R.shape[0]
    Rp = R.copy()
    if bo_prev is not None:
        gate = 2.0 / (1.0 + np.exp(-inj_prev / HC))                   # [T, HC]
        Rp = Rp + bo_prev[:, None, :] * gate[:, :, None]
    n = Rp.shape[-1]
    rs = 1.0 / np.sqrt((Rp.astype(np.float64) ** 2).mean(axis=-1, keepdims=True) + EPS)
    xn = (Rp * rs).astype(np.float32) * m[f"{prefix}.hc_norm.weight"].reshape(HC, n)
    flat = xn.reshape(T, HC * n)
    w_down = m[f"{prefix}.input_mix_weight_down.weight"]               # [HC_LR, HC*N]
    lo = silu((flat @ w_down.T) / HC)                                  # [T, HC_LR]
    w_inj = m.t.get(f"{prefix}.block_inject_weight.weight")
    inj = (flat @ w_inj.T) if w_inj is not None else None              # [T, HC]
    return Rp, xn, lo, inj


def hc_up(m, prefix, xn, lo):
    """fused_gr_up: mixed[d] = mean_c [ xn[c,d] * sigmoid(w_up[c*N+d] . lo) ]."""
    T = xn.shape[0]
    w_up = m[f"{prefix}.input_mix_weight_up.weight"]                   # [HC*N, HC_LR]
    g = 1.0 / (1.0 + np.exp(-(lo @ w_up.T)))                           # [T, HC*N]
    return (xn.reshape(T, HC * H) * g).reshape(T, HC, H).mean(axis=1)   # [T, N]



def head_rms(x, w, n_head, head_dim):
    """RMS within each head's head_dim slice, scaled by that head's own slice of the weight."""
    T = x.shape[0]
    return rms(x.reshape(T, n_head, head_dim), w.reshape(1, 1, head_dim)).reshape(T, n_head * head_dim)


def qsa_attn(m, x, pos0=0):
    """QSA: gated attention.  q_proj emits [q_head | gate_head] per head, interleaved (mtp.cpp: qfull_ is
    T*NH*2*HD and qcur_ copies every other HD slice).  gate is a per-element sigmoid on the attention output,
    so it never reaches o_proj - which is why q_proj is 8192 and o_proj only takes 4096."""
    T = x.shape[0]
    qfull = (x @ m["self_attn.q_proj.weight"].T).reshape(T, NH, 2, HD)   # [T, NH, 2, HD]
    q = qfull[:, :, 0, :]                                                # [T, NH, HD]
    gate = qfull[:, :, 1, :]                                             # [T, NH, HD]
    k = (x @ m["self_attn.k_proj.weight"].T).reshape(T, NKV, HD)
    v = (x @ m["self_attn.v_proj.weight"].T).reshape(T, NKV, HD)
    q = rms(q, m["self_attn.q_norm.weight"].reshape(1, 1, HD))            # per-head rms over HD
    k = rms(k, m["self_attn.k_norm.weight"].reshape(1, 1, HD))
    q = rope(q.reshape(T, NH * HD), pos0, NH, HD).reshape(T, NH, HD)
    k = rope(k.reshape(T, NKV * HD), pos0, NKV, HD).reshape(T, NKV, HD)
    rep = NH // NKV
    kb, vb = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)
    scores = np.einsum("thd,shd->hts", q, kb) / np.sqrt(HD)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    scores = np.where(mask[None], -1e30, scores)
    p = softmax(scores, axis=-1)
    o = np.einsum("hts,shd->thd", p, vb)                                 # [T, NH, HD]
    o = o * (1.0 / (1.0 + np.exp(-gate)))                                # the gate
    return o.reshape(T, NH * HD) @ m["self_attn.o_proj.weight"].T        # [T, N]


def moe(m, x):
    """router top-10 over 256 routed experts + the shared expert (record_rest's order)."""
    T = x.shape[0]
    logits = x @ m["mlp.gate.weight"].T                                # [T, NEXP]
    idx = np.argsort(-logits, axis=-1)[:, :TOPK]
    w = softmax(np.take_along_axis(logits, idx, axis=-1), axis=-1)     # [T, TOPK]
    gate, up, down, _ = m.E
    y = np.zeros((T, H), dtype=np.float32)
    for t in range(T):
        acc = np.zeros(H, dtype=np.float32)
        for k in range(TOPK):
            e = idx[t, k]
            g = silu(gate[e] @ x[t])
            u = up[e] @ x[t]
            acc += w[t, k] * (down[e] @ (g * u))
        y[t] = acc
    # shared expert (always on)
    sg = silu(m["mlp.shared_expert.gate_proj.weight"] @ x.T).T
    su = (m["mlp.shared_expert.up_proj.weight"] @ x.T).T
    sh = (m["mlp.shared_expert.down_proj.weight"] @ (sg * su).T).T
    gate_shared = 1.0 / (1.0 + np.exp(-(x @ m["mlp.shared_expert_gate.weight"].T)))   # [T,1]
    return y + sh * gate_shared


def layer(m, R, emb, pos0=0):
    """front -> attention half -> MLP half -> final mixer -> head logits."""
    T = R.shape[0]
    Rf, e = m.front(R.reshape(T, HC * H), emb)
    R3 = Rf.reshape(T, HC, H)

    # --- attention half
    Rp, xn, lo, inj = hc_down(m, "attn_hyper_connection", R3)
    mixed = hc_up(m, "attn_hyper_connection", xn, lo)
    o = qsa_attn(m, mixed, pos0)
    # the write half is folded into the MLP half's down (record_rest passes bo_prev / inj_prev)
    Rp2, xn2, lo2, inj2 = hc_down(m, "mlp_hyper_connection", Rp, bo_prev=o, inj_prev=inj)
    mixed2 = hc_up(m, "mlp_hyper_connection", xn2, lo2)
    y = moe(m, mixed2)

    # --- final mixer (no inject), then the head
    Rp3, xn3, lo3, _ = hc_down(m, "hyper_connection_mixer", Rp2, bo_prev=y, inj_prev=inj2)
    final = hc_up(m, "hyper_connection_mixer", xn3, lo3)                # [T, N]
    return final



def load_head(pack=PACK_MODEL):
    """output.weight is tied to token_embd in this pack (index: kind 0, offset 0).  Returns [vocab, hidden]."""
    rec = None
    for line in open(os.path.join(pack, "index.txt"), encoding="utf-8").read().splitlines():
        if line.startswith("token_embd.weight "):
            rec = line.split(); break
    off, nbytes, rows, cols = int(rec[3]), int(rec[4]), int(rec[7]), int(rec[8])
    mm = np.memmap(os.path.join(pack, "dense.bin"), dtype=np.uint16, mode="r", offset=off, shape=(nbytes // 2,))
    u = np.asarray(mm, dtype=np.uint32).reshape(cols, rows) << 16
    return u.view(np.float32)


def main():
    m = MtpRef(load_experts=True)
    d = open(r"D:\StrataSrc\mtp-train\data\mtpR-probe.bin", "rb").read()
    n, hcn = struct.unpack_from("<qq", d, 0)
    tok = np.frombuffer(d, dtype=np.int32, count=n, offset=16)
    R = np.frombuffer(d, dtype=np.float32, count=n * hcn, offset=16 + 4 * n).reshape(n, hcn)
    emb = load_embedding(tok)
    print(f"R: n={n}  emb: {emb.shape}")

    # the last position only: the engine's first draft round is T=1, a=0 over the prompt's last cell
    Rl, el = R[-1:], emb[-1:]
    final = layer(m, Rl, el)
    print(f"final hidden: {final.shape} mean|.| {np.abs(final).mean():.5f} max|.| {np.abs(final).max():.3f}")
    head = load_head()
    logits = final[0] @ head.T
    top = np.argsort(-logits)[:8]
    print("top-8 ids  :", top.tolist())
    print("top-8 probs:", [round(float(x), 4) for x in softmax(logits[top])])
    print("engine's first draft: 16  ->  agreement:", "MATCH" if int(top[0]) == 16 else "mismatch")
    # the draft head shares the main model's lm_head: logits = final @ head.T (248320 wide).  Probe the top-k ids.
    print("\nexpected first draft (engine): 16")
    print("(head comparison needs the main pack's output.weight; wired next)")


if __name__ == "__main__":
    main()