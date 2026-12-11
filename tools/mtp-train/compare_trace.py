# -*- coding: utf-8 -*-
"""compare_trace.py - stage-by-stage alignment of the Python MTP forward against the engine.

Inputs (both written by strata-bdump.exe with the trace tap on):
  tr1.bin         STRATA_MTP_TRACE: per round [int32 "MTTR"][int32 ver][int32 p][int32 a][int32 T][int32 n]
                  [T x int32 tokens][n x int32 drafts], then [int64 kind][int64 cnt][cnt x float]
                  kind 1 R' (front out) 2 mixed(attn hc) 3 qcur 4 attn 5 bo 6 mixed(mlp hc) 7 y 8 sample 9 logits
  tr1.bin.drafts  STRATA_MTP_DRAFTS: [int32 T][int32 a][int32 n][n drafts][n probs][int64 HCN][T*HCN float R_in]

Each stage is fed the ENGINE's own input for that stage, so a number here is that stage's error alone,
not an accumulation of earlier ones.
"""
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import (H, HC, NH, HD, NKV, EPS, NFF, MtpRef, load_embedding, rms, silu, softmax)
from mtp_fwd import hc_down, hc_up, load_head
from q6k_head import Q6KHead

HERE = os.path.dirname(os.path.abspath(__file__))

KIND = {1: "front R'", 2: "mixed(attn)", 3: "qcur", 4: "attn", 5: "bo", 6: "mixed(mlp)",
        7: "y(MoE)", 8: "sample", 9: "head logits"}


def read_trace(path):
    d = open(path, "rb").read()
    off, rounds = 0, []
    while off + 24 <= len(d):
        magic, ver, p, a, T, n = struct.unpack_from("<6i", d, off)
        if magic != 0x4d545452:
            break
        off += 24
        tok = np.frombuffer(d, dtype=np.int32, count=T, offset=off).copy(); off += 4 * T
        drafts = np.frombuffer(d, dtype=np.int32, count=n, offset=off).copy(); off += 4 * n
        rec = {"p": p, "a": a, "T": T, "n": n, "tok": tok, "drafts": drafts, "stages": {}}
        for _ in range(9):
            kind, cnt = struct.unpack_from("<qq", d, off); off += 16
            rec["stages"][kind] = np.frombuffer(d, dtype=np.float32, count=cnt, offset=off).copy()
            off += 4 * cnt
        rounds.append(rec)
    return rounds


def read_drafts(path):
    d = open(path, "rb").read()
    off, recs = 0, []
    while off + 12 <= len(d):
        T, a, n = struct.unpack_from("<3i", d, off); off += 12
        drafts = np.frombuffer(d, dtype=np.int32, count=n, offset=off).copy(); off += 4 * n
        probs = np.frombuffer(d, dtype=np.float32, count=n, offset=off).copy(); off += 4 * n
        hcn, = struct.unpack_from("<q", d, off); off += 8
        R = np.frombuffer(d, dtype=np.float32, count=T * hcn, offset=off).reshape(T, hcn).copy()
        off += 4 * T * hcn
        recs.append({"T": T, "a": a, "n": n, "drafts": drafts, "probs": probs, "R": R})
    return recs


def rel(a, b):
    a = np.asarray(a, np.float32).reshape(-1)
    b = np.asarray(b, np.float32).reshape(-1)
    return 100.0 * np.abs(a - b).mean() / max(1e-9, np.abs(b).mean())


def corr(a, b):
    a = np.asarray(a, np.float32).reshape(-1)
    b = np.asarray(b, np.float32).reshape(-1)
    return float(np.corrcoef(a, b)[0, 1])


def rope_neox(x, pos, n_rot=64, base=1e6, head_dim=HD):
    """NEOX partial rope: pairs (i, i + n_rot/2), first n_rot of each head_dim row."""
    half = n_rot // 2
    inv = 1.0 / (base ** (np.arange(half, dtype=np.float64) * 2.0 / n_rot))
    ang = float(pos) * inv
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    y = x.reshape(-1, head_dim).copy()
    a = y[:, :half].copy()
    b = y[:, half:n_rot].copy()
    y[:, :half] = a * c - b * s
    y[:, half:n_rot] = a * s + b * c
    return y


def q_heads(m, mixed, pos, base=1e6):
    """q_proj -> [T, NH, 2, HD]; the first HD of each head is q (rms + rope), the second the gate."""
    T = mixed.shape[0]
    qfull = (mixed @ m["self_attn.q_proj.weight"].T).reshape(T, NH, 2, HD)
    q = qfull[:, :, 0, :].reshape(T * NH, HD)
    q = rms(q, m["self_attn.q_norm.weight"].reshape(1, HD))
    q = rope_neox(q, pos, base=base).reshape(T, NH, HD)
    return q, qfull[:, :, 1, :]


def main():
    tr = read_trace(os.path.join(HERE, "data", "tr1.bin"))
    dr = read_drafts(os.path.join(HERE, "data", "tr1.bin.drafts"))
    print(f"trace rounds {len(tr)}, drafts records {len(dr)}")
    r0 = tr[0]
    print(f"round0: p={r0['p']} a={r0['a']} T={r0['T']} tokens={r0['tok'].tolist()} drafts={r0['drafts'].tolist()}")
    R_in = dr[0]["R"][0].astype(np.float32)          # the first decoder round reads this
    print(f"R_in: mean|.| {np.abs(R_in).mean():.4f}  HCN={R_in.size}")

    m = MtpRef(load_experts=True)
    head = Q6KHead()
    tok0 = int(r0["tok"][0])
    emb = load_embedding([tok0])

    st = r0["stages"]
    print(f"\n{'stage':>16} {'rel%':>8} {'corr':>9}")
    # 1. front, from the engine's own R_in
    Rp, e = m.front(R_in[None, :], emb)
    print(f"{'1 front R_' :>16} {rel(Rp, st[1]):>8.3f} {corr(Rp, st[1]):>9.6f}")

    # 2. attn hyper-connection read, from the engine's R'
    R3 = st[1].reshape(1, HC, H)
    Rp_a, xn, lo, inj = hc_down(m, "attn_hyper_connection", R3)
    mixed = hc_up(m, "attn_hyper_connection", xn, lo)
    print(f"{'2 mixed(attn)':>16} {rel(mixed, st[2]):>8.3f} {corr(mixed, st[2]):>9.6f}")

    # 3. q = rms(head_dim) + partial NEOX rope at pos = p
    print("\nqcur with several rope bases (engine pos = p):")
    best = (1e9, None)
    for base in (1e6, 1e7):
        q, gate = q_heads(m, mixed, r0["p"], base)
        r = rel(q.reshape(1, -1), st[3])
        print(f"   base {base:>9.3g}  rel% {r:>8.3f}  corr {corr(q.reshape(1, -1), st[3]):>9.6f}")
        if r < best[0]:
            best = (r, base)
    print(f"   best base {best[1]:g} rel% {best[0]:.3f}")
    q, gate = q_heads(m, mixed, r0["p"], best[1])

    # 4. attention must see the whole window: the engine's K/V of cells 0..p.  Report q only for now.
    print(f"\n{'4 attn':>16}   (needs the window's K/V - see below)")

    # 5. o_proj from the engine's attn + the engine's own gate path
    qfull = (mixed @ m["self_attn.q_proj.weight"].T).reshape(1, NH, 2, HD)
    g = qfull[:, :, 1, :]
    attn_g = st[4].reshape(1, NH, HD) * (1.0 / (1.0 + np.exp(-g)))
    bo = attn_g.reshape(1, NH * HD) @ m["self_attn.o_proj.weight"].T
    print(f"{'5 bo':>16} {rel(bo, st[5]):>8.3f} {corr(bo, st[5]):>9.6f}")

    # 6. mlp hyper-connection, from the engine's R' + bo + inj
    Rp2, xn2, lo2, inj2 = hc_down(m, "mlp_hyper_connection", Rp_a, bo_prev=st[5].reshape(1, H), inj_prev=inj)
    mixed2 = hc_up(m, "mlp_hyper_connection", xn2, lo2)
    print(f"{'6 mixed(mlp)':>16} {rel(mixed2, st[6]):>8.3f} {corr(mixed2, st[6]):>9.6f}")

    # 7. MoE from the engine's mixed2
    from mtp_fwd import moe
    y = moe(m, st[6].reshape(1, H))
    print(f"{'7 y(MoE)':>16} {rel(y, st[7]):>8.3f} {corr(y, st[7]):>9.6f}")

    # 8. final mixer from the engine's R' + y
    Rp3, xn3, lo3, _ = hc_down(m, "hyper_connection_mixer", Rp2, bo_prev=st[7].reshape(1, H), inj_prev=inj2)
    sample = hc_up(m, "hyper_connection_mixer", xn3, lo3)
    print(f"{'8 sample':>16} {rel(sample, st[8]):>8.3f} {corr(sample, st[8]):>9.6f}")

    # 9. head: both from the engine's sample and from mine
    lg_eng_in = head.logits(st[8])
    print(f"{'9 logits(eng in)':>16} {rel(lg_eng_in, st[9]):>8.3f} {corr(lg_eng_in, st[9]):>9.6f}")
    lg_mine = head.logits(sample)
    print(f"{'  logits(mine)':>16} {rel(lg_mine, st[9]):>8.3f} {corr(lg_mine, st[9]):>9.6f}")
    for tag, lg in (("engine", st[9].reshape(-1)), ("mine", lg_mine.reshape(-1))):
        top = np.argsort(-lg)[:5]
        print(f"   argmax {tag:6s}: {top.tolist()}  engine draft {r0['drafts'][0]}")


if __name__ == "__main__":
    main()