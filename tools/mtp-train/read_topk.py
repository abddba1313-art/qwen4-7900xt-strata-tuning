# -*- coding: utf-8 -*-
"""read_topk.py - read the engine's STRATA_MTP_TOPK dump (per cell: top-20 ids/probs + the draft's input residual)."""
import struct
import numpy as np

MAGIC = 0x4b50544d      # "MTPK"


def read(path):
    d = open(path, "rb").read()
    off, out = 0, []
    while off + 24 <= len(d):
        magic, T, nv, K = struct.unpack_from("<4i", d, off); off += 16
        if magic != MAGIC:
            break
        pos0, = struct.unpack_from("<q", d, off); off += 8
        ids = np.frombuffer(d, dtype=np.int32, count=T * K, offset=off).reshape(T, K).copy(); off += 4 * T * K
        pr = np.frombuffer(d, dtype=np.float32, count=T * K, offset=off).reshape(T, K).copy(); off += 4 * T * K
        # the residual width follows from what is left: the writer appends T rows of HC*N floats
        out.append({"pos0": pos0, "T": T, "nv": nv, "ids": ids, "probs": pr})
        # HC*N is not in the header; take it from the file's own stride (derived after the first pass below)
        out[-1]["_off"] = off
        break            # the first record only fixes the layout; the caller loops with HCN
    return d, out


def read_all(path, hcn=8192):
    d = open(path, "rb").read()
    off, recs = 0, []
    while off + 24 <= len(d):
        magic, T, nv, K = struct.unpack_from("<4i", d, off); off += 16
        if magic != MAGIC:
            break
        pos0, = struct.unpack_from("<q", d, off); off += 8
        tk = np.frombuffer(d, dtype=np.int32, count=T, offset=off).copy(); off += 4 * T
        ids = np.frombuffer(d, dtype=np.int32, count=T * K, offset=off).reshape(T, K).copy(); off += 4 * T * K
        pr = np.frombuffer(d, dtype=np.float32, count=T * K, offset=off).reshape(T, K).copy(); off += 4 * T * K
        R = np.frombuffer(d, dtype=np.float32, count=T * hcn, offset=off).reshape(T, hcn).copy(); off += 4 * T * hcn
        recs.append({"pos0": pos0, "T": T, "ids": ids, "probs": pr, "R": R, "tok": tk})
    return recs


def merge(recs):
    """-> (R [n,HCN], ids [n,K], probs [n,K], pos [n]) in position order"""
    R = np.concatenate([r["R"] for r in recs], 0)
    tok = np.concatenate([r["tok"] for r in recs], 0)
    ids = np.concatenate([r["ids"] for r in recs], 0)
    pr = np.concatenate([r["probs"] for r in recs], 0)
    pos = np.concatenate([np.arange(r["pos0"], r["pos0"] + r["T"]) for r in recs])
    keep = np.concatenate([np.ones(r["T"], bool) for r in recs])
    return R[keep], tok[keep], ids[keep], pr[keep], pos[keep]


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        recs = read_all(p)
        R, tok, ids, pr, pos = merge(recs)
        print(f"{p}: records {len(recs)}, cells {R.shape[0]}, pos {pos.min()}..{pos.max()}, K {ids.shape[1]}")
        print(f"  probs row0 sum {pr[0].sum():.4f}  top1 {ids[0,0]} p {pr[0,0]:.4f}  sampled tok {tok[0]}  R mean|.| {np.abs(R).mean():.4f}")
        hit = (ids == tok[:, None]).any(1).mean()
        print(f"  sampled token inside its own top-20: {hit:.3f}")
