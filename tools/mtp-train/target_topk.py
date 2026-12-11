# -*- coding: utf-8 -*-
"""target_topk.py - the main model's next-token top-20 for every dumped cell (the soft target chaintune
distils against).

Why not read it from the engine: the dump carries the final residual, not the logits; recomputing them here is
the same arithmetic the model's own output path runs - the output hyper-connection read (output_hc_*) then the
Q6_K output head - which is exactly what the engine serves.

    python target_topk.py --pat "outs2-*.bin"     # data/topk-outs2-00.npz  (ids int32[n,20], probs fp16[n,20])
"""
import argparse
import glob
import os
import struct
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, H, EPS
from q6k_head import Q6KHead
from train_mtp import load_records

PACK = r"D:\StrataModels\packs\qwen4-35b-gsq-iq3xxs-trunk40"
TOPK = 20
DEV = os.environ.get("MTP_DEV", "cuda" if torch.cuda.is_available() else "cpu")


def read_tensor(pack, name, dtype):
    """one tensor out of the pack's dense.bin by its index record (no full 2 GB load)."""
    rec = None
    for line in open(os.path.join(pack, "index.txt"), encoding="utf-8").read().splitlines():
        if line.startswith(name + " "):
            rec = line.split()
            break
    assert rec is not None, name
    off, nbytes, rows, cols = int(rec[3]), int(rec[4]), int(rec[7]), int(rec[8])
    with open(os.path.join(pack, "dense.bin"), "rb") as f:
        f.seek(off)
        raw = f.read(nbytes)
    if dtype == "bf16":
        a = (np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        a = np.frombuffer(raw, dtype=np.float32)
    return a.reshape(rows, cols) if cols else a.reshape(-1).copy()     # a 1-D norm has cols == 0 in the index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--pat", default="outs2-*.bin")
    ap.add_argument("--outdir", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--check", type=int, default=200)
    a = ap.parse_args()

    w_norm = read_tensor(PACK, "output_hc_norm.weight", "f32").reshape(-1)                  # [8192]
    w_down = read_tensor(PACK, "output_hc_down.weight", "bf16").T.copy()                    # pack stores [8192,256]
    w_up = read_tensor(PACK, "output_hc_up.weight", "bf16").T.copy()                        # -> [256,8192] / [8192,256]
    print(f"output mixer: down {w_down.shape} up {w_up.shape} norm {w_norm.shape}")
    head = Q6KHead()
    Hm = torch.from_numpy(w_down).to(DEV).float()          # [256, 8192]
    Up = torch.from_numpy(w_up).to(DEV).float()            # [8192, 256]
    Nm = torch.from_numpy(w_norm).to(DEV).float()
    headt = torch.from_numpy(head.all_rows()).to(DEV).to(torch.bfloat16)

    for f in sorted(glob.glob(os.path.join(a.datadir, a.pat))):
        tag = os.path.basename(f).replace(".bin", "")
        out = os.path.join(a.outdir, f"topk-{tag}.npz")
        recs = load_records(f)
        R = np.concatenate([r[0] for r in recs], axis=0)
        tok = np.concatenate([r[1] for r in recs], axis=0)
        n = R.shape[0]
        ids = np.empty((n, TOPK), np.int32)
        prb = np.empty((n, TOPK), np.float16)
        hit = 0
        B = 512
        with torch.no_grad():
            for b0 in range(0, n, B):
                b1 = min(n, b0 + B)
                x = torch.from_numpy(R[b0:b1]).to(DEV).float()      # [b, 8192]
                x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * Nm
                lo = torch.nn.functional.silu((x @ Hm.T) / HC)      # [b, 256]
                g = torch.sigmoid(lo @ Up.T)                        # [b, 8192]
                mixed = (x * g).reshape(b1 - b0, HC, H).mean(1)     # [b, 2048]
                lg = (mixed.to(torch.bfloat16) @ headt.T).float()
                top = torch.topk(lg, TOPK, dim=-1)
                ids[b0:b1] = top.indices.cpu().numpy()
                prb[b0:b1] = torch.softmax(top.values, dim=-1).cpu().numpy().astype(np.float16)
                if b0 < a.check:
                    hit += int((top.indices[:, 0].cpu().numpy() == tok[b0:b1]).sum())
        if a.check:
            m = min(a.check, n)
            print(f"  top-1 == the dumped next token on {hit}/{m} cells")
        np.savez(out, ids=ids, probs=prb, tok=tok.astype(np.int32))
        print(f"{tag}: {n} cells -> {out}")


if __name__ == "__main__":
    main()