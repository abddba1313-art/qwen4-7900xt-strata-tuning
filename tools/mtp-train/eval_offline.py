# -*- coding: utf-8 -*-
"""eval_offline.py - noise-free model selection: top-1 accuracy / CE of each head on held-out dumped cells,
for step 1 and for the chained steps 2..K the way the engine runs them.

The live A/B acceptance number swings 4-7 points between identical runs, which hides every gain of the size
chaintune reports (its own step-1 fine-tune showed no gain either).  This scores the heads directly, twice
cheap and repeatable.

    python eval_offline.py qwen4-rt-q8-20261207 qwen4-rt-ct1 qwen4-rt-chain4
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, NH, HD, NKV, load_embedding, read_dense
from train_mtp import MtpTorch, layer_t, load_records, DEV
from train_chain import layer_chain_t, build_windows

HERE = os.path.dirname(os.path.abspath(__file__))
import argparse as _ap
_p = _ap.ArgumentParser()
_p.add_argument("packs", nargs="*")
_p.add_argument("--tag", default="outs2-02", help="data/<tag>.bin + data/kv-<tag>.npz")
_a, _ = _p.parse_known_args()
BIN = os.path.join(HERE, "data", _a.tag + ".bin")
KV = os.path.join(HERE, "data", "kv-" + _a.tag + ".npz")
N_EVAL = 2048
BATCH = 16
CHAIN = 4


def load_pack_into(m, pack):
    t = read_dense(pack)
    with torch.no_grad():
        for k, v in t.items():
            key = k.replace(".", "_")
            if key in m.p:
                m.p[key].copy_(torch.from_numpy(v).to(m.p[key].dtype))
    return m


def main(packs):
    from q6k_head import Q6KHead
    head = torch.from_numpy(Q6KHead().all_rows()).to(DEV).to(torch.bfloat16)
    recs = load_records(BIN)
    R = np.concatenate([r[0] for r in recs], axis=0)
    tok = np.concatenate([r[1] for r in recs], axis=0)
    # the engine's own top-20 per cell, when the set was dumped with STRATA_MTP_TOPK: gives the expected
    # acceptance (p_target of the draft's argmax), which is what the sampler-rejection metric really is
    tpk = os.path.join(HERE, "data", "topk-" + _a.tag + ".npz")
    tids = tprob = None
    if os.path.exists(tpk):
        z = np.load(tpk)
        tids, tprob = z["ids"], z["probs"].astype(np.float32)
    kv = np.load(KV)
    kvk, kvv = kv["k"], kv["v"]
    n = min(R.shape[0], kvk.shape[0])
    idx = np.linspace(n - N_EVAL - CHAIN - 1, n - CHAIN - 2, N_EVAL).astype(int)
    print(f"held-out cells {idx[0]}..{idx[-1]} ({len(idx)}) of outs2-02 (chain {CHAIN})")

    rows = []
    for pack in packs:
        name = os.path.basename(pack)
        m = MtpTorch()
        load_pack_into(m, os.path.join(r"D:\StrataModels\mtp", name))
        m.to(DEV).eval()
        acc = np.zeros(CHAIN)
        ce = np.zeros(CHAIN)
        exp_acc = np.zeros(CHAIN)
        cnt = 0
        with torch.no_grad():
            for b0 in range(0, len(idx), BATCH):
                ids = idx[b0:b0 + BATCH]
                T = len(ids)
                kw, vw, wp = build_windows(kvk, kvv, ids)
                kw, vw, wp = kw.to(DEV), vw.to(DEV), wp.to(DEV)
                cell = torch.from_numpy(ids.astype(np.int64)).to(DEV)
                Ri = torch.from_numpy(R[ids]).to(DEV).to(torch.bfloat16)
                for j in range(1, CHAIN + 1):
                    tq = tok[ids + j - 1]
                    emb = torch.from_numpy(load_embedding(tq.tolist())).to(DEV).to(torch.bfloat16)
                    Rout, sample, kn, vn = layer_chain_t(m, Ri, emb, kw, vw, wp, cell)
                    lg = (sample @ head.T).float()
                    tgt = torch.from_numpy(tok[ids + j]).to(DEV)
                    ce[j - 1] += float(F.cross_entropy(lg, tgt, reduction="sum"))
                    acc[j - 1] += float((lg.argmax(-1) == tgt).float().sum())
                    if tids is not None:
                        am = lg.argmax(-1).cpu().numpy()
                        row = ids_row = tids[ids + j]
                        match = (ids_row == am[:, None])
                        exp_acc[j - 1] += float((tprob[ids + j] * match).sum())
                    Ri = Rout
                    cell = cell + 1
                    kw = torch.cat([kw, kn.unsqueeze(1)], 1)
                    vw = torch.cat([vw, vn.unsqueeze(1)], 1)
                    wp = torch.cat([wp, cell.unsqueeze(1)], 1)
                cnt += T
        tag2 = f"  expAcc {exp_acc[0]/cnt:.4f}" if tids is not None else ""
        print(f"{name:>22}  " + "  ".join(f"s{j+1} {acc[j]/cnt:.4f}/{ce[j]/cnt:.2f}" for j in range(CHAIN)) + tag2)
    print("\n(step1 = the engine's first draft; steps 2-4 are the chained ones chaintune improves)")


if __name__ == "__main__":
    main(_a.packs or ["qwen4-rt-q8-20261207"])