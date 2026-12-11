# -*- coding: utf-8 -*-
"""make_train_data.py - turn the engine's MTPK dumps into (a) a standard hidden dump for precompute_kv.py and
(b) the top-20 soft targets for train_chain.py --soft."""
import glob, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from read_topk import read_all

for f in sorted(glob.glob(os.path.join(r"D:\StrataSrc\mtp-train\data", "gen-*.bin"))):
    tag = os.path.splitext(os.path.basename(f))[0]
    recs = read_all(f, hcn=8192)
    R = np.concatenate([r["R"] for r in recs], 0)
    tok = np.concatenate([r["tok"] for r in recs], 0)
    ids = np.concatenate([r["ids"] for r in recs], 0)
    pr = np.concatenate([r["probs"] for r in recs], 0)
    pos = np.concatenate([np.arange(r["pos0"], r["pos0"] + r["T"]) for r in recs])
    order = np.argsort(pos)            # the dump is a stream; keep it in position order
    R, tok, ids, pr, pos = R[order], tok[order], ids[order], pr[order], pos[order]
    base = os.path.join(r"D:\StrataSrc\mtp-train\data", tag + ".bin")
    with open(base, "wb") as fh:
        fh.write(struct.pack("<qq", R.shape[0], R.shape[1]))
        fh.write(tok.astype(np.int32).tobytes())
        fh.write(R.astype(np.float32).tobytes())
    np.savez(os.path.join(r"D:\StrataSrc\mtp-train\data", "topk-" + tag + ".npz"),
             ids=ids.astype(np.int32), probs=pr.astype(np.float16), tok=tok.astype(np.int32))
    print(f"{tag}: {R.shape[0]} cells, pos {pos.min()}..{pos.max()}, sampled-in-top20 {(ids == tok[:, None]).any(1).mean():.3f}")
