# -*- coding: utf-8 -*-
"""train_chain.py - chained-step self-distillation of the MTP draft layer (the recipe from
zengjiajun0623/qwen4-mtp-chaintune, ported to this engine's dump).

Why chains: the stock head is decent at draft 1 and degrades badly at drafts 2-4, because step j reads its own
residual and its own chain's keys instead of the target's.  Training those steps the way the engine runs them
is where all the gain comes from (chaintune: 216.8 -> 239.4 tok/s, drafts 2/3/4 47/20-30% -> 62/56%).

Per step j (cell q = i + j - 1):
  input   = token q + the step-(j-1) residual (step 1 reads the dumped target residual)
  attention = every base-window cell up to i, plus the chain's own earlier cells, plus itself
  loss    = cross-entropy to token q+1, weighted beta^(j-1)
Experts, embedding and output head stay frozen (53M trainable of the layer's 858M).

    python train_chain.py --pat "outs2-*.bin" --steps-train 1500 --chain 4 --beta 0.6 --lr 3e-5
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, NH, HD, NKV, TOPK, EPS, load_embedding
from train_mtp import (MtpTorch, rms_t, rope_neox_t, hc_down_t, hc_up_t, moe_t, load_chunk, DEV)

WIN = 4096          # base window kept per sample (the engine is unbounded; the far tail carries almost no mass)


def qsa_chain_t(m, x, k_win, v_win, win_pos, cell):
    """qsa_t with a padded window: win_pos < 0 marks padding, and only cells <= this row's cell are visible."""
    B = x.shape[0]
    qf = (x @ m.t("self_attn.q_proj.weight").T).reshape(B, NH, 2, HD)
    q = rms_t(qf[:, :, 0, :], m.p["self_attn_q_norm_weight"].reshape(1, 1, HD))
    q = rope_neox_t(q, cell)
    k = rms_t(k_win, m.p["self_attn_k_norm_weight"].reshape(1, 1, HD))
    posk = win_pos.reshape(-1).repeat_interleave(NKV)   # one position per (cell, kv head)
    k = rope_neox_t(k.reshape(-1, HD), posk).reshape(k_win.shape)
    G = NH // NKV
    qg = q.reshape(B, NKV, G, HD)
    sc = torch.einsum("bkgd,bwkd->bkgw", qg.float(), k.float()) / (HD ** 0.5)
    vis = (win_pos >= 0)[:, None, None, :] & (win_pos <= cell[:, None])[:, None, None, :]
    sc = sc.masked_fill(~vis, float("-inf"))
    p = torch.softmax(sc, dim=-1)
    o = torch.einsum("bkgw,bwkd->bkgd", p, v_win.float()).to(x.dtype).reshape(B, NH, HD)
    o = o * torch.sigmoid(qf[:, :, 1, :])
    return o.reshape(B, NH * HD) @ m.t("self_attn.o_proj.weight").T


def layer_chain_t(m, R, emb, k_win, v_win, win_pos, cell):
    """One draft step: returns (R_out [B,HC*N] for the next step, sample [B,N], k_new, v_new)."""
    T = R.shape[0]
    en = rms_t(emb, m.p["pre_fc_norm_embedding_weight"].reshape(1, -1))
    e = en @ m.fc_embedding.T
    hn = rms_t(R, m.p["pre_fc_norm_hidden_weight"].reshape(1, -1))
    h = hn.reshape(T, HC, H) @ m.fc_hidden.T
    R3 = h + e[:, None, :]
    Rp, xn, lo, inj = hc_down_t(m, "attn_hyper_connection", R3)
    mixed = hc_up_t(m, "attn_hyper_connection", xn, lo)
    k_new = (mixed @ m.t("self_attn.k_proj.weight").T).reshape(T, NKV, HD)
    v_new = (mixed @ m.t("self_attn.v_proj.weight").T).reshape(T, NKV, HD)
    o = qsa_chain_t(m, mixed, k_win, v_win, win_pos, cell)
    Rp2, xn2, lo2, inj2 = hc_down_t(m, "mlp_hyper_connection", Rp, bo_prev=o, inj_prev=inj)
    mixed2 = hc_up_t(m, "mlp_hyper_connection", xn2, lo2)
    y = moe_t(m, mixed2)
    Rp3, xn3, lo3, _ = hc_down_t(m, "hyper_connection_mixer", Rp2, bo_prev=y, inj_prev=inj2)
    return Rp3.reshape(T, HC * H), hc_up_t(m, "hyper_connection_mixer", xn3, lo3), k_new, v_new


def soft_ce(logits, ids, probs, tgt, lam=0.25, temp=2.0):
    """Distil against the main model's top-20 with the hard label dominant.

    Measured on this engine: our re-derived output distribution puts the sampled token in its top-20 on ~82% of
    cells only (the output path is not reproduced exactly), and a pure soft loss (lam=1) cost 2.8 points of
    step-1 accuracy.  So the soft term is temperature-softened and weighted at a quarter, the hard CE carries.
    """
    lq = logits.gather(1, ids)
    lp = lq - torch.logsumexp(logits, dim=-1, keepdim=True)
    p = probs.float().clamp_min(1e-8) ** (1.0 / temp)
    p = p / p.sum(-1, keepdim=True)
    soft = -(p * lp).sum(-1)
    hard = F.cross_entropy(logits, tgt, reduction="none")
    return ((1.0 - lam) * hard + lam * soft).mean(), float((ids == tgt[:, None]).any(1).float().mean())


def build_windows(kvk, kvv, idx):
    """[B, WIN, NKV, HD] base windows ending at each sample's cell, with win_pos (padding = -1)."""
    B = len(idx)
    kw = torch.zeros(B, WIN, NKV, HD, dtype=torch.float16)
    vw = torch.zeros(B, WIN, NKV, HD, dtype=torch.float16)
    wp = torch.full((B, WIN), -1, dtype=torch.long)
    for b, i in enumerate(idx):
        i0 = max(0, int(i) - WIN + 1)
        L = int(i) - i0 + 1
        kw[b, WIN - L:] = torch.from_numpy(kvk[i0:int(i) + 1])
        vw[b, WIN - L:] = torch.from_numpy(kvv[i0:int(i) + 1])
        wp[b, WIN - L:] = torch.arange(i0, int(i) + 1)
    return kw, vw, wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datadir", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--kvd", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--pat", default="outs2-*.bin")
    ap.add_argument("--max-chunks", type=int, default=3)
    ap.add_argument("--steps-train", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--chain", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--out", default=r"D:\StrataSrc\mtp-train\data\mtp-ft-chain.safetensors")
    ap.add_argument("--soft", action="store_true", help="distil against data/topk-<tag>.npz instead of hard labels")
    a = ap.parse_args()

    from q6k_head import Q6KHead          # the engine's real head (Q6_K), as in train_mtp.py
    head = torch.from_numpy(Q6KHead().all_rows()).to(DEV).to(torch.bfloat16)
    m = MtpTorch().to(DEV)
    for prm in (m.gate, m.up, m.down):    # chaintune: experts frozen
        prm.requires_grad_(False)
    trainable = [v for v in m.parameters() if v.requires_grad]
    print(f"trainable {len(trainable)} tensors / {sum(p.numel() for p in trainable)/1e6:.1f} M, chain {a.chain} beta {a.beta}")
    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)

    files = []
    for pat in a.pat.split(","):
        files.extend(sorted(glob.glob(os.path.join(a.datadir, pat.strip())))[:a.max_chunks])
    print("files:", [os.path.basename(f) for f in files])
    step, t0, run_loss, run_n = 0, time.time(), 0.0, 0
    per_file = max(1, a.steps_train // max(1, len(files)))
    for f in files:
        R, tok, kvk, kvv = load_chunk(f, a.kvd)
        tag = os.path.basename(f).replace(".bin", "")
        tp = os.path.join(a.kvd, f"topk-{tag}.npz")
        ids_np = probs_np = None
        if a.soft and os.path.exists(tp):
            z = np.load(tp)
            ids_np, probs_np = z["ids"], z["probs"]
            print(f"  soft targets: {ids_np.shape[0]} rows")
        n = R.shape[0]
        print(f"{os.path.basename(f)}: {n} cells")
        for _ in range(per_file):
            if step >= a.steps_train:
                break
            lo = min(WIN, max(256, n // 4))     # short sequences: shrink the window instead of failing
            idx = np.random.randint(lo, n - a.chain - 1, size=a.batch)
            kw, vw, wp = build_windows(kvk, kvv, idx)
            kw, vw, wp = kw.to(DEV), vw.to(DEV), wp.to(DEV)
            cell = torch.from_numpy(idx.astype(np.int64)).to(DEV)
            Ri = torch.from_numpy(R[idx]).to(DEV).to(torch.bfloat16)
            loss_sum, wsum = 0.0, 0.0
            for j in range(1, a.chain + 1):
                tq = tok[idx + j - 1]
                emb = torch.from_numpy(load_embedding(tq.tolist())).to(DEV).to(torch.bfloat16)
                Rout, sample, kn, vn = layer_chain_t(m, Ri, emb, kw, vw, wp, cell)
                logits = (sample @ head.T).float()
                tgt = torch.from_numpy(tok[idx + j]).to(DEV)
                lw = a.beta ** (j - 1) if a.chain > 2 else 1.0
                if ids_np is not None:
                    ti = torch.from_numpy(ids_np[idx + j].astype(np.int64)).to(DEV)
                    pp = torch.from_numpy(probs_np[idx + j].astype(np.float32)).to(DEV)
                    lj, cov = soft_ce(logits, ti, pp, tgt)
                else:
                    lj, cov = F.cross_entropy(logits, tgt), 1.0
                loss_sum = loss_sum + lw * lj
                wsum += lw
                # the next step reads this step's residual at the next cell, and this cell's K/V joins the window
                Ri = Rout
                cell = cell + 1
                kw = torch.cat([kw, kn.unsqueeze(1)], dim=1)
                vw = torch.cat([vw, vn.unsqueeze(1)], dim=1)
                wp = torch.cat([wp, cell.unsqueeze(1)], dim=1)
            loss = loss_sum / (wsum * a.accum)
            loss.backward()
            run_loss += float(loss_sum / wsum); run_n += 1
            if (step + 1) % a.accum == 0 or step + 1 == a.steps_train:
                lr = a.lr * min(1.0, (step + 1) / 20) * 0.5 * (1 + np.cos(np.pi * step / max(1, a.steps_train)))
                for g in opt.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"  step {step:>5}/{a.steps_train}  loss {run_loss/run_n:.4f}  {(time.time()-t0)/step:.2f} s/step", flush=True)
                run_loss = run_n = 0
        del R, kvk, kvv
        torch.cuda.empty_cache()

    sd = {m.names[k]: v.detach().float().cpu().numpy() for k, v in m.p.items()}
    sd["mlp.experts.gate"] = m.gate.detach().float().cpu().numpy()
    sd["mlp.experts.up"] = m.up.detach().float().cpu().numpy()
    sd["mlp.experts.down"] = m.down.detach().float().cpu().numpy()
    from safetensors.numpy import save_file
    save_file({k: np.ascontiguousarray(v) for k, v in sd.items()}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()