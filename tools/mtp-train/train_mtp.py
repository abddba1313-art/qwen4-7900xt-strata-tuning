# -*- coding: utf-8 -*-
"""train_mtp.py - finetune the MTP draft layer on the dumped residuals.

What it trains: the draft layer's own parameters (fc_embedding / fc_hidden / hyper-connections / attention /
MoE / final mixer), with the shared LM head frozen as the engine has it.

Target: given the verifier's final residual R at cell i and the embedding of token i, predict token i+1.
Loss: cross-entropy on that next token.

The attention is the engine's, not a batch-local one: every cell reads the draft layer's own K/V of all
cells up to its own (dense window, 16:2 heads, partial NEOX rope of 64 dims at base 1e7, gated output).
Those K/V come from precompute_kv.py, which derives them from the same dumped residuals.

    python train_mtp.py --steps 2000 --out data/mtp-ft.safetensors
    python train_mtp.py --check                 # one engine-traced cell through this exact forward
"""
import argparse
import glob
import os
import struct
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mtp_ref import H, HC, NH, HD, NKV, NFF, NEXP, TOPK, EPS, read_dense, read_experts, load_embedding
from mtp_fwd import PACK_MODEL, HC_LR

DEV = os.environ.get("MTP_DEV", "cuda" if torch.cuda.is_available() else "cpu")
MTP_PACK = r"D:\StrataModels\mtp\qwen4-rt-q8-20261207"
BASE_ROPE = 1e7          # gguf qwen4exp.rope.freq_base
N_ROT = 64               # rope.dimension_count: the rotated slice of head_dim


# --------------------------------------------------------------------------- data

def load_records(path):
    """STRATA_MTP_DUMP layout: [int64 n][int64 HCN][n x int32 next_tokens][n * HCN x float R]."""
    d = open(path, "rb").read()
    off, out = 0, []
    while off + 16 <= len(d):
        n, hcn = struct.unpack_from("<qq", d, off)
        if not (0 < n < 200000 and hcn in (8192, 0)):
            break
        off += 16
        tok = np.frombuffer(d, dtype=np.int32, count=n, offset=off).copy(); off += 4 * n
        if hcn == 0:
            continue
        R = np.frombuffer(d, dtype=np.float32, count=n * hcn, offset=off).reshape(n, hcn).copy()
        off += 4 * n * hcn
        if n >= 3:
            out.append((R.astype(np.float32), tok.astype(np.int64)))
    return out


class MtpTorch(torch.nn.Module):
    """The draft layer, same math as mtp_fwd.py but differentiable."""

    def __init__(self, dtype=torch.bfloat16):
        super().__init__()
        t = read_dense(MTP_PACK)
        gate, up, down, _ = read_experts(MTP_PACK)
        self.p = torch.nn.ParameterDict()
        self.names = {}                       # ParameterDict key -> the pack's tensor name
        for k, v in t.items():
            key = k.replace(".", "_")
            assert key not in self.names, key
            self.names[key] = k
            self.p[key] = torch.nn.Parameter(torch.from_numpy(v.copy()))
        self.gate = torch.nn.Parameter(torch.from_numpy(gate.astype(np.float32)))
        self.up = torch.nn.Parameter(torch.from_numpy(up.astype(np.float32)))
        self.down = torch.nn.Parameter(torch.from_numpy(down.astype(np.float32)))
        self.to(dtype)

    @property
    def fc_embedding(self):
        return self.p["fc_embedding_weight"]

    @property
    def fc_hidden(self):
        return self.p["fc_hidden_weight"]

    def t(self, name):
        return self.p[name.replace(".", "_")]


def rms_t(x, w):
    return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS).to(x.dtype) * w


def rope_neox_t(x, pos, base=BASE_ROPE, n_rot=N_ROT):
    """Partial NEOX rope: pairs (i, i + n_rot/2); the tail passes through.  x: [..., head_dim]."""
    half = n_rot // 2
    inv = torch.tensor(base ** (-2.0 * np.arange(half) / n_rot), dtype=torch.float64, device=x.device)
    ang = pos.to(torch.float64)[:, None] * inv[None, :]
    c, s = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    extra = [1] * (x.dim() - 2)
    c = c.view(c.shape[0], *extra, half)
    s = s.view(s.shape[0], *extra, half)
    a, b = x[..., :half], x[..., half:n_rot]
    rot = torch.cat([a * c - b * s, a * s + b * c], dim=-1)
    return torch.cat([rot, x[..., n_rot:]], dim=-1)


def hc_down_t(m, prefix, R, bo_prev=None, inj_prev=None):
    """R: [T, HC, N] -> (Rp, xn, lo, inject), same as fused_gr.hpp's down."""
    T = R.shape[0]
    Rp = R
    if bo_prev is not None:
        g = 2.0 * torch.sigmoid(inj_prev.float() / HC).to(R.dtype)
        Rp = R + bo_prev[:, None, :] * g[:, :, None]
    n = Rp.shape[-1]
    xn = rms_t(Rp, m.t(f"{prefix}.hc_norm.weight").reshape(HC, n))
    flat = xn.reshape(T, HC * n)
    lo = F.silu((flat @ m.t(f"{prefix}.input_mix_weight_down.weight").T) / HC)
    wi = m.p.get(f"{prefix}.block_inject_weight.weight".replace(".", "_"))
    inj = (flat @ wi.T) if wi is not None else None
    return Rp, xn, lo, inj


def hc_up_t(m, prefix, xn, lo):
    T = xn.shape[0]
    g = torch.sigmoid(lo @ m.t(f"{prefix}.input_mix_weight_up.weight").T)
    return (xn.reshape(T, HC * H) * g).reshape(T, HC, H).mean(1)


def qsa_t(m, x, k_raw, v_raw, win_pos, cell):
    """The engine's QSA: q = rms(head_dim) + partial rope; K/V of every cell up to this one (dense window);
    the gate is the second HD of q_proj and never reaches o_proj.

    x [B,H]; k_raw/v_raw [W,NKV,HD] (raw projections); win_pos [W] absolute cell ids; cell [B] this row's id.
    """
    B = x.shape[0]
    qf = (x @ m.t("self_attn.q_proj.weight").T).reshape(B, NH, 2, HD)
    q = rms_t(qf[:, :, 0, :], m.p["self_attn_q_norm_weight"].reshape(1, 1, HD))
    q = rope_neox_t(q, cell)                                             # [B,NH,HD]
    k = rms_t(k_raw, m.p["self_attn_k_norm_weight"].reshape(1, 1, HD))
    k = rope_neox_t(k, win_pos)                                          # [W,NKV,HD]
    G = NH // NKV
    qg = q.reshape(B, NKV, G, HD)
    sc = torch.einsum("bkgd,wkd->bkgw", qg.float(), k.float()) / (HD ** 0.5)      # [B,NKV,G,W]
    vis = win_pos[None, :] <= cell[:, None]                              # [B,W]
    sc = sc.masked_fill(~vis[:, None, None, :], float("-inf"))
    p = torch.softmax(sc, dim=-1)
    o = torch.einsum("bkgw,wkd->bkgd", p, v_raw.float()).to(x.dtype).reshape(B, NH, HD)
    o = o * torch.sigmoid(qf[:, :, 1, :])
    return o.reshape(B, NH * HD) @ m.t("self_attn.o_proj.weight").T


def moe_t(m, x):
    """Router top-8 (softmax of the selected logits) + the gated shared expert, as the engine combines them."""
    T = x.shape[0]
    lg = x @ m.t("mlp.gate.weight").T
    top = torch.topk(lg, TOPK, dim=-1)
    idx, w = top.indices, torch.softmax(top.values, dim=-1)               # [T,8]
    y = torch.zeros(T, H, device=x.device, dtype=x.dtype)
    for t in range(T):
        sel = idx[t]
        xt = x[t].unsqueeze(-1).expand(H, 2).contiguous()                 # rocBLAS needs n>=2
        g8 = torch.stack([(m.gate[int(e)] @ xt)[:, 0] for e in sel])
        u8 = torch.stack([(m.up[int(e)] @ xt)[:, 0] for e in sel])
        h8 = F.silu(g8) * u8
        d8 = torch.stack([(m.down[int(e)] @ h8[k].reshape(NFF, 1).expand(NFF, 2).contiguous())[:, 0]
                          for k, e in enumerate(sel)])
        y[t] = (w[t][:, None] * d8).sum(0)
    sg = torch.sigmoid((x * m.p["mlp_shared_expert_gate_weight"].reshape(1, -1)).sum(-1, keepdim=True))
    sh = (F.silu(x @ m.t("mlp.shared_expert.gate_proj.weight").T) *
          (x @ m.t("mlp.shared_expert.up_proj.weight").T)) @ m.t("mlp.shared_expert.down_proj.weight").T
    return y + sh * sg


def layer_t(m, R, emb, k_raw, v_raw, win_pos, cell):
    """front -> attention half (dense window) -> MLP half -> final mixer.  R: [T,HC*N], emb: [T,N]."""
    T = R.shape[0]
    en = rms_t(emb, m.p["pre_fc_norm_embedding_weight"].reshape(1, -1))
    e = en @ m.fc_embedding.T
    hn = rms_t(R, m.p["pre_fc_norm_hidden_weight"].reshape(1, -1))
    h = hn.reshape(T, HC, H) @ m.fc_hidden.T
    R3 = h + e[:, None, :]

    Rp, xn, lo, inj = hc_down_t(m, "attn_hyper_connection", R3)
    mixed = hc_up_t(m, "attn_hyper_connection", xn, lo)
    o = qsa_t(m, mixed, k_raw, v_raw, win_pos, cell)
    Rp2, xn2, lo2, inj2 = hc_down_t(m, "mlp_hyper_connection", Rp, bo_prev=o, inj_prev=inj)
    mixed2 = hc_up_t(m, "mlp_hyper_connection", xn2, lo2)
    y = moe_t(m, mixed2)
    Rp3, xn3, lo3, _ = hc_down_t(m, "hyper_connection_mixer", Rp2, bo_prev=y, inj_prev=inj2)
    return hc_up_t(m, "hyper_connection_mixer", xn3, lo3)


# --------------------------------------------------------------------------- chunks

def load_chunk(f, kvd):
    """(R, tok, k raw, v raw) for one chunk; kv file from precompute_kv.py."""
    recs = load_records(f)
    R = np.concatenate([r[0] for r in recs], axis=0)
    tok = np.concatenate([r[1] for r in recs], axis=0)
    tag = os.path.basename(f).replace(".bin", "")
    kvp = os.path.join(kvd, f"kv-{tag}.npz")
    kv = np.load(kvp)
    assert kv["k"].shape[0] == R.shape[0], (kvp, kv["k"].shape, R.shape)
    return R, tok, kv["k"], kv["v"]


def check(args):
    """One traced cell through this exact forward, against the engine's logits."""
    from compare_trace import read_trace, read_drafts, rel, corr
    from q6k_head import Q6KHead
    tr = read_trace(os.path.join(args.datadir, "tr1.bin"))
    r0 = tr[0]
    p = r0["p"]
    dr = read_drafts(os.path.join(args.datadir, "tr1.bin.drafts"))
    # window: the prompt dump's cells plus this round's own row
    d = open(os.path.join(args.datadir, "tr1.bin.dump"), "rb").read()
    n, hcn = struct.unpack_from("<qq", d, 0)
    tok = np.frombuffer(d, dtype=np.int32, count=n, offset=16).copy()
    R = np.frombuffer(d, dtype=np.float32, count=n * hcn, offset=16 + 4 * n).reshape(n, hcn).copy()
    R = np.concatenate([R, dr[0]["R"].astype(np.float32)], axis=0)
    tok = np.concatenate([tok, np.array([int(r0["tok"][0])], np.int32)])
    m = MtpTorch(torch.float32)
    # K/V of the whole window, from this forward's own k/v projections
    from mtp_ref import rms
    from mtp_fwd import hc_down, hc_up
    mm = None
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mtp_ref import MtpRef
    mm = MtpRef(load_experts=False)
    emb_all = load_embedding(tok.tolist())
    Rp, _ = mm.front(R, emb_all)
    _, xn, lo, _ = hc_down(mm, "attn_hyper_connection", Rp.reshape(len(tok), HC, H))
    mixed = hc_up(mm, "attn_hyper_connection", xn, lo)
    k_raw = (mixed @ mm["self_attn.k_proj.weight"].T).reshape(len(tok), NKV, HD)
    v_raw = (mixed @ mm["self_attn.v_proj.weight"].T).reshape(len(tok), NKV, HD)

    with torch.no_grad():
        out = layer_t(m, torch.from_numpy(R[p:p + 1]), torch.from_numpy(emb_all[p:p + 1]),
                      torch.from_numpy(k_raw), torch.from_numpy(v_raw),
                      torch.arange(len(tok)), torch.tensor([p]))
    head = Q6KHead()
    lg = head.logits(out[0].numpy())
    st = r0["stages"][9]
    print(f"check: logits rel% {rel(lg, st):.3f} corr {corr(lg, st):.6f}")
    print(f"  argmax mine {int(np.argmax(lg))}  engine {int(np.argmax(st))}  engine draft {r0['drafts'][0]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="one STRATA_MTP_DUMP file (legacy mode)")
    ap.add_argument("--datadir", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--kvd", default=r"D:\StrataSrc\mtp-train\data")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-chunks", type=int, default=6)
    ap.add_argument("--out", default=r"D:\StrataSrc\mtp-train\data\mtp-ft.safetensors")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pat", default="chunk-*.bin")
    ap.add_argument("--freeze-experts", action="store_true")
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--out-log", default="")
    a = ap.parse_args()
    if a.check:
        return check(a)

    files = sorted(glob.glob(os.path.join(a.datadir, a.pat)))[:a.max_chunks]
    if not files:
        raise SystemExit("no chunk-*.bin under " + a.datadir)
    print(f"chunks: {len(files)}  device {DEV}")
    # the engine's head is the GGUF's Q6_K output.weight, NOT the pack's tied bf16 token_embd: their logits
    # correlate at 0.08, so training against the tied one optimizes a different distribution
    from q6k_head import Q6KHead
    head = torch.from_numpy(Q6KHead().all_rows()).to(DEV).to(torch.bfloat16)
    m = MtpTorch().to(DEV)
    if a.freeze_experts:      # chaintune's recipe: experts frozen, 52M of the layer trained
        for prm in (m.gate, m.up, m.down):
            prm.requires_grad_(False)
    trainable = [v for v in m.parameters() if v.requires_grad]
    print(f"trainable tensors {len(trainable)}, params {sum(v.numel() for v in trainable)/1e6:.1f} M")
    opt = torch.optim.AdamW(trainable, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.01)
    per_chunk = max(1, a.steps // len(files))
    step, t0, done = 0, time.time(), 0
    for f in files:
        R, tok, kvk, kvv = load_chunk(f, a.kvd)
        n = R.shape[0]
        print(f"{os.path.basename(f)}: {n} cells")
        kg = torch.from_numpy(kvk).to(DEV)                   # [n,NKV,HD] fp16
        vg = torch.from_numpy(kvv).to(DEV)
        win = torch.arange(n, device=DEV)
        for _ in range(per_chunk):
            if step >= a.steps:
                break
            idx = np.random.randint(1, n - 1, size=a.batch)
            Rb = torch.from_numpy(R[idx]).to(DEV).to(torch.bfloat16)
            src = torch.from_numpy(tok[idx]).to(DEV)
            tgt = torch.from_numpy(tok[idx + 1]).to(DEV)
            with torch.no_grad():
                emb = torch.from_numpy(load_embedding(tok[idx].tolist())).to(DEV).to(torch.bfloat16)
            out = layer_t(m, Rb, emb, kg, vg, win, torch.from_numpy(idx).to(DEV))
            logits = (out @ head.T).float()
            loss = F.cross_entropy(logits, tgt) / a.accum
            loss.backward()
            if (step + 1) % a.accum == 0 or step + 1 == a.steps:
                lr = a.lr * min(1.0, (step + 1) / 20) * 0.5 * (1 + np.cos(np.pi * step / max(1, a.steps)))
                for g in opt.param_groups:
                    g["lr"] = lr
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == 1:
                print(f"  step {step:>4}/{a.steps}  loss {float(loss):.4f}  "
                      f"{(time.time()-t0)/step:.2f} s/step", flush=True)
        del kg, vg, R, kvk, kvv
        torch.cuda.empty_cache()
        done += 1
    if step < a.steps:
        print(f"note: {step} steps run ({done} chunks)")
    # the tensor names carry underscores of their own (input_mix_weight_down.weight): map back through the
    # stored names, never by replace("_", ".") - that silently dropped 28 of 29 dense tensors on export
    sd = {m.names[k]: v.detach().float().cpu().numpy() for k, v in m.p.items()}
    sd["mlp.experts.gate"] = m.gate.detach().float().cpu().numpy()
    sd["mlp.experts.up"] = m.up.detach().float().cpu().numpy()
    sd["mlp.experts.down"] = m.down.detach().float().cpu().numpy()
    from safetensors.numpy import save_file
    save_file({k: np.ascontiguousarray(v) for k, v in sd.items()}, a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()