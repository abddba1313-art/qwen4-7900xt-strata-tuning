# -*- coding: utf-8 -*-
"""mtp_ref.py - a PyTorch re-implementation of the MTP draft layer, for aligning against the engine.

Scope of this file, in order:
  1. weight loading (dense.bin's 29 tensors + experts.bin's 256 routed experts, from the rt pack)
  2. the front: e = fc_embedding(rms(emb)*(1+w)), h = fc_hidden(rms(R)*(1+w)), R' = h + e
  3. hyper-connection read/write (shared by attention and MLP)
  4. QSA attention (own K/V, rope)
  5. MoE (256 routed top-k + shared expert)
  6. the final mixer and the draft head -> argmax

Everything here is a transcription of engine/src/core/mtp.cpp (record_front / record_rest).  Weights come from
the Q8_0 pack the engine actually serves, so a mismatch means my transcription is wrong, not the data.
"""
import os
import struct
import sys

import numpy as np

PACK = r"D:\StrataModels\mtp\qwen4-rt-q8-20261207"
H, HC, NH, HD, NKV = 2048, 4, 16, 256, 2       # n_embd, streams, heads, head_dim, kv heads
NFF = 512                                      # shared-expert / routed-expert hidden width
NEXP, TOPK = 256, 8
EPS = 1e-6


# ----------------------------------------------------------------------------- load

def read_dense(root):
    tensors, blob = {}, open(os.path.join(root, "dense.bin"), "rb").read()
    for line in open(os.path.join(root, "dense.txt"), encoding="utf-8").read().splitlines():
        name, kind, rows, cols, off, byt = line.split()
        rows, cols, off, byt = int(rows), int(cols), int(off), int(byt)
        seg = blob[off:off + byt]
        if kind == "f32":
            a = np.frombuffer(seg, dtype=np.float32).reshape(rows, cols).copy()
        elif kind == "bf16":
            u = np.frombuffer(seg, dtype=np.uint16).reshape(rows, cols)
            a = (u.astype(np.uint32) << 16).view(np.float32).copy()
        elif kind == "q8_0":
            a = dequant_q8_0(seg, rows, cols)
        else:
            raise ValueError(f"{name}: kind {kind}")
        tensors[name] = a
    return tensors


def dequant_q8_0(seg, rows, cols):
    """ggml Q8_0: blocks of 32 values, each = fp16 d + 32 int8; value = d * q."""
    nblk = cols // 32
    assert len(seg) == rows * nblk * 34, (rows, cols, len(seg))
    out = np.empty((rows, cols), dtype=np.float32)
    b = np.frombuffer(seg, dtype=np.uint8).reshape(rows, nblk, 34)
    d = np.ascontiguousarray(b[:, :, :2]).view(np.float16).reshape(rows, nblk).astype(np.float32)   # fp16 scale
    q = b[:, :, 2:].view(np.int8).astype(np.float32)
    out[:] = (d[:, :, None] * q).reshape(rows, cols)
    return out


def read_experts(root):
    meta = {}
    for line in open(os.path.join(root, "experts.txt"), encoding="utf-8").read().splitlines():
        k, v = line.split()
        meta[k] = int(v) if k != "format" else v
    blob = open(os.path.join(root, "experts.bin"), "rb").read()
    ne, blob_bytes = meta["n_expert"], meta["blob_bytes"]
    assert len(blob) == ne * blob_bytes, (len(blob), ne * blob_bytes)
    gu_row = H // 32 * 34          # Q8_0 row of H values
    d_row = NFF // 32 * 34
    gate = np.empty((ne, NFF, H), dtype=np.float32)
    up = np.empty((ne, NFF, H), dtype=np.float32)
    down = np.empty((ne, H, NFF), dtype=np.float32)
    for e in range(ne):
        base = e * blob_bytes
        g = blob[base:base + NFF * gu_row]
        u = blob[base + NFF * gu_row:base + 2 * NFF * gu_row]
        d = blob[base + 2 * NFF * gu_row:base + blob_bytes]
        gate[e] = dequant_q8_0(g, NFF, H)
        up[e] = dequant_q8_0(u, NFF, H)
        down[e] = dequant_q8_0(d, H, NFF)
    return gate, up, down, meta


# ----------------------------------------------------------------------------- kernels

def rms(x, w=None, eps=EPS):
    """x: [..., N] floats.  w already carries Gemma's 1+w."""
    n = x.shape[-1]
    s = np.sqrt((x.astype(np.float64) ** 2).mean(axis=-1, keepdims=True) + eps).astype(np.float32)
    y = x / s
    return y * w if w is not None else y


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def rope(x, pos, n_head, head_dim, base=1000000.0):
    """x: [T, n_head*head_dim] interleaved (cos,sin) rotation, HF convention."""
    T = x.shape[0]
    half = head_dim // 2
    inv = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    ang = np.arange(T, dtype=np.float32)[:, None] * inv[None, :] + pos
    cos, sin = np.cos(ang), np.sin(ang)
    v = x.reshape(T, n_head, half, 2)
    v0, v1 = v[..., 0], v[..., 1]
    o0 = v0 * cos[:, None] - v1 * sin[:, None]
    o1 = v0 * sin[:, None] + v1 * cos[:, None]
    return np.stack([o0, o1], axis=-1).reshape(T, n_head * head_dim)


# ----------------------------------------------------------------------------- model

class MtpRef:
    def __init__(self, pack=PACK, load_experts=True):
        self.t = read_dense(pack)
        self.E = read_experts(pack) if load_experts else None
        self._cache = {}

    def __getitem__(self, k):
        return self.t[k]

    # ---- hyper-connection: the read half and the write half
    def hc_read(self, prefix, R):
        """R: [T, HC, N] -> mixed [T, N] and the 4 per-stream weights lo [T, HC, hc_lr]."""
        N = R.shape[-1]
        x = R.reshape(R.shape[0], HC * N)
        xn = rms(x, self[f"{prefix}.hc_norm.weight"])
        lo = xn @ self[f"{prefix}.input_mix_weight_down.weight"].T        # [T, 256]
        mixed = lo @ self[f"{prefix}.input_mix_weight_up.weight"].T        # [T, N]
        return mixed, lo

    def hc_write(self, prefix, R, y, lo):
        """the block output y [T, N] folded back: R += y * 2*sigmoid(inject/hc) per stream."""
        N = R.shape[-1]
        inj = self[f"{prefix}.block_inject_weight.weight"]                 # [HC, 8192] -> take rows
        hc_lr = lo.shape[-1]
        # inject has HC rows of HC*N; the kernel reads the last hc_lr*? each stream's own mix
        x = np.concatenate([lo, np.zeros((lo.shape[0], HC), np.float32)], axis=-1)  # placeholder, refined below
        raise NotImplementedError("hc_write: needs the exact inject layout from native_hc_write")

    # ---- front
    def front(self, R, emb):
        """R: [T, HC*N] (device layout, streams concatenated).  emb: [T, N] token embeddings."""
        T = R.shape[0]
        en = rms(emb, self["pre_fc_norm_embedding.weight"])
        e = en @ self["fc_embedding.weight"].T                            # [T, N]
        # the norm runs over the whole HC*N row, then fc_hidden is applied PER STREAM (mtp.cpp: the c0 loop steps
        # by N over T*HC rows), and e is broadcast onto every stream (add_streams_broadcast).
        hn = rms(R.reshape(T, HC * H), self["pre_fc_norm_hidden.weight"])
        h = hn.reshape(T, HC, H) @ self["fc_hidden.weight"].T              # [T, HC, N]
        Rp = (h + e[:, None, :]).reshape(T, HC * H)
        return Rp, e



PACK_MODEL = r"D:\StrataModels\packs\qwen4-35b-gsq-iq3xxs-trunk40"


def load_embedding(tok_ids, pack=PACK_MODEL):
    """token_embd.weight is bf16 [2048, 248320] in the main pack's dense.bin at a fixed offset (index.txt)."""
    rec = None
    for line in open(os.path.join(pack, "index.txt"), encoding="utf-8").read().splitlines():
        if line.startswith("token_embd.weight "):
            rec = line.split()
            break
    assert rec is not None, "token_embd.weight not in the pack index"
    kind, off, nbytes, rows, cols = int(rec[2]), int(rec[3]), int(rec[4]), int(rec[7]), int(rec[8])
    assert kind == 4, f"token_embd kind {kind} (expected bf16)"
    mm = np.memmap(os.path.join(pack, "dense.bin"), dtype=np.uint16, mode="r",
                   offset=off, shape=(nbytes // 2,))
    out = np.empty((len(tok_ids), H), dtype=np.float32)
    for i, tid in enumerate(tok_ids):
        assert 0 <= tid < cols, tid
        # layout: [rows=N(2048), cols=vocab] -> the token's column
        col = mm[tid * rows:(tid + 1) * rows].astype(np.uint32) << 16
        out[i] = col.view(np.float32)
    return out


def main():
    m = MtpRef(load_experts=False)
    print("dense tensors:", len(m.t))
    for k in ("fc_embedding.weight", "fc_hidden.weight", "pre_fc_norm_hidden.weight",
              "self_attn.q_proj.weight", "attn_hyper_connection.input_mix_weight_down.weight"):
        a = m[k]
        print(f"  {k:52s} {str(a.shape):14s} mean|.| {np.abs(a).mean():.6f} max|.| {np.abs(a).max():.4f}")
    # front on the dumped R
    d = open(r"D:\StrataSrc\mtp-train\data\mtpR-probe.bin", "rb").read()
    n, hcn = struct.unpack_from("<qq", d, 0)
    tok = np.frombuffer(d, dtype=np.int32, count=n, offset=16)
    R = np.frombuffer(d, dtype=np.float32, count=n * hcn, offset=16 + 4 * n).reshape(n, hcn)
    print(f"\ndumped R: n={n} hcn={hcn} tokens[0:4]={tok[:4].tolist()}")
    print(f"  R mean|.| {np.abs(R).mean():.5f} max|.| {np.abs(R).max():.3f}")
    emb = load_embedding(tok)
    Rp, e = m.front(R, emb)
    print(f"  front -> e mean|.| {np.abs(e).mean():.5f}  R' mean|.| {np.abs(Rp).mean():.5f} max|.| {np.abs(Rp).max():.3f}")


if __name__ == "__main__":
    main()