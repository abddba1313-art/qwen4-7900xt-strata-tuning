# -*- coding: utf-8 -*-
"""q6k_head.py - the draft layer's head: output.weight from the model GGUF, type 14 = Q6_K.

The pack's index has output.weight at offset 0 / 0 bytes (tied to token_embd there), but the engine serves
the head from the GGUF's own output.weight, which is Q6_K (STRATA_RDNA_Q6K=1 in production).  A bf16
token_embd head gives logits with correlation 0.08 against the engine's, i.e. a different matrix.

GGUF layout: header, then tensor infos; the data section starts at the first 32-byte boundary after them.
"""
import struct

import numpy as np

GGUF = r"E:\models\qwen4-35b\qwen4-35b-gsq-iq3xxs-trunk40.gguf"
QK_K = 256
# bytes per 256 values: ql 128 + qh 64 + scales 16 (int8) + d (fp16)
Q6K_BLOCK = 210


def read_header(path):
    f = open(path, "rb")
    magic = f.read(4)
    assert magic == b"GGUF", magic
    ver, = struct.unpack("<I", f.read(4))
    nt, nkv = struct.unpack("<QQ", f.read(16))

    def rstr():
        n, = struct.unpack("<Q", f.read(8))
        return f.read(n).decode("utf-8", "replace")

    def rval(t):
        if t in (0, 1, 7):
            return f.read(1)[0]
        if t in (2, 3):
            return struct.unpack("<H", f.read(2))[0]
        if t in (4, 5, 6):
            return struct.unpack("<I" if t == 4 else ("<i" if t == 5 else "<f"), f.read(4))[0]
        if t == 8:
            return rstr()
        if t == 9:
            at, = struct.unpack("<I", f.read(4))
            n, = struct.unpack("<Q", f.read(8))
            return [rval(at) for _ in range(n)]
        if t in (10, 11, 12):
            return struct.unpack("<Q" if t == 10 else ("<q" if t == 11 else "<d"), f.read(8))[0]
        raise ValueError(f"kv type {t}")

    meta = {}
    for _ in range(nkv):
        k = rstr()
        t, = struct.unpack("<I", f.read(4))
        meta[k] = rval(t)
    tens = {}
    for _ in range(nt):
        name = rstr()
        nd, = struct.unpack("<I", f.read(4))
        dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
        t, = struct.unpack("<I", f.read(4))
        off, = struct.unpack("<Q", f.read(8))
        tens[name] = (t, dims, off)
    align = int(meta.get("general.alignment", 32))
    data0 = (f.tell() + align - 1) // align * align
    f.close()
    return meta, tens, data0


def dequant_q6_k(blob, rows, cols):
    """blob: raw Q6_K bytes of a [cols, rows] tensor (cols = outermost).  Returns float32 [cols, rows]."""
    assert cols % QK_K == 0, cols
    nblk = cols // QK_K
    b = np.frombuffer(blob, dtype=np.uint8).reshape(rows * nblk, Q6K_BLOCK)
    d = np.ascontiguousarray(b[:, 208:210]).view(np.float16).reshape(-1).astype(np.float32)
    ql = b[:, 0:128].astype(np.int32)          # unsigned nibbles: ggml reads the bytes then (int8_t) the 6-bit value
    qh = b[:, 128:192].astype(np.int32)
    sc = b[:, 192:208].view(np.int8).astype(np.float32)
    out = np.empty((rows * nblk, QK_K), dtype=np.float32)
    for half in range(2):
        qlh_lo = ql[:, half * 64:half * 64 + 32] & 0x0F
        qlh_hi = ql[:, half * 64:half * 64 + 32] >> 4
        qlh_lo2 = ql[:, half * 64 + 32:half * 64 + 64] & 0x0F
        qlh_hi2 = ql[:, half * 64 + 32:half * 64 + 64] >> 4
        qhh = qh[:, half * 32:(half + 1) * 32]
        segs = (qlh_lo | ((qhh & 3) << 4),
                qlh_lo2 | (((qhh >> 2) & 3) << 4),
                qlh_hi | (((qhh >> 4) & 3) << 4),
                qlh_hi2 | (((qhh >> 6) & 3) << 4))
        sch = sc[:, half * 8:(half + 1) * 8]
        for j, q in enumerate(segs):
            o = half * 128 + j * 32
            # each 16-value run of the block has its own int8 scale: sc[2j] for l<16, sc[2j+1] for l>=16
            pair = np.stack([d * sch[:, 2 * j], d * sch[:, 2 * j + 1]], axis=1)      # (nblk, 2)
            out[:, o:o + 32] = (q - 32) * np.repeat(pair, 16, axis=1)
    return out.reshape(rows, cols)


class Q6KHead:
    """logits = x . w_v for every vocab row; computed in batches so the dequantized weights stay small."""

    def __init__(self, path=GGUF, name="output.weight", batch=16384):
        self.path = path
        meta, tens, data0 = read_header(path)
        t, dims, off = tens[name]
        assert t == 14, f"{name}: ggml type {t} (expected 14 = Q6_K)"
        self.n_embd, self.n_vocab = int(dims[0]), int(dims[1])
        self.off = data0 + off
        self.batch = batch
        self.shape = (self.n_vocab, self.n_embd)
        self._b = None

    def rows(self, i0, i1):
        if self._b is None:
            self._b = open(self.path, "rb")
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r", offset=self.off,
                                 shape=(self.n_vocab * self.n_embd // QK_K * Q6K_BLOCK,))
        blob = np.asarray(self._mm[i0 * self.n_embd // QK_K * Q6K_BLOCK:
                                    i1 * self.n_embd // QK_K * Q6K_BLOCK])
        return dequant_q6_k(blob, i1 - i0, self.n_embd)

    def all_rows(self, dtype=np.float32):
        """the whole [n_vocab, n_embd] matrix (1 GB as bf16), for a training loop that needs the head as a weight."""
        out = np.empty(self.shape, dtype=dtype)
        for i0 in range(0, self.n_vocab, self.batch):
            i1 = min(self.n_vocab, i0 + self.batch)
            out[i0:i1] = self.rows(i0, i1).astype(dtype)
        return out

    def logits(self, x):
        x = np.asarray(x, np.float32).reshape(-1)
        out = np.empty(self.n_vocab, np.float32)
        for i0 in range(0, self.n_vocab, self.batch):
            i1 = min(self.n_vocab, i0 + self.batch)
            out[i0:i1] = self.rows(i0, i1) @ x
        return out


def main():
    h = Q6KHead()
    print(f"head: {h.n_vocab} x {h.n_embd}  Q6_K at data offset {h.off}")
    w = h.rows(0, 4)
    print(f"first 4 rows: mean|.| {np.abs(w).mean():.5f} max|.| {np.abs(w).max():.4f}")


if __name__ == "__main__":
    main()