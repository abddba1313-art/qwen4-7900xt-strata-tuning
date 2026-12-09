# -*- coding: utf-8 -*-
"""patch_audit.py - before declaring a source tree "cannot run Qwen4-35B-A3B", audit it against the
known-required fix set.  Every one of these was once missing from a public tree and produced a
*SILENT* wrong-output or startup failure, not a clean error (2026-12-09 lesson).

Usage: python -X utf8 patch_audit.py <tree-root> [<tree-root> ...]
Exit code = number of REQUIRED items missing in the first tree (0 = all present).
"""
import pathlib
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# (key, required?, relative path, marker substring, what breaks without it)
CHECKS = [
    ("7835-qsa-geometry", True, "engine/src/prefill/kernels.cu", "QSA_QW",
     "q-split/gate_attn write 24 heads over a 16-head model -> #879 non-finite logits / all-zero output"),
    ("ple-table-rows", True, "engine/include/strata/core/geometries/q4_lite.hpp", "ple_table_rows = 160003584",
     "PLE rows read at Flash-Next's 320,001,536 stride -> prompt read as gibberish"),
    ("ple-rows-wired", True, "engine/include/strata/kernels/ngram.hpp", "kCompiledGeometry.ple_table_rows",
     "PLE_TABLE_ROWS still a hard-coded constant"),
    ("iq2-down-formats", True, "engine/src/kernels/cuda/iq_kernels.cu", "X(16) X(17) X(22)",
     "GSQ-RCO down types IQ2_XXS/XS/S refused at startup: no GPU kernels"),
    ("q4v-wmma-signed", True, "engine/src/kernels/cuda/qsa_prompt_attn.cu", "fabsf(S.vs[warp][lane])",
     "q4_0 scale d can be negative; vmax>0 bound zeroes V -> output all one token"),
    ("parity-k8v4-arm", True, "engine/src/kernels/qsa_prompt_attn_parity.cpp", "fmt == 3",
     "no kernel-level acceptance for the k8v4 pools the engine actually runs"),
    ("rdna-gr-geometry", False, "engine/src/kernels/cuda/rdna_gr.cu", "kCompiledGeometry.hc_lr",
     "hyper-connection read hard-coded to Flash-Next width (jordan 0007)"),
    ("dflash2-param", False, "engine/src/core/dflash2.cpp", "dflash2_attention_mode.hpp",
     "DFlash2 drafter shape hard-coded to Flash-Next; --draft dflash2 refuses Qwen4 packs"),
    ("gguf-fused-split", False, "engine/include/strata/artifact/gguf_reader.hpp", "split_fused_qwen4",
     "raw fused attn_qkv_gate GGUF not split into views (packs already split; only raw-shard feeds need it)"),
]


def audit(root):
    root = pathlib.Path(root)
    missing_req = 0
    print("== %s" % root)
    for key, req, rel, marker, why in CHECKS:
        p = root / rel
        ok = p.exists() and marker in p.read_text(encoding="utf-8", errors="replace")
        tag = "PRESENT" if ok else ("MISSING-REQUIRED" if req else "missing-optional")
        if not ok and req:
            missing_req += 1
        print("  %-18s %-16s %s" % (key, tag, "" if ok else why))
    return missing_req


def main():
    roots = sys.argv[1:] or [r"D:\StrataSrc\pr7774\src"]
    first = None
    for r in roots:
        n = audit(r)
        if first is None:
            first = n
    print("REQUIRED missing in first tree: %d" % first)
    return first


if __name__ == "__main__":
    sys.exit(main())