# -*- coding: utf-8 -*-
"""diff_pack.py - which tensors of a finetuned pack actually changed (export-name check)."""
import sys, numpy as np
sys.path.insert(0, '.')
from mtp_ref import read_dense
a = read_dense(r"D:\StrataModels\mtp\qwen4-rt-q8-20261207")
for tag in sys.argv[1:] or ["qwen4-rt-ft500"]:
    b = read_dense(r"D:\StrataModels\mtp" + "\\" + tag)
    print(f"--- {tag}")
    same = []
    for k in a:
        if k not in b:
            print(f"  MISSING {k}"); continue
        d = float(np.abs(a[k] - b[k]).mean() / max(1e-9, np.abs(a[k]).mean()))
        if d < 1e-7:
            same.append(k)
        else:
            print(f"  changed {d*100:8.3f}%  {k}")
    print(f"  unchanged ({len(same)}): {', '.join(same[:6])}{'...' if len(same)>6 else ''}")
