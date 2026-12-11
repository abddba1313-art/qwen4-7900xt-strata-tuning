# -*- coding: utf-8 -*-
"""mk_chat_prompts.py - wrap the questions in the chat template so `generate` produces natural text."""
import os, sys
from transformers import AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_serve_topk import QUESTIONS

tk = AutoTokenizer.from_pretrained(r"D:\StrataSrc\mtp-train\qwen4-tok", trust_remote_code=True)
hdr = "<|im_start|>user\n"
tail = "<|im_end|>\n<|im_start|>assistant\n"
for i, q in enumerate(QUESTIONS):
    ids = tk.encode(hdr + q + tail)
    open(os.path.join(r"D:\StrataSrc\mtp-train\data", f"chat-{i}.txt"), "w", encoding="utf-8").write(",".join(map(str, ids)))
    print(i, len(ids), ids[:6])
