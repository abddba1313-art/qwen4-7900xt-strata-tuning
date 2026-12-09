# -*- coding: utf-8 -*-
"""accept_gate.py - the deployment gate: a candidate engine exe must (1) stay coherent on a REAL
chat prompt and (2) reproduce the reference exe's greedy tokens exactly, before any speed claim.

Why: synthetic token-id prompts hide numerical breakage (the model repeats tokens on garbage input
anyway), and tok/s alone once passed a build whose V projection was all zeros (2026-12-09).

Usage (control python):
  python -X utf8 accept_gate.py --ref <exe> --cand <exe> --config <run.json> [--prompt "..."] [--max-new 48]
Checks:
  COHERENCE  candidate's greedy continuation of a real chat prompt: no >=8-token run, no repeated
             token trigram x4, not mostly whitespace/punct/digits, has real words.
  PARITY     candidate ids == reference ids over the first --parity-n (default 32) generated tokens.
Exit 0 = both pass; 1 = a check failed; 2 = a run failed.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import pathlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = pathlib.Path(__file__).resolve().parent
TOOLS = pathlib.Path(r"D:\StrataSrc\pr7774\src\terminal\tools")
sys.path.insert(0, str(TOOLS))
import strata_tokenizer as ST  # noqa: E402

DEFAULT_PROMPT = ("Say hello in exactly five words, then explain in one more sentence why you "
                  "chose those words.")


def load_tokenizer(pack_dir):
    t = pathlib.Path(pack_dir) / "tokenizer"
    vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for s, i in vocab.items():
        tokens[i] = s
    merges = (t / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((t / "token_type.json").read_text(encoding="utf-8"))
    cfg = json.loads((t / "tokenizer.json").read_text(encoding="utf-8"))
    tk = ST.Tokenizer(tokens, merges, types, pre=cfg.get("pre", "qwen35"),
                      special_ids=cfg.get("special_ids") or {})
    return tk, t


def chat_ids(tk, tdir, prompt):
    # render with the LIVE control plane's ChatTemplate (same jinja settings + {% generation %} no-op
    # extension as serve), so the gate's prompt is byte-identical to what serve would send
    live = pathlib.Path(r"C:\Users\abd\AppData\Local\Strata\components\control")
    act = json.loads((live / "active.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(live / act["folder"]))
    from serve.frontend import ChatTemplate
    text = ChatTemplate(tdir / "chat_template.jinja").render(
        messages=[{"role": "user", "content": prompt}], add_generation_prompt=True)
    return tk.encode(text, parse_special=True)


def run_exe(exe, cfg, ids_file, max_new, tag):
    eng = pathlib.Path(exe).parent
    args = [exe, "--gpu", str(cfg.get("gpu", 1))] + list(cfg["args"]) + [
        "--tokens-file", str(ids_file), "--max-new", str(max_new), "--temperature", "0"]
    env = dict(os.environ)
    env["PATH"] = str(eng / "rocm" / "bin") + os.pathsep + env.get("PATH", "")
    env.update(cfg.get("env", {}))
    log = HERE / ("gate-%s.log" % tag)
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        r = subprocess.run(args, cwd=str(eng), env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=1800)
    txt = log.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^output\s*:\s*([-\d ]+)$", txt, re.M)
    ids = [int(x) for x in m.group(1).split()] if m else []
    return r.returncode, ids, log


def coherence(ids, tk):
    if not ids:
        return False, "no output tokens"
    run = best = 1
    for a, b in zip(ids, ids[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    if best >= 8:
        return False, "same token %d times in a row" % best
    tri = {}
    for i in range(len(ids) - 2):
        k = tuple(ids[i:i + 3])
        tri[k] = tri.get(k, 0) + 1
    rep = max(tri.values()) if tri else 0
    if rep >= 4:
        return False, "a token trigram repeats %d times" % rep
    text = tk.decode(ids)
    letters = sum(c.isalpha() for c in text)
    junk = sum((c.isspace() or c in ".,;:!?-_*#\\|/\"'`()[]{}<>~" or c.isdigit()) for c in text)
    if letters < 8:
        return False, "almost no words (%d letters)" % letters
    if junk > 0.7 * max(1, len(text)):
        return False, "%.0f%% whitespace/punct/digits" % (100.0 * junk / len(text))
    return True, "ok (%d letters, longest run %d, trigram x%d)" % (letters, best, rep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--pack", default=r"D:\StrataModels\packs\qwen4-35b-gsq-iq3xxs-trunk40")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--parity-n", type=int, default=32)
    a = ap.parse_args()
    cfg = json.loads(pathlib.Path(a.config).read_text(encoding="utf-8"))
    tk, tdir = load_tokenizer(a.pack)
    ids = chat_ids(tk, tdir, a.prompt)
    ids_file = HERE / "gate-prompt-ids.txt"
    ids_file.write_text(" ".join(map(str, ids)), encoding="utf-8")
    print("prompt: %d chat-template tokens" % len(ids), flush=True)
    rc_r, ref_ids, log_r = run_exe(a.ref, cfg, ids_file, a.max_new, "ref")
    rc_c, cand_ids, log_c = run_exe(a.cand, cfg, ids_file, a.max_new, "cand")
    if rc_r != 0 or rc_c != 0 or not ref_ids or not cand_ids:
        print("GATE ERROR: run failed ref=%s cand=%s (%s / %s)" % (rc_r, rc_c, log_r, log_c))
        return 2
    ok_c, why_c = coherence(cand_ids, tk)
    ok_r, why_r = coherence(ref_ids, tk)
    n = min(a.parity_n, len(ref_ids), len(cand_ids))
    div = next((i for i in range(n) if ref_ids[i] != cand_ids[i]), None)
    ok_p = div is None
    print("COHERENCE ref : %s (%s)" % ("PASS" if ok_r else "FAIL", why_r))
    print("COHERENCE cand: %s (%s)" % ("PASS" if ok_c else "FAIL", why_c))
    print("PARITY first %d: %s%s" % (n, "PASS" if ok_p else "FAIL",
          "" if ok_p else " (first divergence at token %d: ref %d cand %d)" % (div, ref_ids[div], cand_ids[div])))
    print("ref  text: %r" % tk.decode(ref_ids[:24])[:160])
    print("cand text: %r" % tk.decode(cand_ids[:24])[:160])
    good = ok_c and ok_p
    print("GATE: %s" % ("PASS" if good else "FAIL"))
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())