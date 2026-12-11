#!/bin/bash
# trace run: prod env + trace tap, q8 pack (what the trainer loads), 120-token prompt
cd "D:/Strata/engine-qwen4-0.1.73-q4lite" || exit 1
export HIP_VISIBLE_DEVICES=1
export STRATA_HIPBLASLT_TUNING='D:\Strata\tools\hip\gfx1100-hipblaslt-100500.txt'
export STRATA_HIP_FAST_DEC=0 STRATA_HIP_WMMA=0 STRATA_RDNA_Q6K=1 STRATA_ROUTE_WIN=1 STRATA_SPEC_COST=1 STRATA_TSUM=1
export STRATA_MTP_TRACE="$1"
export STRATA_MTP_DRAFTS="$1.drafts"
export STRATA_MTP_DUMP="$1.dump"
./strata-bdump.exe \
  --pack "D:/StrataModels/packs/qwen4-35b-gsq-iq3xxs-trunk40" \
  --native "E:/models/qwen4-35b/qwen4-35b-gsq-iq3xxs-trunk40.gguf" \
  --native-dense-gguf "E:/models/qwen4-35b/qwen4-35b-gsq-iq3xxs-trunk40.gguf" \
  --ple-gguf "E:/models/qwen4-35b/Qwen4-35B-A3B-engram-Q8_0.gguf_file" \
  --ple-io direct \
  --expert-profile "E:/models/qwen4-35b/expert-profile-40x256.bin" \
  --expert-cache auto --prefill 32000 \
  --mtp "D:/StrataModels/mtp/qwen4-rt-q8-20261207" --spec 4 \
  --kv fp16 --max-context 8192 --vram-reserve-mib 512 \
  --tokens-file "D:/Strata/_tests/up0228/ids120.txt" --max-new "${2:-8}"
