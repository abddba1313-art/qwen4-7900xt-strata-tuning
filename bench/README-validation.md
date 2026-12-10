# 验证工具（2026-12-11 那一轮）

这四个脚本是本轮所有结论的**证据生成器**——没有它们，下面那些数字都只是转述。
全部在 RX 7900 XT (gfx1100) + Windows HIP + Strata 0.1.73 (pr7774 树) 上跑过。

> **用前必改**：每个脚本头部都有 `BASE_CFG` / `EXE` / `PY` / `SERVE` / `LEARNED` 这类常量，
> 指向作者的机器（`D:\Strata\...`、`E:\models\...`）。把它们改成你自己的路径，否则起不来。

## 1. `wpe_ab.py` — waves_per_eu 的两臂 A/B

**要回答**：把 `amdgpu_waves_per_eu(6)` 从「只有 Q2_0 down」放开到「全格式全方向」，prefill 会不会更快？

- 假说来源：Avalon 的 `moe-f16.cu` 无条件设 6，并自记 gate/up +10.3%、down +15.8%。
- 跑法：两臂（基线 exe / 改后 exe），46,900-token 合成 prompt，只测 prefill。
- 判据：`B/A` 比值。**本机结果 0.9990（−0.10%），假说否证。**
- 注意：两版 exe 必须放进同一个有 DLL 的目录，裸目录启动会 `0xC06D007E`。

## 2. `kld_downiq.py` — DOWN_IQ 的质量门

**要回答**：把 IQ2/IQ3 系的 down 接进融合核（`STRATA_PF_DOWN_IQ=1`），质量掉多少？

- 参考臂 = `STRATA_PF_DOWN_IQ=0`（反量化 + FP16 GEMM 旧路），测试臂 = 默认新路。
- 方法：teacher-forced，同 token 流，8 个位置，`--max-new 1`（dump 严格 `24 + 4*n_vocab` 字节）。
- 判据：KLD mean / top-1 一致率，同一把尺去比已上线的 KV 档。
- **本机结果**：KLD mean 0.001119、top-1 8/8；对照 int8 KV 0.00135、q4_0 0.01168、k8v4 0.02025。
- 注意：只有 `STRATA_LOGITS_DUMP` 环境变量通道有效，`--dump-logits` 会打日志但落盘 0 字节。

## 3. `speccheck.py` — 草稿器到底有没有坏

**要回答**：DFlash2 在某棵树上「接受率 0」，是草稿输出垃圾，还是目标模型不认？

- 起 serve，发三个真实 prompt（短中文 / 代码 / 叙述），同时看**接受率**和**输出文本**。
- 判据：接受率 + 输出去重度，不能只看 tok/s（这是踩过的坑）。
- **本机结果**：接受 24.2% / 38.9% / 57.9%，速度 139.8 / 185.5 / 236.8 tok/s → 草稿没坏。
- 注意：`content` 为空时先查 `completion_tokens_details.reasoning_tokens`——thinking 会把 token 全吃掉，
  `finish_reason: length` 不是退化。

## 4. `mtp_vs_df2.py` — MTP 与 DFlash2 的同口径对比

**要回答**：uncensored 档该用 MTP 还是 DFlash2？

- 两臂只改草稿参数（临时 json），**不动生产配置**；46,900 token、256 generated、temp 1.0、每臂 2 轮。
- 判据：decode 均值 + 接受率 + **prefill 不能回退**。
- **本机结果**：MTP 157.2（接受 51.0/65.8%）vs DFlash2 144.8（30.5/27.8%）→ DFlash2 更慢 8%；
  prefill 4,353 vs 4,372（+0.4%，噪声）。
- **坑**：`--draft dflash2` 必须带 `--mtp-draft-vocab`（或 `--mtp DIR` 里的 `draft_vocab.bin`），
  只删 `--mtp` 会直接退出。

## 读这些数字时的口径

- 噪声带：同代码重跑极差可达 ±0.5%，别把 0.3% 当收益。
- prefill 与 decode 是两个入口：本仓库的 generate 口径（`prefill N tokens in ... -> tok/s`）和
  serve 口径（`prompt N tokens = ... read in ...`）不可混引。
- 每个脚本跑完都会留下 `*.engine.log` / `*.serve.log`，出争议时以日志原文为准。