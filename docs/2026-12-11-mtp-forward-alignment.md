# MTP 草稿层：前向对齐、链式微调、软蒸馏定案（2026-12-11）

这一轮把「训练用的 MTP 前向」和「引擎真正跑的那一层」逐段对齐，然后在这条正确的前向上做链式微调，
最后用引擎导出的真值 top-20 把「软蒸馏」这条路线量到底。结论先给：

| 项 | 结果 |
|---|---|
| 前向对齐 | **4/4 轮 argmax 与引擎 draft 相同**（对齐前 7/7 mismatch） |
| 链式 4 步 + 冻结专家（chain4b） | 离线四步全优 +1.1~1.8 点，线上 tok/step **+4.2%**、decode **+3.1%**，已上线 |
| 软蒸馏（引擎真 top-20） | CE 降 31%，但期望接受率 **−2.7 点** → 不上线，路线关闭 |
| 生产 | `--mtp` = `qwen4-rt-chain4b`（备份 `.bak-pre-chain4b`） |

---

## 1. 前向对齐：三处读取错误 + 一个结构误解

`engine/src/core/mtp.cpp` 的 `record_front` / `record_rest` 是唯一真源，但直接照注释写会错三处，
另外「attention 看什么」此前完全理解错了：

1. **head 不是 pack 里 tied 的 bf16 `token_embd`，而是 GGUF 的 `output.weight` = Q6_K。**
   pack 的 index 写 `output.weight kind 0 off 0 bytes 0`（看似 tied），引擎实际取 GGUF 的 Q6_K
   （`STRATA_RDNA_Q6K=1`）。用 tied bf16 当 head：logits 与引擎 corr **0.08**、argmax 永远落在 114180/37，
   这就是此前「7/7 mismatch 且 argmax 反复出现 114180」的真因。
   读取器 `tools/mtp-train/q6k_head.py`：每 256 值块 = `ql[128] + qh[64] + scales[16] + d[2] = 210 B`，
   **每 16 个值一个 int8 scale**（`sc[2j]` / `sc[2j+1]`），ql/qh 必须按**无符号**字节取 nibble。

2. **rope 是 NEOX 部分旋转**：`n_rot=64`（只转前 64 维）、配对 `(i, i+32)`、`freq_base=1e7`
   （gguf `qwen4exp.rope.freq_base`，用 1e6 时 qcur 偏差 11.7%）、位置 = cell 序号。

3. **q_norm 的作用域是 head_dim=256**：q_proj 输出 8192 = 16 × (q 256 | gate 256)，q 取前 256 在 256 内做 RMSNorm
   再 rope；gate 取**未归一化**的后 256，sigmoid 乘在 attention 输出上，不进 o_proj。

4. **attention 是草稿层自己 K/V 的全窗口稠密注意力**，不是「窗口内 batch 互看」。
   `Prefill::draft_kv`（E-9）为 prompt 的每个 cell 算 k/v 并 append（v 直接存，k 走 per-head rms + rope），
   每一轮 decode 再 append 自己那一格。所以要复算某个 cell，必须先把窗口内每一格的 front → hyper-connection
   read → k/v 都建出来。

### 证据（`tools/mtp-train/compare_rounds.py`，生产 exe + q8 包，120 token prompt）

| 轮 | cell p | attn rel% | bo rel% | logits rel% | 本实现 argmax | 引擎 draft |
|---|---|---|---|---|---|---|
| 0 | 119 | 0.413 | 1.849 | 1.407 | 16 | 16 |
| 1 | 120 | 0.655 | 1.877 | 0.842 | 13 | 13 |
| 2 | 121 | 0.392 | 1.663 | 1.573 | 15 | 15 |
| 3 | 122 | 0.521 | 1.704 | 1.317 | 23 | 23 |

残差 1% 量级来自引擎的 Q8_1 输入量化与 Q6_K head，不是结构差异。

### 引擎侧新增的两个诊断钩子（旁路，不设环境变量不进分支）

| 环境变量 | 位置 | 内容 |
|---|---|---|
| `STRATA_MTP_TRACE` | `mtp.cpp` `record_front` / `record_rest` | 9 段中间量：R′ / mixed(attn hc) / qcur / attn / bo / mixed(mlp hc) / y(MoE) / sample / head logits |
| `STRATA_MTP_TOPK` | `verify.cpp` lm_head 段 | 每 cell：**采样 token + top-20(id/prob) + 同 cell 残差**（32 KB/cell） |

`STRATA_MTP_TRACE` 的关键实现约束：graph capture 里不能 sync copy，必须 pinned 缓冲 + **async** copy
记录进 graph，在下一轮 `draft()` 入口写盘；`record_rest` 恒单行（a>0 时把 row a 拷到 row 0），所以 stage 3–9 恒 1 行。

补丁：`patches/0018-mtp-stage-trace.patch`、`patches/0019-mtp-topk-dump.patch`。

---

## 2. 训练链路里一个静默丢参数的 bug

`ft500` / `align2k` / `q6h2k` 三版「微调包」的 `dense.bin` 与原始 q8 **只有 `mlp.gate.weight` 变了**，
其余 28 个张量逐字节相同。

根因是两次 `replace("_", ".")`：ParameterDict 的键是「原名里的点换成下划线」，
`attn_hyper_connection.input_mix_weight_down.weight` → `..._input_mix_weight_down_weight`，
反替换得到 `...input.mix.weight.down.weight`，与原名不符，导出时 `w.get(name, ref[name])` 静默回落到原值。
只有不含下划线的 `mlp.gate.weight` 往返正确。

修法：训练侧保存 `self.names[key] = 原名` 并按它反查，导出侧直接 `dict(load_file(src))`。
**交付前机械自检**：`tools/mtp-train/diff_pack.py <新包>` 必须 29/29 全部非零，只有 1 个变了就是踩坑。

连带修正：§「ft500 +4.8 点」实际只训练了 router gate + 专家，不是整层。

---

## 3. 链式微调（chaintune 方法移植）

来源：[`zengjiajun0623/qwen4-mtp-chaintune`](https://github.com/zengjiajun0623/qwen4-mtp-chaintune)（Apache-2.0）。
方法：第 j 步在 cell `q=i+j-1` 读 token q 和第 `j-1` 步的残差，attention 看基础窗口 + 自己链 + 自身，
loss 权重 `beta^(j-1)`；**冻结 experts/embedding/output head，只训非专家的 53M**。

本机实现 `tools/mtp-train/train_chain.py`（链式 4 步、beta 0.6、窗口 4096 截断、lr 3e-5 + warmup20 + cos、
batch 8 × accum 4、teacher forcing），配套 `precompute_kv.py` 预算窗口 K/V（**raw** k/v，不 norm 不 rope，
保证 k_norm 仍可训练）。

### 离线评测（`eval_offline.py`，held-out 2048 cell，无采样噪声）

| 包 | step1 | step2 | step3 | step4 | CE(step1) |
|---|---|---|---|---|---|
| q8 stock | 77.93% | 74.95% | 71.44% | 68.85% | 0.865 |
| chain4（生成侧 1500 步） | 79.00% | 75.88% | 72.85% | 70.65% | 0.728 |
| **chain4b（+prompt 侧混合 4000 步）** | **78.96%** | **75.49%** | **73.00%** | **70.95%** | **0.746** |

四步全优，越往后越大（+1.07 / +0.93 / +1.41 / +1.80 点），CE 降 16–30%。再加 70 倍 prompt 侧样本没有继续涨，
瓶颈不在数据量。

### 线上 A/B（6 seed、生产 uncensored、47K 中文、256 gen、temp 1.0）

| 包 | 接受率 | tok/step | decode |
|---|---|---|---|
| q8 | 65.4% | 2.36 | 172.1 tok/s |
| chain4b | 64.8% | **2.46（+4.2%）** | **177.4 tok/s（+3.1%）** |

总接受率持平（噪声内），但 tok/step 与 decode 涨——增益落在后几步，与离线 step3/4 的优势吻合。

**测量噪声**：同一 q8 配置连跑得 59.5 / 57.1 / 57.6 / 61.6 / 64.1 / 65.4，极差 7 点。所以小于 3 点的差异不当结论，
模型选择一律先看 `eval_offline.py` 的离线三指标（硬 acc / CE / **期望接受率**）。

---

## 4. 软蒸馏：用引擎真 top-20 量到底，结论是不要

先用 Python 复刻主模型输出路径（`output_hc_*` + Q6_K head）生成软标签，只有 **82%** 的 cell 把真 token
放进 top-20（引擎 top_k=20 采样，本应 100%），纯软 CE（λ=1）离线掉 2.8 点。于是改为引擎侧导出：

- `patches/0019-mtp-topk-dump.patch`：`verify.cpp` 的 lm_head 段，每 cell 一条「采样 token + top-20 + 残差」，
  **采样 token 落在自己 top-20 内 100%**（3 万 cell）。
- 采数据必须走 **chat 模板**（`tools/mtp-train/mk_chat_prompts.py`，`<|im_start|>`=248045 / `<|im_end|>`=248046）：
  `generate` 喂裸文本会死循环（3000 token 只有 3 个 id），套模板后 2500 token 有 929 个不同 id。

结果（held-out = 未参与训练的第 10 个问题）：

| 包 | step1 | step2 | step3 | step4 | CE(s1) | 期望接受率 |
|---|---|---|---|---|---|---|
| q8 stock | 43.41% | 38.67% | 35.69% | 34.52% | 5.27 | 0.4257 |
| chain4b（硬 CE） | **44.97%** | **39.06%** | **36.08%** | **34.86%** | 5.02 | **0.4356** |
| chatsoft（真 top-20 软蒸馏） | 41.60% | 36.28% | 31.88% | 30.18% | **3.46** | 0.4086 |

「期望接受率」= 每 cell 的 `p_target(draft argmax)`，是采样拒绝机制真正在量的东西。

**结论**：软 CE 把分布拟合得更好（CE −31%），但 argmax 命中和期望接受率都降。温度 1.0 的 target 分布本身很平
（top-1 概率均值 ~0.35），对整条分布做 KL 会把草稿层一起压平，被采样到的那个 token 恰是 argmax 的概率随之下降。
chaintune 的草稿头从 20–30% 起步，软蒸馏教它「次优项也对」有意义；我们 step4 已经 69%，软蒸馏只带来熵。
**这条路线关闭。**

---

## 5. 文件清单

| 路径 | 作用 |
|---|---|
| `patches/0018-mtp-stage-trace.patch` | `STRATA_MTP_TRACE`：9 段中间量 |
| `patches/0019-mtp-topk-dump.patch` | `STRATA_MTP_TOPK`：采样 token + top-20 + 残差 |
| `tools/mtp-train/q6k_head.py` | GGUF Q6_K `output.weight` 读取（引擎真实 head） |
| `tools/mtp-train/precompute_kv.py` | 每 chunk 预算草稿层 raw K/V |
| `tools/mtp-train/train_chain.py` | 链式自蒸馏（4 步、beta、冻结专家、`--soft` 可选） |
| `tools/mtp-train/eval_offline.py` | 离线三指标（硬 acc / CE / 期望接受率） |
| `tools/mtp-train/compare_trace.py` / `compare_attn.py` / `compare_rounds.py` | 逐段 / 窗口注意力 / 全轮对齐 |
| `tools/mtp-train/read_topk.py` / `make_train_data.py` | MTPK 记录解析与训练集转换 |
| `tools/mtp-train/diff_pack.py` | 新包 vs 原包逐张量差异（交付前自检 29/29） |
| `tools/mtp-train/mk_chat_prompts.py` / `run_serve_topk.py` | 采数据（chat 模板；serve 路径） |
| `tools/mtp-train/run_trace.sh` | 一次跑出 trace / drafts / dump 三个导出 |
| `tools/mtp-train/train_mtp.py` / `export_mtp.py` / `mtp_ref.py` / `mtp_fwd.py` | 单步训练 / 导出 / 参考实现 |

## 6. 复现

```bash
# 1. 引擎侧（clang24 + q4_lite）
build-pr7774-tr24.bat strata

# 2. 抓一段 trace 对齐（120 token prompt）
HIP_VISIBLE_DEVICES=1 bash tools/mtp-train/run_trace.sh D:/tmp/tr.bin 8
python tools/mtp-train/compare_trace.py          # 逐段 rel%
python tools/mtp-train/compare_rounds.py         # 4/4 argmax

# 3. 训练（生成侧或 prompt 侧 dump 都可）
python tools/mtp-train/precompute_kv.py --pat "outs2-*.bin"
python tools/mtp-train/train_chain.py --pat "outs2-*.bin,chunk-000.bin" \
    --steps-train 4000 --batch 8 --accum 4 --chain 4 --beta 0.6 --lr 3e-5

# 4. 导出 + 自检 + 离线评测
python tools/mtp-train/export_mtp.py --src data/mtp-ft.safetensors --out D:/StrataModels/mtp/qwen4-rt-chain4b
python tools/mtp-train/diff_pack.py qwen4-rt-chain4b      # 必须 29/29 非零
python tools/mtp-train/eval_offline.py --tag gen-chat-9 qwen4-rt-q8-20261207 qwen4-rt-chain4b
```

## 7. 环境约束（本机）

- torch 2.17.0a0+rocm10.4.0a20261205（Windows ROCm wheel），跑训练必须
  `HIP_VISIBLE_DEVICES=1` + `TORCH_BLAS_PREFER_HIPBLASLT=0`，rocblas 的 Tensile 数据用目录联接指向 10.2 的解包树。
- rocBLAS 对 `m==1` 或 `n==1` 的小 GEMM 报 `HIPBLAS_STATUS_INTERNAL_ERROR`，训练里遇到 1 行投影要复制成多行再算。
- 冻结专家后 0.19–0.22 s/step（7900 XT），全层可训练 0.7–0.9 s/step。