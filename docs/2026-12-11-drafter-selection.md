# 草稿器怎么选：MTP 与 DFlash2 的分工，以及为什么换更好的草稿器没用

> 2026-12-11 · RX 7900 XT (gfx1100, Windows HIP) · Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) · Strata 0.1.73 (pr7774 树)

## 一句话结论

**同一台机、同一份权重，DFlash2 在代码 prompt 上明显赢 MTP，在叙述性文本上输给 MTP。**
所以「code 档用 DFlash2、uncensored 档用 MTP」不是配置遗漏，是按内容选的最优解。换市面上"接受率更高"的草稿器也没用——你已经在那个水平上了。

## 实测（uncensored 档，46,900 token，256 generated，temp 1.0）

| 臂 | prefill | decode（两轮） | 草稿接受 |
|---|---:|---:|---:|
| **MTP（spec 4）** | 4,353 tok/s | 144.2 / 170.1 → **均 157.2** | 51.0% / 65.8% |
| DFlash2（spec 6） | 4,372 tok/s | 148.5 / 141.1 → **均 144.8** | 30.5% / 27.8% |

**DFlash2 −8.0%，接受率掉一半，prefill 不变（+0.4%，噪声内）。**

对照组：同一台机上跑代码 prompt（code 档，DFlash2 + spec 6），接受率 **57.9%**、**236.8 tok/s**——比 MTP 快 32%。

| 内容类型 | 谁赢 | 数字 |
|---|---|---|
| 代码 | DFlash2 | 236.8 tok/s，接受 57.9% |
| 短中文问答 | 接近 | 185.5 tok/s |
| 叙述性英文 | **MTP** | 157.2 vs 144.8 |
| 混合 prose | 接近 | 139.8 / 140 区间 |

## 两个容易踩的坑

1. **`--draft dflash2` 必须带 `--mtp-draft-vocab`**。只删 `--mtp` 不会自动补，引擎会直接退出并打印：
   `needs --draft-model PACK, --spec 2 or more and --mtp-draft-vocab FILE (or --mtp DIR, for DIR/draft_vocab.bin)`。
   本机用的是 `qwen4-draft_vocab.bin`（993,280 B）。
2. **判"输出为空"之前先看 `reasoning_tokens`**。thinking 模型在 `max_tokens` 较小的时候，会把 token 全花在 reasoning 上，`content` 是空串、`finish_reason: length`。这不是退化，也不是草稿坏了。

## 市面上"接受率更高"的草稿器，为什么都换不了

搜遍 HF 上 Qwen4 的 MTP / drafter / speculator：

| 候选 | 自报接受率 | 运行时 / 格式 | 本机可用 |
|---|---|---|---:|
| LookAtMyQuant-mtp（373.6 MB, 3-bit） | **3.05 token / 验证步**（其旧版 1.58） | lookatmyquant：Apple MLX + NVIDIA CUDA + Swift，**无 AMD** | ❌ |
| Qwen4-35B-A3B-MTP-draft-head（69.1 MB） | 无数据 | **Talus** 引擎专用布局 | ❌ |
| LookAtMyQuant-drafter（51.9 MB, Eagle-3 4-bit） | 1.873 token/步（step-1 59.8%） | MLX / CUDA | ❌ |
| gufo-org Qwen4 DFlash2 Q4_K_M（240 MB） | 单用户 +8%（Strix Halo） | 需 `hc_mixed` 特征（读目标模型层 20/24/28/32/36） | 需转格式 + 验证 tap |
| mlx-community / 各家 `*-mtp` | — | 全部 MLX | ❌ |

### 关键换算：3.05 并不比你高

那个「3.05 token/验证步」看着诱人，但它和本机现状是同一水平：

**本机 spec 4、接受 51~66% → 每验证步 = 1 + 4×(0.51~0.66) = 3.0~3.6 token。**

也就是说，那个 MTP 头的 3.05 是**相对它自己旧版 1.58 的提升**，不是相对你的提升。它的优势在平台（H100 / M5 Max）和它自家的分层量化，不在草稿头本身。硬转格式也拿不到额外收益。

## 同一个规律，第三次出现

| 方向 | 最好的实现 | 平台 |
|---|---|---|
| trellis 量化推理 | ik_llama.cpp、FITQ | CPU / CUDA，AMD 无支持 |
| 高端 trellis 引擎 | EXL3（RDNA3 移植版） | 能跑，但 prefill 只有 505–1,180 tok/s |
| 高接受率草稿器 | LookAtMyQuant-mtp、Talus | MLX / CUDA 独占 |

**性能前沿全在 CUDA / MLX；AMD 可用的高性能实现只有 Strata 和 Avalon 两条线**，而本项目在较快的那条上（同格式下 4,670 tok/s，EXL3 是 505–1,180）。

## 结论

- 两档分工保持：**code → DFlash2 + spec 6；uncensored → MTP + spec 4**
- 不再尝试把 DFlash2 挪到 uncensored（实测 −8%）
- 不再追新款草稿器（换算下来无空间，且平台不支持）

decode 侧到这儿封顶：**157 tok/s（47K 合成 prompt）/ 178.9 tok/s（真实 prompt 高接受样本）**。