# trellis 量化在 gfx1100 上到底能跑多快：四家引擎横向查证

> 2026-12-11 · RX 7900 XT (gfx1100, Windows HIP) · Qwen4-35B-A3B (IQ3_XXS, 3.06 bpw)

## 一句话结论

**在这张卡上，trellis / codebook 家族（IQ2、IQ3 系）跑得最快的引擎就是本机这套 Strata 0.1.73：
4,670 tok/s @47K prefill，领先 EXL3 的 RDNA3 移植 4~9 倍。**

这不是"EXL3 没调好"——它的 decode 很强。是 trellis 这个编码家族在 AMD 上天生吃亏。

## 四家引擎的同卡数字

| 引擎 | 编码 | gfx1100 可用 | prefill | decode |
|---|---|---:|---|---|
| **本机 Strata 0.1.73** | IQ3_XXS trellis | 在用 | **4,670 tok/s @47K** | 155–160 @47K（MTP spec 4） |
| [exllamav3-rocm](https://github.com/phoenixhaxor/exllamav3-rocm) | EXL3 trellis | 能跑（同款 7900 XTX） | ~1,180 @32K · 1,090 @64K · 945 @99K（27B dense） | 157 @2K · 147 @32K · 107 @99K（DFlash2） |
| [exllamav3-rocm-moe](https://github.com/phoenixhaxor/exllamav3-rocm-moe) | EXL3 3.05 bpw | 能跑（125B/512 专家） | **505 @28.7K**（TTFT 57 s） | 83 tok/s（MTP） |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | IQK / IQ_KT trellis | **不支持** | — | — |
| [FITQ](https://github.com/Morrowmake/fitq) | trellis，0.97 ops/weight | **无 AMD 后端** | — | — |

两个"不支持"都不是猜的：

- **ik_llama.cpp**（3,511★，trellis 的性能标杆，自研 IQ1_KT–IQ4_KT、Gyro TQ）README 原话：唯一完整可用的后端是 **CPU 与 CUDA**，"Please do not enter issues related to ROCm, Vulkan, Metal…"。
- **FITQ**（格式级最优：3-bit 解包 0.97 ops/weight、无 LUT、branchless、直接输出 INT8）实现状态表写明只在 NVIDIA sm_80 上硬件调过，**AMD / Intel / Vulkan 后端 "do not exist yet"**。

## 为什么 trellis 在 AMD 上吃亏

成本核心是**每个权重几条解包指令**：

- NVIDIA 有 `LOP3` / `PRMT`，codebook 索引 + grid 查表能压成一两条指令。FITQ 能把 3-bit 做到 0.97 ops/weight，就建立在这个平台特性上。
- AMD 上同样的操作要拆成多条 `v_lshlrev` / `v_and` / `v_perm`，外加 LDS 里的 codebook 和 sign 表——指令数与访存同时上去。

所以两个做 trellis 的顶尖项目都主动放弃 AMD。不是没人试过，是平台不划算。

## 这对选型意味着什么

1. **IQ3_XXS 是"省显存"的最优解，不是"省时间"的最优解。** 它让 20 GB 卡装下 35B-A3B（专家 11.28 GiB 全驻留，10240/10240 slots），代价是 prefill 被解包开销压着，天花板就在 4,670 这个量级。
2. **表查家族在 AMD 上有现成的高效实现**：同卡另一条路（IQ4_K/IQ5_K）能做到 46–54 TFLOPS，而本机这套的有效算力是 23.3 TFLOPS。那个更重的包 decode 仍能到 149.7，说明换重包不会毁掉 decode。
3. 所以"prefill 更快、decode 不降"的路径是**换编码家族（IQ4_XS / Q4_K）**，不是继续在 trellis 内部做核优化——后者本机已逐项否证：waves_per_eu 全开 −0.10%、成对核已在跑、permlanex16 中性、调度层无油水、注意力降寄存器 +0.05%。

## 口径说明

- 本机 4,670 是 generate 口径：47K tokens、`--kv int8`、`--spec 2`、`--prefill 32000`，三轮 4,664 / 4,667 / 4,676。
- EXL3 数字来自各自 README（27B dense / 125B MoE），模型与 prompt 长度都不同，只能当"同卡同数量级"的横向参照，**不能当 A/B**。
- 真正可比的一步：换 IQ4_XS 后在同一个 exe、同一个 47K 上自测。判据是启动行必须仍是 `10240 of the 10240 taken as GPU-resident`，否则掉进 DMA 流式，数字作废。

## 一句话

**不是 trellis 没调好，是 trellis 在这张卡上就到这里；要更快只能换编码家族。**