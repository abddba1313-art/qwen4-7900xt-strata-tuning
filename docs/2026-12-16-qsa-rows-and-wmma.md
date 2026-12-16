# 2026-12-16 — `STRATA_QSA_ROWS=1` + `STRATA_HIP_WMMA=1`：47K prefill +19.9%，decode/接受率不变

在上一轮生产配置（`--kv int8` + DOWN_IQ + MTP spec 4 + `--mtp-draft-vocab 106,299` + `--mtp-q4 head`，exe md5 `5779d653d64f714ebe59c76e3e7d54db`）
上做了三组只改 env 的 A/B。两个上线，三个否。

统一口径：生产 uncensored 配置的副本（只换 env / 端口 8097）、同 exe、6 seeds × 2 轮（r0 正序 / r1 倒序）、temp 1.0、
47K real_zh 语料（`bench/` 内脚本）；trace 记录每窗 ms（按 T 分类），按 base 的 T 分布重加权；解码 tok/s 受接受率噪声主导，不作判据。

## ① `STRATA_QSA_ROWS=1`：decode 的 QSA block scorer 用 register 核（exact，与旧核逐位同）

来源：ddk103/strata-ddkRDNA3（0.1.49.1 fork，7900 XTX+Win HIP）称 decode +3.9%；0.1.73 里该开关只在 `nv_defaults.cpp` 给 NVIDIA 默认开，
gfx1100 没开；`qsa_select.cu` 的 rows 分支对 HIP 也编进（`docs/QSAROWS.md` 那句「HIP 不碰」对 0.1.73 不成立）。

| 臂 | 重加权窗口 ms | r0 / r1 | Δ |
|---|---:|---|---:|
| off | 12.628 | 12.632 / 12.626 | — |
| rows (`STRATA_QSA_ROWS=1`) | **12.470** | 12.481 / 12.458 | **−1.32% / −1.33%（两轮同向）** |

按 T（两轮合并均值 ms）：T1 10.376→10.097（−2.7%）、T2 11.521→11.438（−0.7%）、T3 12.375→12.208（−1.3%）、T4 13.788→13.607（−1.3%）。
接受率不变：acc 59.3% vs 59.9%，配对 steps/s 差 mean +0.06%（[−6.7..+5.0]）；prefill pp 均值 4047 vs 4040（不变）。
作用域：verify 窗口 nq≤4 的 `qsa_block_scores`（T5/6 仍走原 multi 核）。

状态：**已上线**（env `"STRATA_QSA_ROWS": "1"`，备份 `*.bak-pre-qsarows`）。

## ② `STRATA_HIP_WMMA=1`：QSA prompt attention 走 RDNA3 矩阵核（非 exact）→ 上线

四臂同一轮：base / wmma（`STRATA_HIP_WMMA=1`）/ fastdec（`STRATA_HIP_FAST_DEC=1`）/ wmmagemm（`STRATA_WMMA_GEMM=1`）。

| 臂 | prefill tok/s（均值，min~max） | 配对 pp diff | 重加权窗口 ms | Δ窗口 | acc | 配对 steps/s |
|---|---:|---:|---:|---:|---:|---:|
| base | 4051 (4012~4086) | — | 12.550 | — | 60.8% | — |
| **wmma** | **4856 (4810~4883)** | **+19.87%** | 12.532 | −0.15% | 61.2% | +0.14% |
| fastdec | 4044 (4015~4073) | −0.18% | 12.485 | −0.52% | 61.4% | +0.69% |
| wmmagemm | 3888 (3857~3903) | −4.04% | 12.533 | −0.14% | 60.6% | +1.59% |

- wmma 两轮同向：pp r0 4818~4883 / r1 4810~4880；窗口 r0 12.546 / r1 12.517 vs base 12.533 / 12.521 → 平。
- 接受率 60.8% → 61.2%（12 对，无掉点、逐 seed 无塌方）。
- 非 exact：docs 记输出末位不同（R9700 KL 0.0003）；按「prefill 算术改动必须过端到端接受率验证」的规矩，本轮 12 对 acc 持平即通过（未跑 KLD）。
- **为什么以前判过它（备忘）**：
  1. 12-09 §61：当时 HIP 上根本没这核（CUDA `mma.sync` → HIP `__trap()`，主机回退 FP32）→ `STRATA_HIP_WMMA=1` 只打一行日志，没跑。
  2. §62：WMMA 核只收 int8 K+V，被当时的 `--kv k8v4` 挡住（`v_q4 != nullptr` → false → 回退 FP32）。
  3. §76（k8v4 + 0004 q4v 补丁）：WMMA 真跑了，prefill +13.9%（4722），但只有 3 seeds × 1 轮；基准 seed11 的 84.7% 接受率是异常高样本，
     WMMA 只在 seed11 崩（44.1%），另两个 seed 持平/小升 → 均值 −11.9%，被判「与接受率不兼容」。
  4. 本轮：12 对复测 acc 无差 → 当年结论是单轮小样本 + 异常基准 + MoE 路由混沌放大的误判；期间 KV 换成 int8（§86）、
     草稿换 chain4b（12-11）+ vocab/q4 head（12-16），旧对照的接受率环境也变了。

状态：**已上线**（env `"STRATA_HIP_WMMA": "1"`，备份 `*.bak-pre-wmma`）。冒烟：ready 10 s；日志
`strata: STRATA_HIP_WMMA: the prompt attention on matrix cores on (gfx1100)`；短问正确、185.8 tok/s（drafts 68/119）；无报错、停后无残留。

## 同轮负结果（别重试）

| 开关 | 结果 | 判定 |
|---|---|---|
| `STRATA_HIP_FAST_DEC=1` | pp −0.18%；窗口 −0.52%（只 r0 有，r1 = 0，不同向） | 噪声，不加 |
| `STRATA_WMMA_GEMM=1` | prefill 4051→3888（−4.04%）；窗口平 | 否（现役 hipBLASLt 64 行表更快） |
| `STRATA_PREFILL_RING` 128/192/256/384 | pp −0.47% / +0.87% / −0.32% / −2.70%；窗口 +0.49% ~ +2.04% 全差 | 否（不动） |

## 顺手查的（别在这上面花时间）

- 用同参数 clang 资源报告（`-Rpass-analysis=kernel-resource-usage`）扫热核的 VGPR spill：fused_gr（T1–5 的 gr_down_q8_fast）、
  qsa_decode_attn、native_mmvq、verify_kernels、qsa_prompt_attn、native_bf16 全部 0 spill；
  只有 T≥6 的 gr_down、iq_kernels 2 个实例、qsa_select 的 `block_topk_reg_kernel`（1 个实例）、rdna_gr_up 有 spill。
- 上游 q4_lite #9012 的「int8 KV Attention 去 fp8 分支（256 VGPR/571 spill → 107 VGPR/0 spill，+2~5%）」在 0.1.73 不适用：
  本树没有 `STRATA_KV_FP8`，`attn_chunk_kernel<1,true>` 本来就 0 spill。

## 文件

- `config/strata-qwen4-gsq-iq3xxs-512k-uncensored.json`（现役配置：+`STRATA_QSA_ROWS=1`、`STRATA_HIP_WMMA=1`、`--mtp-draft-vocab`、`--mtp-q4 head`）
- `bench/qsa_rows_ab.py`、`bench/wmma_ab.py`、`bench/ring_ab.py`

## 顺带：两个 swift 启动器档（2026-12-16）

- **swift-qwen4-q6k（512K 原生，同一个 qwen4 exe）**：同口径 A/B（6 seeds × 2 轮）base pp 3761 / qsa 3760（−0.03%）/ wmma 4465（**+18.72%**）；
  窗口 27.292 → qsa 26.982（−1.14%，两轮同向）/ wmma 27.088（−0.75%）；acc 67.5% / 72.9% / 71.4%（无掉点）。
  → 同配置已上线：`STRATA_HIP_WMMA=1` + `STRATA_QSA_ROWS=1`（备份 `.bak-pre-wmma`）；冒烟 ready 19 s、WMMA 日志行出现、短答 80.6 tok/s。
- **swift-1.5-iq3_xxs（380K，flashnext exe）**：env 没设 HIP_WMMA → gfx11 默认集已含 `HIP_WMMA`/`HIP_FAST_DEC`（启动日志 11 个 matrix-core 开关 + WMMA 行）
  → WMMA 早就在开，无需改。QSA_ROWS 测了：窗口 26.826 → 26.730 ms（−0.36%，逐 T 混合不同向）、pp −0.66% → 噪声，不加。
