# 2026-12-16 负结果三则：STRATA_RDNA_KQ_ALL=1、上游 PR #9686（MMVQ_IL）、上游 PR #9510（WAVE32_KERNELS）

三条都没采纳，生产 exe（`5779d653…`）与配置未动。口径同 2026-12-16 各轮：生产 uncensored 配置、47K real_zh、temp 1.0、6 seeds × 2 轮；
temp 1.0 的 acceptance 噪声 ±4 点，判据是**按 base 的 T 分布重加权的窗口 ms**（`STRATA_SPEC_TRACE`）。

## ① STRATA_RDNA_KQ_ALL=1：无收益（不采纳）

生产 env 已带 `STRATA_RDNA_Q6K=1`；同 exe 同 pack，只差 `STRATA_RDNA_KQ_ALL=1` 一行。
脚本 `bench/kq_all_ab.py`。

| 臂 | decode mean | acc | tok/step |
|---|---:|---:|---:|
| base | 194.1 tok/s | 70.3% | 2.935 |
| KQ_ALL=1 | 189.4 tok/s | 67.2% | 2.920 |

按窗口大小 T 的 ms（trace 两轮合并）：T1 base 11.9/12.0 → kqall 14.8/12.2；T2 13.1/13.2 → 15.4/13.3；T3 14.0/14.1 → 14.2/14.4；
T4 15.4/15.4 → 15.5/15.7；T6 17.9/18.2 → 18.1/18.1 → 每个窗口都不快（T3/T4 慢 1~2%）。
且 Q4_K/Q5_K 走 rdna 核改算术顺序，接受率 70.3→67.2%（不逐位）→ 净 decode −2.4%。首轮 temp 1.0 也同向（175.5 vs 165.4）。

**顺带核清 IQ3_XXS(18) 的 rdna_kq case**：本 pack 里 IQ3_XXS 只有 10 个张量 / 6 层（7.01 GB = 专家字节 88.95 GB 的 7.9%）。
gfx11 默认 EXP8 下 gate/up 走 `expdec_gu_kernel<18>`、down 走 `native_down_multi_kernel<18>`（`native_mmvq` 的 case 18 直接 iq_mmvq）；
`rdna_mmvq.cu` 的 case 18 没有活调用者。即便新写 IQ3_XXS Wave32 GEMV 提速一倍，天花板也只是 decode ≤ +2~4%（估计）且会动接受率 → 不做。

## ② 上游 PR #9686（`STRATA_HIP_MMVQ_IL=1`）：慢 2.3%，否决

v0.2.32 的 HIP wave32 提交：`native_mmvq.cu` 单文件 +44/−13，把 CUDA 的 `native_mmvq_il` 核放行到 wave32 HIP
（`il_arch_ok` 读 env + warpSize==32；`il_cc` 返回 80 用 sm_80 表）；支持类型 11/12/13/14/23（Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS）。
Qwen4 dense 是 Q8_0 不受影响，只可能动 Q6_K 输出头（T=3/4 列的 verify head，0.87 ms/窗）。原 PR 在 RX 6700 XT +2.1~5.9%（DFlash2 + kv q4_0、逐位同）。
本树（pr7774 比 upstream main 旧）fuzzy patch 全落，HIP 编译两处 `std::memcpy` in `__device__` 改 `__builtin_memcpy`（1885/1976 行）。

A/B（`bench/w32_mmvq_ab.py`；生产 uncensored 配置已含 §137 vocab+q4head）：

| 臂 | 重加权窗口 ms（T1–4） | Δ vs off | 12 轮 decode 均值 | acc | tok/step |
|---|---:|---:|---:|---:|---:|
| prod（5779d653） | 12.934 | −0.03% | 172.9 | 59.7% | 2.241 |
| p9686_off（新源，W32 OFF） | 12.938 | 基准 | 172.7 | 58.3% | 2.261 |
| p9686_il1（+STRATA_HIP_MMVQ_IL=1） | 13.241 | **+2.35%（慢）** | 185.5 | 64.6% | 2.549 |
| w32（W32 ON） | 12.843 | −0.74% | 185.8 | 61.6% | 2.467 |

配对 steps/s vs p9686_off：il1 均值 −4.14% / 中位 −3.20%。
**判定：否决**——窗口 +2.35%（每个 T 都更慢：T1 10.45→10.79 / T2 11.88→12.18 / T3 12.72→12.98 / T4 14.12→14.48 ms），
疑因每窗多付 interleaved 准备/额外核 + sm_80 表是 CUDA 卡的调优值，RDNA3 不适配。

## ③ 上游 PR #9510（`-DSTRATA_HIP_WAVE32_KERNELS=ON`）：窗口 −0.74%，太小不采纳

`iq_kernels.cu` +218/−68 + `hip_backend.cmake` +8（编译期开关，默认 OFF）：IQ2/IQ3 decode 的 wave32 重写
（`iq_sign_negate4` 乘+permute 取代 vcmpne4/vsub4、`iq_mul24`、DPP subwarp_sum、LDS-only 屏障、IQ3_XXS/IQ3_S 不再暂存符号掩码表）。
PR 点名 Qwen4 IQ2/IQ3 专家 + RX 7900 XT，但未跑 GPU 测试、未证逐位相等。

合入适配（本树 0.1.73 vs PR 的 0.2.32）：43/46 hunk 直接落；7 个手工补（`iq_sync_lds` 加 W32 分支 + `iq_sync_lds_w32`；
`IqGridWords`；`native_down_lds_kernel` kGridN；`native_gu_fused_kernel` kGridN/掩码门/两处屏障）；`row_dot2_sub16` 本树无此函数跳过；
编号/尺寸按 2048/512 几何保持原意（W32=0 路径逐行保留原代码）。

逐位测试（W32 ON 的 `iq_multi_parity`）：0 failures；2560×640 与 1024×512 的 IQ 组核逐位同旧核；
2048×512 IQ 组合未在测试表里直接覆盖（只测了 Q4_K/Q5_K）。端到端 temp 0、18,771 token prompt：off 与 w32 输出 md5 同 `ea7489867f3a085fd096c77ef8942593`，drafts 均 40/54 → 本几何逐位一致成立。

**判定：不采纳**——窗口 −0.74%（12.94→12.84 ms，≈ decode +0.75%），低于可感知且接近噪声；要非默认编译开关 + 非官方支持组合，不值。

## 还原

源码已还原（3 个 `.bak-pre-*` 拷回、md5 与备份逐字节相同，grep `STRATA_IQ_W32`/`STRATA_HIP_MMVQ_IL` = 0）；
build-tr24 重编回原树（38,243,328 B，hip_fat 0x1b0e4b0，md5 `d345cf90…`）；`build-tr24\strata.exe.bak-pre-w32` = 试验前 exe（`becfd1e5`）。
上游 diff 原样：`D:\StrataSrc\patches\pr9686.diff`、`pr9510.diff`（上游 PR 页面可下）。
本仓库 bench：`bench/kq_all_ab.py`、`bench/w32_mmvq_ab.py`。

## 详细原理（补）

### `STRATA_RDNA_KQ_ALL` 改的是哪条分派

`native_q4_k_mmvq` / `native_q5_k_mmvq`（`native_mmvq.cu`）入口先试 `rdna_kq_mmvq(12/13, ...)`：
RDNA3 专用的 `rdna_kq_kernel<FMT,NC>`（`rdna_mmvq.cu`：**一个 Wave32 负责一行**、DPP 归约的 decode GEMV，FMT=12 Q4_K、13 Q5_K、23 IQ4_XS、21 IQ3_S，吃 q8_1 激活）。
但 `rdna_kq_mmvq2` 里 Q4_K/Q5_K 有一个门槛：**`ncols < 4` 直接返回 false**（`STRATA_RDNA_KQ_ALL` 设了就绕过）。所以默认：
- ncols ≥ 4（T4+ 的 verify 窗口）：走 `rdna_kq_kernel<12/13>`；
- ncols 1..3（decode 大多数小窗口）：ncols == 1 走 `native_q4_k_mmvq_kernel`（专用单列 GEMV 核）、ncols 2..3 走 `launch_multi<Q4KTraits>`。

`STRATA_RDNA_KQ_ALL=1` 就是把 ncols<4 也交给 `rdna_kq_kernel`。实测每个窗口都慢（T3/T4 +1~2%），且 Q4_K/Q5_K 走 rdna 核的求和顺序与默认核不同（不逐位）→ 接受率 70.3%→67.2%（−3.1 点），净 decode −2.4%。
读码的推断（无 nsys 剖面）：`rdna_kq` 的 Q4_K/Q5_K 路径要现场解 K-quant 码字（4/5-bit 位域 + 6-bit scale），是为多列（NC≥4）设计的 wave32 每行 GEMV；
在 T1–T3 的少数列场景打不过 native 的专用核；再叠上算术顺序变化让接受率下降。

顺带（§131 核清）：IQ3_XXS（type 18）在 `native_mmvq` 的 case 18 直接 `iq_mmvq`，`rdna_mmvq.cu` 的 case 18 没有活调用者；
本 pack 的 IQ3_XXS 只占专家字节 7.9%（10 张量 / 6 层）→ 即使新写 Wave32 GEMV 提速一倍 decode 至多 +2~4%（估计）→ 不做。

### PR #9686（MMVQ_IL）：交错激活的核，为什么在 RDNA3 上反慢

- **IL = interleaved（fork F4, Eddoursul）**：`native_quantize_q8_1_il` 在写 q8_1 激活（每 32 值一组 × ncols 列）时按列交错排列——
  同一位置的各列 int8 放在一起，`native_mmvq_il_pf_kernel` 一次 load 就能读到同位置的所有列（ncols 2..4），
  各列共享同一份权重的解包结果。原版是 `#if !defined(__HIPCC__)`（CUDA-only）。
- PR #9686 把它放行到 wave32 HIP：`il_arch_ok()` 读 env `STRATA_HIP_MMVQ_IL` + warpSize==32；`il_cc()` 在 HIP 下直接返回 80
  （用 sm_80 的 `il_rows` 表）。支持类型 11/12/13/14/23（Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS）。
- Qwen4 上它能动的只有 Q6_K 输出头（dense 是 Q8_0、专家不走这个函数）：verify 窗口 T=3/4 列的 head GEMV（0.87 ms/窗）。
- 实测窗口 +2.35%（每个 T 都慢：T1 10.45→10.79 / T2 11.88→12.18 / T3 12.72→12.98 / T4 14.12→14.48 ms）、配对 steps/s −4.14%。
  推断原因：IL 路径要先跑 `native_quantize_q8_1_il` 把激活写成交错布局（额外的核），T1（ncols=1）根本用不上它；
  `il_rows` 表还是 sm_80（CUDA）的调优值，RDNA3 上不是最优 → 净亏。否决。

### PR #9510（WAVE32_KERNELS）：改了哪些指令、为什么只值 −0.74%

CMake 开关 `STRATA_HIP_WAVE32_KERNELS=ON`（默认 OFF）编译期定义 `STRATA_IQ_W32`，改 `iq_kernels.cu` 里 IQ2/IQ3 decode 的四类热点指令：

| 原写法（CUDA/旧 HIP） | wave32 新写法 | 为什么 |
|---|---|---|
| `__vcmpne4` / `__vsub4` 做符号翻转（SWAR 比较+减法） | `iq_sign_negate4(g, s4)`：`(g ^ m) + t` 逐字节二补数取负；`t = umul24(s4 & 0xF, 0x00204081) & 0x01010101` 生成逐字节 0/1，`m = v_perm_b32(0, 0x0000FF00, t)` 生成掩码 | `__vcmpne4/__vsub4` 在 wave32 上展开成 ~15 条 SWAR VALU；码表值严格在 [0x01..0x3e]（无 0）→ 取负不会跨字节进位；`v_perm_b32` 还能防 LLVM 把 `(t<<8)-t` 折成 quarter-rate 的 v_mul_lo_u32 |
| `sumi * ls`（32-bit 乘，4 周期 v_mul_lo_u32） | `iq_mul24(sumi, ls)`（`__mul24`，1 周期 v_mul_i32_i24） | IQ2/IQ3 的 sub-block scale 乘满足 \|sumi\| ≤ 32×62×127 = 251,968 < 2^23，24-bit 乘精确 |
| `unpack_ksigns` 解 8 个符号位再 `__vsub4` | `iq_ksigns8(v)`：`sv | (popc(sv) & 1) << 7` 直接算 8-bit 符号奇偶，不再往 LDS 暂存符号掩码表 | 少一次 LDS 写读 |
| 全 block 屏障 | `iq_sync_lds_w32`（LDS-only、wave 内同步） | wave32 只需同步本 wave |

另外 43/46 hunk 直接落、7 个手工适配（本树 0.1.73 vs PR 的 0.2.32），逐位测试 0 failures（2560×640 / 1024×512 的 IQ 组核），
端到端 temp 0 的 18,771 token prompt 输出 md5 一致。

**为什么只值 −0.74%**：这些是指令级的内循环优化（每次 read 的改善在个位数百分点），而 verify 窗口的总时间还有 attention、head、hc、router、commit 等大头；
测得 12.943 → 12.843 ms（−0.74%，≈ decode +0.75%），低于可感知且接近噪声，还要一个非默认编译开关 + 非官方支持组合 → 不采纳。
