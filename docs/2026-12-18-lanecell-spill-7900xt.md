# 2026-12-18 — 为什么 0.2.34「去 ATTN_LANECELL 提速 17~29%」在我们机器上是反的：上游发布构建的 int8 lane-cell kernel 大 spill（256 VGPR / 584 spill）

**一句话**：v0.2.34 把 q4_lite build 的 `STRATA_ATTN_LANECELL` 默认摘掉（release 说这是 7900 XT 上 +17~29% 的变速），
但那是**上游发布构建的 codegen 现象**——他们的 exe 里 `attn_chunk_kernel<kv_mode=1(int8), LANE_CELL=true>` 编出
**256 VGPR + 584 spill**（占 1 wave/SIMD + 大量溢出流量）；我们自编 0.1.73 的**同一份源码**只有 **108 VGPR、0 spill**。
所以在我们构建上 lane-cell 是快 2~3% 的，把默认摘掉反而 −2.8%。**不采纳这条上游默认改动**。

## 1. 背景：上游声称什么

v0.2.34 release notes（Decode attention 节）：

> the HIP Qwen4 engine no longer uses the lane-cell attention scorer on RDNA4, RDNA3 and Strix Halo. That scorer is the slow part at long context. …
> RX 7900 XT: writing +17% / +21% / +26% / +29% (start / 1K / 4K / 16K).

对应提交 `b95b863d`（"engine: no lane-cell attention scorer in the HIP Qwen4 build (gfx12, gfx1151, gfx11 tables)"）：
三张默认表里 `STRATA_ATTN_LANECELL=1` 那一行被 `#if !(STRATA_Q4_OPT && STRATA_USE_HIP)` 包住（只有 HIP q4_lite build 不推）；
提交说明里的 7900 XT 数字：`Linux, Compact: d0/d1k/d4k/d16k x1.17/1.21/1.26/1.29`。

## 2. 我们照做后：反了

把该改动合并进自编 0.1.73（我们树没有 `STRATA_Q4_OPT` 宏 → 直接删 `gfx11_extra.hpp` 的 `gfx11_discrete_exact_env` 里那一行），
用 `build-pr7774-tr24`（clang24）重编，冒烟通过（启动行 25→24 个默认开关）。

三臂 47K A/B（uncensored 配置；6 seeds × 2 轮；port 8097；**300W 功耗墙**）：

| 臂 | decode 均值 | 重加权窗口 ms | vs prod | acc |
|---|---:|---:|---:|---:|
| prod = 部署 exe（md5 5779d653） | 179.5 | 13.157 | — | 60.7% |
| ctrl = 同树重编未改（md5 05385195） | 178.8 | 13.248 | +0.69% | 61.2% |
| new = 去 LANECELL（md5 ea30817d） | 170.3 | 13.522 | **+2.77%** | 61.4% |

逐 T（pooled）：T2 11.895→12.171、T3 12.694→12.959、T4 14.054→14.464 ms；两轮同向 → 去 LANECELL 反而是 **−2.8% 窗口**。
tok/step 2.375 → 2.249（接受率噪声）。

## 3. 判别实验：是版本差异，不是工作负载差异

同口径（6 seeds × 2 轮、47K、300W）在 **ql184 同一个 exe** 上强制开回 lane-cell（`STRATA_ATTN_LANECELL=1`）：

| ql184 臂 | 重加权窗口 ms | Δ |
|---|---:|---:|
| 默认（LANECELL 不在默认表 → off） | 13.789 | — |
| + env `STRATA_ATTN_LANECELL=1`（强制开） | 16.973 | **+23.09%** |

→ 0.1.84 里 lane-cell 确实慢 +23%（和上游 +17~29% 同量级）；
而 0.1.73 上在同一口径下 lane-cell **快** 2~3%（12.69 vs 12.96 ms；两次独立 A/B 都是这个方向）。
**所以不是「别的工作负载」的差异，是 0.1.73 这个构建 vs 上游 0.1.83/0.1.84 发布构建的差异。**

另外排除我们本地补丁的干扰：0.1.73 加 `STRATA_ATTN_VPIPE=0`（关掉 attn 值累加循环的 VPIPE 补丁）后 lane-cell 仍快（T3 12.87 vs 13.14）。

## 4. 根因：VGPR / spill 元数据

用 `llvm-objdump --offloading` 把 exe 的 gfx1100 offload bundle 解出来，`llvm-readelf -n` 读 AMDGPU metadata 里的
`.vgpr_count` / `.vgpr_spill_count`：

| 构建 | `attn_chunk_kernel<1, LANE_CELL=true>`（kv_mode=1 = int8，我们用的） | `<1,false>` | `<0,true>` | `<2,true>` | `<3,true>` |
|---|---:|---:|---:|---:|---:|
| 自编 0.1.73（clang24 2026-10-22） | **108 VGPR / spill 0** | 36~53 | 100~103 | 103 | 108 / 0 |
| 上游 ql184 0.1.84（clang24 2026-09-30） | **256 VGPR / spill 584** | 36 | 103 | 104 | 256 / 584 |
| 上游 ql183 0.1.83 | **256 VGPR / spill 584** | 36 | 103 | 104 | 256 / 584 |

（完整逐实例数据见 `docs/logs/vgpr-2026-12-18.txt`；提取工具 `tools/vgpr_dump.py`）

- 256 是 gfx1100 的 VGPR 上限；256 + 584 spill ≈ 1 wave/SIMD + 大量 spill 访存 → 这个 kernel 从 ~12.7 涨到 16.4 ms/窗口。
- 只有 **kv_mode=1（int8）与 kv_mode=3（k8v4）** 的 LANE_CELL 实例在上游构建里 spill；`<0,true>`（fp16）、`<2,true>`（q4_0）两边都是 103/104 无 spill。
  我们生产用 `--kv int8` → kv_mode=1 → 正好踩到。
- 0.1.83 也是 256/584 → **0.2.33→0.2.34 在 7900 XT 上的「整体提升」也是同一件事**（0.1.83 的 lane-cell 同样 spill），
  不是 lane-cell 算法本身慢。

### 机制（为什么 lane-cell 容易 spill）

`attn_chunk_kernel<KV_MODE, LANE_CELL=true>` 的 score 段（`qsa_decode_attn.cu`）：

```
constexpr int HPT = G * CHUNK / THREADS;   // Qwen4 几何 G=8, CHUNK=64, THREADS=256 → HPT=2
float a[HPT][32];                          // 每线程 2×32 = 64 个 float 的 partial
for l in 0..31:  load8(k8); for j in 0..HPT-1: a[j][l] = q·k   // 8 维点积 ×32 段
for j: butterfly 归约 a[j][0..31] → sp[h0+j][c] * scale
```

- 未 spill 时 = **108 VGPR**（我们的构建）——每线程 64 个 partial + k8[8] + q float4 + 索引/循环寄存器，离 256 上限还远。
- 上游构建把它推到 **256 VGPR 上限 + 584 spill**——同一份源码在不同 clang 24 nightly（09-30 vs 10-22）或构建 flag 下跨过了
  spill 悬崖（具体触发因素未再拆：我们只有 10-22 的 toolchain，没有 09-30 的）。
- 非 lane-cell 路径（warp 合作打分：32 lane 各算 8 维 + warp_sum）只需 36~53 VGPR，两边都没 spill。

## 5. 结论

- **对我们**：不采纳「去掉 `STRATA_ATTN_LANECELL` 默认」——我们的构建下它是 **−2.8% 窗口**的反效果（第 2 节）。生产 exe（5779d653）未动，源码树已还原。
- **对上游**：v0.2.34 的「去 LANECELL = 7900 XT +17~29%」不是 lane-cell 算法本身慢，而是他们发布构建在
  `attn_chunk_kernel<1,true>` / `<3,true>` 上 codegen 大量 spill 的绕行；若修掉 spill（像我们 0.1.73 构建的 108 VGPR/0），
  lane-cell 本来是 2~3% 的正收益（bit-identical scores）。
- **判据速查**：拿到任意一个 gfx1100 的 `strata.exe`，看 `attn_chunk_kernel<1,true>` 的 `.vgpr_spill_count`——
  >0（上游 0.1.83/0.1.84 是 584）就该关 LANECELL；=0（自编 0.1.73 是 0）就该开。

## 6. 复现

```bash
# 1) 解 gfx1100 offload bundle（在 exe 同目录生成 strata.exe.N.hip-amdgcn-amd-amdhsa--gfx1100）
llvm-objdump --offloading strata.exe
# 2) 找含 attn_chunk_kernel 的 bundle
for f in strata.exe.*gfx1100; do n=$(llvm-nm "$f" | grep -c attn_chunk_kernel); [ $n -gt 0 ] && echo $f $n; done
# 3) 读 vgpr_count / vgpr_spill_count
llvm-readelf -n <bundle> | grep -E "\.name:|\.vgpr_count|\.vgpr_spill_count"
# 或直接跑本仓库的 tools/vgpr_dump.py strata.exe
```

A/B 脚本：`bench/lc3_ab.py`（prod/ctrl/new 三臂）、`bench/lc184_ab.py`（ql184 的 off/on）、
`bench/lanecell_ab.py`（prod vs 去 LANECELL 重建）、`bench/vpipe_ab.py`（VPIPE=0 下的 lane-cell 开关）。
结果：`docs/logs/{lc3_ab,lc184_ab,lanecell_ab,vpc_ab}.out`、`docs/logs/vgpr-2026-12-18.txt`。

注：这轮 A/B 都在 **300W 功耗墙**下（用户告知）；与 12-16 的旧轮次（非 300W）绝对数不可直接比，本轮各臂同轮交替、可比。
