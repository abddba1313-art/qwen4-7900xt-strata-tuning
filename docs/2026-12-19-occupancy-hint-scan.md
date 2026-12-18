# 2026-12-19 — `__launch_bounds__` 的 occupancy 提示（waves/SIMD）扫描：0.1.73 的 `attn_chunk_kernel` 默认 108 VGPR / 0 spill 已是最优

**一句话**：Avalon（llama.cpp fork）用 `__launch_bounds__(nthreads, occupancy)` 的第二参数（HIP 下 = waves/SIMD，预算 1536 VGPR/SIMD）按形状查表；
我们照同一机制给 0.1.73 的 `attn_chunk_kernel` 扫了 N——唯一能把 VGPR 压下来换 occupancy 的档（N=15/16 → 96 VGPR + 18 spill）实测 **慢 1.6~1.8%**；N=12（110 VGPR）与默认同档、噪声内。
**结论：不加第二参数（默认 108 VGPR / 0 spill）就是合适值，不采纳任何 occupancy 提示。**

## VGPR / spill（`tools/vgpr_dump.py`，`attn_chunk_kernel<1, LANE_CELL=true>`，kv_mode=1 int8）

| `__launch_bounds__(THREADS, N)` | VGPR | spill | 说明 |
|---:|---:|---:|---|
| 默认（无第二参数） | 108 | 0 | 基线 |
| 3 | 108 | 0 | cap=1536/3=512，不绑定 |
| 12 | 110 | 0 | 比默认多 2 个，同档（按 8 粒度都归 112） |
| 15 | 96 | 18 | cap=1536/15 → 96 |
| 16 | 96 | 18 | cap=96（1536/16） |
| 18 | 108 | 0 | 超 16 waves/SIMD 上限，被编译器忽略 |

N=15/16 下其它 KV 模式：`<3,true>`（k8v4）96 / 24、`<0,true>`（fp16）96 / 9、`<2,true>`（q4_0）96 / 5。完整数据 `docs/logs/vgpr-occupancy-2026-12-19.txt`。
（对照：上游发布 0.1.83/0.1.84 的 `<1,true>` 是 256 VGPR / 584 spill，见 `docs/2026-12-18-lanecell-spill-7900xt.md`。）

## A/B 结果（47K real_zh；6 seeds × 2 轮；port 8097；300W；重加权窗口 ms）

### Session A — `occ_ab.py`（prod / ctrl / occ16）

| 臂 | decode 均值 | acc | tok/step | 重加权窗口 ms | vs prod |
|---|---:|---:|---:|---:|---:|
| prod（部署 exe 5779d653） | 169.9 | 56.7% | 2.223 | 13.070 | — |
| ctrl（同树重编，108/0，md5 4c60cbb0） | 177.0 | 60.8% | 2.324 | 13.041 | −0.22% |
| occ16（N=16，96 VGPR / 18 spill，md5 dd38d772） | 173.5 | 60.3% | 2.317 | 13.280 | **+1.61%** |

逐 T（pooled ms）：prod T1 10.72 / T2 11.89 / T3 12.78 / T4 14.13 → occ16 10.81 / 12.11 / 13.01 / 14.32（全慢）。
配对 steps/s（抹接受率噪声）：ctrl +0.00%，occ16 −1.72%；decode 均值的 +4.4%/+2.5% 差来自接受率（acc 56.7 → 60.8 → 60.3%），不作判据。

### Session B — `occ12_ab.py`（prod / ctrl / occ12）

| 臂 | decode 均值 | acc | tok/step | 重加权窗口 ms | vs prod |
|---|---:|---:|---:|---:|---:|
| prod | 171.6 | 58.9% | 2.246 | 13.039 | — |
| ctrl（108/0） | 183.8 | 61.7% | 2.479 | 13.077 | +0.29% |
| occ12（N=12，110 VGPR / 0 spill） | 176.1 | 60.3% | 2.308 | 13.050 | +0.08%（vs ctrl −0.2%） |

→ occ12 与 ctrl/默认都在 ±0.3% 噪声内：110 VGPR 不跨 occupancy 档（108/110 都归 112），**无收益也无损失**。

## 结论

- 默认 108 VGPR / 0 spill 已在甜点：**the only occupancy-raising point (96 VGPR / 16 waves) needs 18 spills and loses 1.6~1.8%**。
- `__launch_bounds__(threads, occupancy)` 的语义在我们 clang24 / gfx1100 上确实生效（N=16 → 96 VGPR；N=18 超出上限被忽略），机制学得了，但对这条 kernel 没有收益。
- 若以后换 KV 模式或改 kernel 结构（VGPR 自然值变到 ≤85 不 spill 时），可以用 `tools/vgpr_dump.py` 重测是否值得设 occupancy。

## 文件

- `bench/occ_ab.py`、`bench/occ12_ab.py`（两组 A/B 脚本）
- `docs/logs/occ_ab.out`、`docs/logs/occ12_ab.out`
- `docs/logs/vgpr-occupancy-2026-12-19.txt`
- 候选 exe：`strata-occ-{ctrl,occ12,occ15,occ16,occ18}.exe`（本机 `D:\Strata\engine-qwen4-0.1.73-q4lite\`，未上传）

口径注释：这轮 A/B 都在 300W 功耗墙下；prod 与 ctrl 同轮交替，可比。
