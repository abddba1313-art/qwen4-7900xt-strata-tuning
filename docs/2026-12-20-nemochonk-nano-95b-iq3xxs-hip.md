# 2026-12-20：NemoChonk-Nano-95B-A7B（GSQ-RCO IQ3_XXS）在 RX 7900 XT 上用自编 strata-nemochonk 0.1.85 HIP 引擎——IQ2/IQ3 解码核、混合量化专家对、CPU 视觉

> 机器：RX 7900 XT 20GB（gfx1100）+ Ryzen 9 7945HX 16C32T + 64GB DDR5-5600，Windows 11，Strata v0.2.35 源码自编（clang 24 / TheRock 10.2），引擎版本 0.1.85。
> 模型：`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf`（40.57GB，1048 张量，40 块：32 GDP + 8 DSA + 28 MoE + 4 Dense）。
> mmproj：`mmproj-BF16.gguf` → llama-quantize 转 `mmproj-NemoChonk-Q8_0.gguf`（3.37GB → 1.83GB），CPU 视觉。MTP：`mtp-…-Q8_0.gguf` 原文件直用。

## 1. 为什么官方引擎跑不了这个模型

v0.2.35 的 `strata-nemochonk`（源码 `engine/src/nemochonk`）自带 GGUF 加载器，但 `nc_gguf.hpp` 的 `nc_qtype_from_gguf` 只认到 F32/F16/Q*_K/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/Q2_K/MXFP4/BF16——**不认 ggml IQ 系列**（GGUF 类型 16/17/18）。官方 0.1.85 引擎实跑首报：

```
ERROR loading engine: unsupported GGUF dtype 16 for blk.3.indexer.proj.weight
```

而这个 GSQ-RCO 量化是**逐张量混合精度**（RCO 搜索给每个张量单独选类型）：

| 张量 | 数量 | 类型 | 形状（K×N） |
|---|---:|---|---|
| attention/ssm/gate/latent/shared 等稠密权重 | 392 | Q8_0 | 各层 |
| 路由专家 `ffn_up_exps` | 28 | IQ3_XXS×8 / IQ2_XS×1 / MXFP4×19 | 768×4096×512 |
| 路由专家 `ffn_down_exps` | 28 | IQ2_XS×14 / IQ2_XXS×6 / IQ3_XXS×8 | 4096×768×512 |
| `indexer.proj`（DSA 8 层） | 8 | IQ2_XXS | 3072×4 |
| `output.weight` / `token_embd.weight` | 1/1 | Q6_K / Q5_K | 3072×262144 |
| 其余 norm/bias | — | F32/F16 | — |

28 个 MoE 层每层的 (up, down) 专家对是 6 种混合组合：(IQ3_XXS,IQ2_XS)、(IQ2_XS,IQ2_XS)、(IQ3_XXS,IQ2_XXS)、(MXFP4,IQ2_XS)、(MXFP4,IQ3_XXS)、(MXFP4,IQ2_XXS)。原引擎只允许 (MXFP4,MXFP4) 或 (K-quant,K-quant) 对。

## 2. 三种 IQ 块布局与解码公式（ggml 定义，码表见 `engine/include/strata/quant/strata-quant-common.h`）

- **IQ2_XXS**：256 值 66 B = `d`(fp16,2B) + `qs[32]`(u16)。每 32 值块 ib（8 个/超块）取 8 字节 `aux32[2]`（`qs+8*ib`）：
  `db = d * (0.5 + (aux32[1] >> 28)) * 0.25`；4 组×8 值：组 l 的码表索引 = `(aux32[0]>>(8l))&0xFF`（`iq2xxs_grid[256]`，每项 8 字节无符号幅值），符号码 = `(aux32[1]>>(7l))&127`（`ksigns_iq2xs[128]`，第 j bit 对应第 j 个值取负），`w[j] = db * grid[j] * ±1`。
- **IQ2_XS**：256 值 74 B = `d` + `qs[32]`(u16) + `scales[8]`。每组 l：`q16=qs[4*ib+l]`，码表索引 `q16&511`（`iq2xs_grid[512]`），符号码 `q16>>9`；比例 `db = d*(0.5 + ((l<2)? sc&0xF : sc>>4))*0.25`。
- **IQ3_XXS**：256 值 **98 B**（2 + 64 + 32，不是 74）= `d` + `qs[64]` + `scales_and_signs[32]`。每 32 值块：`a = *(u32*)(p+66+4*ib)`，`db = d*(0.5+(a>>28))*0.5`；4 组×8 值 = 两个 4 字节码表项拼接：`iq3xxs_grid[qs[2l]]`（值 0..3）与 `iq3xxs_grid[qs[2l+1]]`（值 4..7），符号码 `(a>>(7l))&127`（bit j 对 j=0..7）。
- **MXFP4_BLK（raw GGUF 类型 39，17 B / 32 值）**：`e8m0` 比例字节 + 16 字节半字节对（元素 j<16 = 字节 j 低 nibble，j≥16 = 字节 j-16 高 nibble）。设备内核里不转 OCP，而用 2×e2m1 整数表 `lut2={0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}`，点积 = `0.5 * 2^(e-127) * d_act * Σ q8·lut2`。

实现陷阱：IQ3_XXS 块字节误当 74 会让后 2/3 层权重错位（第一次实跑打出重复乱码 "트남…"），按 98 修正后立即正确（2+3=5）。

## 3. 内核接入方式（`nc_kquant_kernels.cu`）

nemochonk 的 kquant 家族用统一「q8_1 激活图」：`[K int8] + [K/32 float d] + [K/32 float d·Σq]`（32 值一块，块内 amax/127 缩放）。新模板沿用同一契约：

- lane 映射：一个 256 值超块 = 8 个 32 值块 × 4 个 8 值组 = 32 lane，每 lane 正是「一个 32 值块里的一个 8 值组」：`ib=lane>>2`、`l=lane&3`。
- 每 lane 用 1~2 次码表读取还原 8 个整数权重，与自己那 8 个激活 int8 做整数点积，再 `acc += db * d_act * sumi`；行末 warp 归约。符号按位取负（±1 幅值，幅值 ≤0x3e 全在 int8 内）。
- `warp_dot_dispatch<QT>` / `kq_row_bytes_ct<QT>` 加分支后，**稠密 GEMV（M≤6）、MoE batched（NC=1）、MoE grouped（NC=8 + shared memory）全部自动获得新格式**；7 处宿主 switch（线性层 bf16/f32、w1 q8 融合、w1 非融合、w2、grouped w1、grouped w2）各补 IQ2_XXS/IQ2_XS/IQ3_XXS/MXFP4_BLK 4 个 case。
- 预填充 M>6 路（反量化→bf16→hipBLAS GEMM）：补 `k_dequant_iq2_xxs/iq2_xs/iq3_xxs<DstT>` 与 `launch_dequant_t` 分支；与 host 参考逐位一致。
- CPU 冷专家池（`nc_cpu_mxfp4.cpp` 的 `kquant_row_multi_tok_scalar`）：同一套公式的标量多 token 实现（每 32 值块整数点积 `acc += db·d_act·sumi`）。
- 引擎侧（`nc_engine.cu`）：专家对判定改为 `nc_qtype_is_rowquant(q1) && nc_qtype_is_rowquant(q2)`（rowquant = kquant ∪ IQ ∪ MXFP4_BLK），纯 (MXFP4,MXFP4) 对仍走原 OCP 快路；IQ 稠密层纳入 `nc_can_cache_linear_bf16`。

## 4. CPU 视觉（mmproj）与 Windows UTF-8

- 官方 PR 引擎的 `nc_mmproj.hpp` 视觉编码器走 GPU（每层临时 cudaMalloc + cublas，权重逐层 host `read_tensor_f32` 上传，280² 图要 11s，1540² 图的 scores 矩阵 12100² ×4B = 586MB + 4 个 99MB 缓冲，20GB 卡的 VRAM 余量（模型占 18.4GB）装不下）。
- v0.2.35 的 ncx 运行时自带 CPU 视觉（`ncx/ncx_vision_cpu.cpp`，AVX2/AVX512 fp32 16 行面板 GEMM，规则「<24GB 卡的图像读由 CPU 跑」）。本补丁新增 `nc_mmproj_cpu.hpp`：复用其 `CpuVision`/`Pool`/`cpu_linear`，把 GGUF 张量（BF16/Q8 均可，`read_tensor_f32` 反量化）按 16 行面板打包成 fp32 `CpuMat`（`v.patch_embd`→patch，`v.blk.N.attn_q/k/v/out`、`ffn_gate/up/down`，`mm.input_norm`→pre_mm，`mm.patch_merger`→merger，`mm.1/2`→w_in/w_out），图像预处理（bicubic a=-0.75、align 28、CLIP mean/std）复用 `nc_mmproj.hpp`，输出拼 `v.token_embd.img_break` 行与 GPU 路一致。
- 引擎加 `--mmproj-cpu 0|1`（-1 自动：`cudaMemGetInfo` 总 VRAM <22GiB 走 CPU，与 ncx 的 `ncx_vision_pick_gpu` 同规则）。实测 280² 图 1.5~1.7s、840² 图（60×60 patches→929 视觉 token）18.6s。代价：1.7B 权重常驻 RAM fp32 ≈6.8GB。
- `nc_main.cpp` 入口加 Windows 宽字符 argv→UTF-8 重建（`CommandLineToArgvW` + `WideCharToMultiByte`）+ `SetConsoleOutputCP(CP_UTF8)`，否则中文 `--chat` 经 ANSI(GBK) 进来变成乱码 token；hip CMake 给 exe 链接 shell32。

## 5. 构建与部署

```
build:  D:\StrataSrc\build-nc-hip-tr24.bat
        cmake -S engine/src/nemochonk/hip -G Ninja -DNC_HIP_ARCH=gfx1100 -DCMAKE_BUILD_TYPE=Release
        clang 24 (TheRock 10.2 sdk) + VS18 vcvars64，HIP flags -Xclang -fno-cuda-host-device-constexpr
产物:   build-nc-hip-0235/strata-nemochonk-pr.exe（CMake 目标 strata-nemochonk，OUTPUT_NAME 改名）
部署:   D:\Strata\engine-nemochonk-0.1.85-hip\strata-nemochonk.exe + 从 engine-qwen4-0.1.73-q4lite 复制的
        rocm/rocblas/hipblaslt/DLL 运行时（2.4GB，独立运行）
补丁:   patches/0021-nemochonk-iq-hip-cpu-vision.patch（相对 v0.2.35 原版，11 个文件）
```

运行注意：本机 HIP 设备 0 = 610M 核显（gfx1036）、1 = 7900 XT，必须 `--gpu-ids 1`。

## 6. 数值验证（`nc_iq_test.cpp`，真模型张量）

| 测试 | 结果 |
|---|---|
| host 反量化 vs GPU 反量化核（IQ2_XXS/IQ2_XS/IQ3_XXS 4 例） | diff=0（逐位） |
| 稠密 GEMV M=1/3/4（IQ2_XXS/IQ2_XS/IQ3_XXS/MXFP4 raw） | maxrel 0.12%~0.34%（仅 bf16 输出舍入） |
| CPU 标量点积 vs 参考 | <0.2% |
| MoE batched(NC=1) 与 grouped(NC=8+smem) vs 精确 host 参考（5 组混合对） | maxabs = 0.00000 |
| M=8 预填充路 vs 同法 Q8_0 对照 | 同为 ~2% 量级（bf16 权重舍入固有） |

实跑：`--chat` 2+3→5；看图问答正确识别红方/绿圆/蓝条；MTP accepted 11/12（91.7%，短答）与 251/759（33.1%，1024 token 长答）。

## 7. MTP 要不要量化成 Q4：不要

外部 MTP GGUF（`--mtp-gguf`）引擎只读 `blk.40.*` 共 ≈1.80GB，其中 1.71GB 已经是 4bit MXFP4 专家（`ffn_up/down_exps`），其余 Q8_0 小权重合计 ~86MB；文件里的 `output.weight`/`token_embd.weight`（各 855MB Q8_0）引擎不读——草稿头复用主模型的 `output.weight`（Q6_K）。再量化到 Q4 最多省 ~40MB 且降草稿精度，不值得；直接使用 Q8_0 原文件。

## 8. 冒烟数字（非正式基准，仅供功能对照）

- 加载 25~31s；无 MTP：dense 4.32GiB VRAM + 专家 14.06GiB VRAM（233/512 槽/层）+ host RAM 专家 30.90GiB；带 MTP：4.60GiB + 13.78GiB（203 槽/层）+ 34.75GiB。
- 短答 tg 18~40 tok/s（VRAM 专家命中 88~99%）；1024-token 长答 52.84 tok/s（MTP 33.1%）。
- HTTP `/health` 与 `/v1/chat/completions` 已验（ss=OpenAI 兼容，`--served-model-name nemochonk`）。

## 9. 图形启动器集成与 380K 上下文（单请求）

- 380K（`--ctx 389120`）下 KV 量化实测（MTP 开）：bf16 → dense 8.71GiB + 专家 9.64GiB（142/512 槽/层）；**q8_0 → 7.15 + 11.20GiB（165/512）**；q4_0 → 6.31 + 12.01GiB（177/512）。q8_0 放得下，不需要 K8V4（引擎 `--kv` 只有 bf16/q8_0/q4_0 整体三档）。对照 32K/64K/128K = 4.89/5.24/5.94GiB（199/194/183 槽）→ 每 32K 约 +0.35GiB、-5~6 槽。
- HTTP 服务改动（`nc_http_server.hpp`）：启动打 `[nc-http] ready: http://host:port/v1`（启动器就绪标记）；新增 GET `/` 提示页。
- 图形启动器（`D:\Strata\launcher.py`）加 `direct: true` 配置支持：直接起引擎自带 HTTP 服务（不走 control serve），用 `--ctx` 显示 380K；配置 `D:\Strata\strata-nemochonk-iq3xxs.json`（q8_0 KV、MTP d=2、CPU 视觉、`--gpu-ids 1`、port 8080）。
- nemochonk `/props` 返回 `total_slots: 1`：服务本身单槽串行，天然按单请求运行。

## 10. 提速：AVX2 IQ/MXFP4 CPU 专家内核 + chunk 1024（2026-12-20）

- 起点（380K q8_0，MTP d2）：bench 2048pp/128tg = pp 56.8 / tg 18.0 tok/s；HTTP 6932-tok 冷 prefill 159.6 tok/s。
- 根因 1：CPU 冷专家池 AVX2 分支只覆盖 5 种 K-quant，IQ2_XXS/IQ2_XS/IQ3_XXS/MXFP4_BLK 落标量；VRAM 只有 160-165/512 槽/层，~20-23% 专家查询走 CPU → 拖住 prefill 与 decode。
- 根因 2：prefill chunk 自动公式 headroom = freeVRAM − (全量模型字节 + kv) → 40.57GB 模型恒为 0 → chunk 总是 256。
- AVX2 内核（`nc_cpu_mxfp4_avx2.cpp`）：每 32 值块恢复 32 字节无符号幅值向量 G（码表 set_epi64x / pshufb）+ 符号字节掩码 M（ksigns→u64 字节掩码，or(M,1)=±1）→ `sign_epi8(aq, SGN)` → `maddubs+madd` 精确 u8×s8 点积；IQ2_XS 用 halves 分乘 db0/db1；MXFP4_BLK pshufb 16 项幅值表 + cmpgt 定符号、0.5×e8m0 比例。nc_iq_test 多 token 校验对 host 参考 <0.2%。
- chunk 1024（配置写入 `--chunk 1024`）；eprof 周期保存（HTTP 每 60s 落盘，launcher taskkill 也不丢热专家画像）。
- 复扫（bench 2048pp/128tg，MTP d2）：chunk512 pp 229.9/tg 27.7（164 槽）；**chunk1024 pp 267.1 / tg 27.9（160 槽）**；chunk2048 pp 292.0/tg 26.7（153 槽）；depth1 26.4、depth3 26.6、无 MTP 26.7 → d2 最优。
- 最终 HTTP：短答 26.2（原 23.7）、中文长文 25.8（原 18.4，+40%）、代码 20.1（原 15.7，+28%）、6932-tok 冷 prompt 31.1s=222.9 tok/s（原 43.4s/159.6）、重复 50.3ms（原 84.5）、长提示解码 36.7~39.6 tok/s。prefill ×1.7（对自动 chunk 起点 ×4.7），decode +28~55%。

## 11. 启动器默认设置修正（reasoning none + model id）

- HTTP 默认 `reasoning_effort=low` 时，未带 reasoning_effort 的请求只流 `reasoning_content`（无 content），且单线程服务生成期间 /health 不响应 → 客户端看着像挂了。启动器配置加 `--reasoning none` + `--served-model-name nemochonk` 后，普通 SSE 请求 delta 全为 content（首字 0.64s）。

## 12. HTTP 多线程与 AVX-512 VNNI 负结果（2026-12-20）

- HTTP 服务改为每连接一线程（生成路径 std::mutex 串行），生成期间 /health 0.001s 返回。
- 写了 VPDPBUSD（AVX-512 VNNI）版四格式内核并做微基准：Zen4 上 IQ2_XS 0.84×、IQ3_XXS 0.61×/0.53×、MXFP4 1.08× —— 比 AVX2 maddubs 路径慢，已回退删除（负结果）。
- --cpu-threads 32 与 30 无差。剩瓶颈：40.57GB 模型 / 19.2GiB 显存 → 68.8% 专家在 host RAM，CPU 占解码 ~42%；可选 KV q4_0（+12 槽/层约 +5%）但用户定 q8_0。
