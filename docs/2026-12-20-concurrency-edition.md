# 2026-12-20：Strata 并发专版（16K/8 槽）＋ WDDM 溢出核对 ＋ 磁盘持久化前缀 KV

硬件：RX 7900 XT 20 GB（gfx1100），Ryzen 9 7945HX，64 GB DDR5-5600，Windows 11。
模型：Qwen4-35B-A3B GSQ IQ3_S（专家 12.22 GiB，10240/10240 pairs），MTP chain4b spec 4，int8 KV，cvec。
引擎：`strata.exe` 0.1.73 q4_lite（clang24 / TheRock 10.2）自编树（pr7774 + 既有补丁）。

## 1. 结论一览

| 项 | 结果 |
|---|---|
| WDDM 共享显存溢出 | **无**。Dedicated 恒 18262 MiB；Shared 恒 20792 MiB（大底数是 host arena/共享映射，不是溢出），16K prompt prefill+decode 全程最大 +1.0 MiB |
| 磁盘持久化前缀 KV（`--conversation-spill-persist`） | **有效**。6.2K 对话被淘汰写 SSD（123 ms/212 MiB）；重启 adopted 2 条；重放 6159 token prompt：6155 reused + 4 read，**131 ms**（未持久化 2073 ms），wall 0.21 s vs 2.23 s（约 10× TTFT） |
| 并发专版单流 | 与现役持平：6175-token prompt，专版 3113.4 tok/s prefill / 179.4 tok/s decode；同时刻现役 512K 配置 3062.3 / 176.0（差在 MTP 接受噪声内） |
| 并发专版 8 并发 | 8×（约 6.0–6.5K prompt，gen 256，temp 1.0）：8 条 wall 20.7–20.8 s；端到端 **98.3 tok/s**（2048 tok / 20.8 s），每条 12.3–12.4 tok/s；稳态批窗 262 windows、avg 7.78 rows、23.51 ms/window = **330.9 tok/s**；专家缓存 10240/10240 全驻留 |
| 对照（同机同功耗状态） | 32K/2048 b8：39.5 s / 51.8 tok/s / 162 tok/s 窗；32K/8192 b8：23.8 s / 86.2 / 242.7；16K/7168 b8（reserve 512）：21.5 s / 95.1 / 293.6；最终专版：**20.8 s / 98.3 / 330.9** |

## 2. 为什么之前 32K/2048 的 4/6/8 并发只有 ~165 tok/s（机制）

- 服务端准入串行：一条 prompt 读完，槽位才开始/继续解码。`--prefill 2048` 把一条 6K prompt 切成 3–4 段，每段之间按 `STRATA_BATCH_DECODE_SHARE=0.5` 插 decode。结果：每条 prompt 的读取时间被插空拉长到 2.8–5.1 s；窗内平均只有 2.2–2.8 个槽在解码（先来的在解码、后来的还没准入），批窗固定开销摊不开。
- 把 prompt 块放大到 ≥ 一条 prompt（如 7168/8192）：每条 prompt 变成**一块**读完（~1.8–2.0 s at 3.1–3.5K tok/s），8 条很快全部准入；随后 8 个槽一起进 7.78 行/窗的批窗，摊薄 dense/shared/启动开销，稳态行率从 162 → 294–331 tok/s。
- 但大块有代价：prompt > 块大小时，块读会冻住其他槽数秒，且 prompt path 借走的专家缓存槽更多（见下）。所以并发专版用“**单流大块、并发小块**”：
  - 单流（无槽在解码）：用 `--prefill 16384`（与现役单流一致）；
  - 批模式（有槽在解码）：`STRATA_BATCH_PREFILL_CHUNK=7168` 把读取 piece 压到 7168 token（256 倍数），每条 6K prompt 仍一块，11K prompt 分 2 段并只在段间插 decode（实测 936 ms）。
- 显存账必须满命中：16K 上下文每槽 0.25 GiB（8 槽 2.03 GiB）；`--vram-reserve-mib 512` 时自动缓存只有 10063/10240 槽（少 177 槽，命中率仍 99.6%），但缺的专家走 CPU 很贵，**单流 decode 从 179 掉到 134 tok/s、8 并发窗从 23.5 涨到 32 ms**。把 reserve 降到 256 后 10240/10240 全驻留，单流与并发都恢复。上下文用 16K 而不是 32K 也是同一原因：32K 每槽 0.44 GiB（8 槽 3.5 GiB）→ 缓存 8681/10240（84.8%），窗 32.06 ms（243 tok/s）；16K 才全驻留（330.9 tok/s）。

## 3. 并发专版源码补丁

文件：`engine/src/program/generate.cpp`，补丁 `patches/0020-batch-prefill-chunk.patch`。
唯一改动：批模式 prompt 读取循环里，计算 piece 大小时读取 `STRATA_BATCH_PREFILL_CHUNK`：

```cpp
const int64_t batch_cap = [] {
    const char* v = std::getenv("STRATA_BATCH_PREFILL_CHUNK");
    if (v == nullptr || v[0] == '\0') return (int64_t) 0;
    const int64_t c = (int64_t) std::max<long long>(0, std::atoll(v));
    return c >= 256 ? (c / 256) * 256 : 0;
}();
const int64_t chunk_beside = (batch_cap > 0 && o.batch > 0 && batch_on() && sp.chunk() > batch_cap)
                                 ? batch_cap : sp.chunk();
const int64_t C = planned ? std::max<int64_t>(1, chunk_beside / plan.chunk) * plan.chunk
                          : std::max<int64_t>(chunk_beside, 1);
```

- `batch_on()` 为假（单流/无槽解码）时 `chunk_beside == sp.chunk()`，单流路径逐字不变。
- `batch_on()` 为真且 `--prefill > cap` 时，piece 大小 = cap，于是每个 piece 是一块 ≤ cap 的 prompt 读取，piece 之间仍按原逻辑插 decode / BYIELD。
- 只影响 prompt 分块方式，不改任何 kernel、权重或采样；批内不同分块与单流分块可能在末位比特上有常规 chunk 差异（与 `--prefill` 本身同性质）。
- co-read（BCO）路径未改；源码树服务端的 `STRATA_COALESCE_PREFILL` 在本机冷突发下不触发（首请求先走 solo GEN，转槽 BGEN 时 REUSED 全 prompt，co_run 未被调用、BCO 丢失），未采用。

## 4. 并发专版配置与构建

- exe：`engine-qwen4-0.1.73-q4lite/strata-conc.exe`，39,243,264 B，md5 `091529e5748eb08875ec3812aa5b46fc`；`build-pr7774-tr24.bat strata`（`-DSTRATA_GEOMETRY=q4_lite`）。
- 配置 `config/strata-qwen4-gsq-iq3s-16k-conc8.json`，相对现役 IQ3_S 512K 配置改：
  - exe → `strata-conc.exe`
  - `--max-context 524288 → 16384`
  - `--prefill 32000 → 16384`
  - `--vram-reserve-mib 512 → 256`
  - 追加 `--batch 8`、`--conversation-spill-persist`
  - env 追加 `STRATA_BATCH_PREFILL_CHUNK=7168`
  - 独立 log 与 `expert_profile_save`（`...16k-conc8.bin`），不动现役 learned profile。

启动关键行：`--batch: 8 slot sessions on CUDA0 (0.25 GiB each)`、`expert cache 10240 slots, 12.22 GiB of VRAM`。

## 5. 磁盘持久化前缀 KV（`--conversation-spill-persist`）

- 引擎 0.1.73 自带该开关（`conversation_spill.hpp`，conversation cache 的 SSD tier）。默认只在 RAM 淘汰/装不下时写盘，且默认随引擎结束删目录；加 `--conversation-spill-persist` 后 SSD tier 固定在 `<data>/conversation-spill/fp-<模型指纹>/`，重启采用。
- 实测（`--conversation-cache-mib 384`、`--conversation-spill-mib 1024`、独立 spill 目录）：
  1. 3 条对话 ~6.2K/6.1K/6.5K token：第 3 条准入时 evicted 2 条，spilled 1176 tokens（140 MiB，111.5 ms）＋ 6174 tokens（123.3 ms）。
  2. 重启同配置：启动行 `kept across restarts: 2 conversations adopted from the last run, 342 MiB`。
  3. 重放 P：`conversation cache: read 6174 tokens back from the SSD tier in 87.0 ms ...; restored 6155 tokens (checkpoint) in 22.3 ms` → `prompt 6159 tokens = 6155 reused + 4 read in 131 ms (30.5 tok/s)`，wall 0.21 s（对照不重启/无 spill 时 prompt read 2073 ms、wall 2.23 s）。
- 现役生产配置 8 GiB conversation cache：只有 RAM 满才会 spill；开启持久化只改变 spill 目录与重启采用，不改变平时内存行为。已加进并发专版配置；现役配置未动。

## 6. WDDM 共享显存溢出核对

- 方法：`Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory` 每 ~100 ms 采 `strata.exe` 的 `DedicatedUsage`/`SharedUsage`（脚本 `bench/gpu_sample.ps1` + `bench/wddm_check.py`），覆盖启动、模型加载、图捕获、预热与 16,462-token prompt（prefill 4069.2 tok/s + decode 64 tok 178.4 tok/s）。
- 结果：Dedicated 恒 18262.0 MiB；Shared 基线中位 20791.8 MiB（大底数是 Windows 把引擎 19.3 GiB host arena/共享映射记在 Shared），请求中最大 20792.8 MiB（**+1.0 MiB**），无动态溢出。
- 注意：`torch.cuda.mem_get_info()` 只报 dedicated，抓不到 WDDM spill；应看 Shared 增量。

## 7. 复现/资产

- 构建：`build-conc2.log`；源码备份 `generate.cpp.bak-pre-batchchunk`。
- 测试脚本：`bench/par_src.py`（源树服务端 + 环境变量）、`bench/par_test.py` 基础、`bench/wddm_check.py`、`bench/gpu_sample.ps1`、`bench/spill_test.py`。
- 日志：`docs/logs/par_src_conc16p16k8r256.out`、`par_src_b8c16p7kr256.out`、`par_src_b8p8k.out`、`par_src_b8.out`、`wddm_check.out`、`spill_test3.out`、`conc-config-smoke2.serve.log`。
- 回滚：配置切回 `strata-qwen4-gsq-iq3s-512k-uncensored.json`；删除 `strata-conc.exe` 不影响生产；源码恢复 `generate.cpp.bak-pre-batchchunk`。

## 8. 最终 exe 复核（md5 091529e5…，NUL 字面量修正后重编）

- 单流 6175-token prompt：prefill 3115.9 tok/s（1982 ms），decode 177.2 tok/s（1445 ms，drafts 145/292）。
- 8 并发：wall 20.8–21.0 s，端到端 97.6 tok/s（2048 tok / 21.0 s），每条 12.2–12.3 tok/s；批窗 262 windows、7.78 rows、23.97 ms/window = 324.6 tok/s；expert cache 10240/10240。
- 与修正前构建（20.8 s / 98.3 / 330.9）差异 = 运行噪声；构建仅修 `' '` 字面量写法。
