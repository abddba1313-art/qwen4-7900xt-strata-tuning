# 2026-12-16 MTP 草稿头瘦身：--mtp-draft-vocab（106,299 词）+ --mtp-q4 head → 窗口 −8.1%（同接受率下 ≈ +8.8% decode）

口径：生产 uncensored 配置，同 exe `strata.exe` md5 `5779d653d64f714ebe59c76e3e7d54db`（Dec 10 生产树，未换 exe）；
MTP chain4b、spec 4、kv int8、47K 真实中文 corpus `real_zh.txt`、temp 1.0、6 seeds × 2 轮、轮间倒序交替；每臂新起服务。
脚本：`bench/mtp_slim_ab.py`（输出 `mtp_slim_ab.out`）、冒烟 `bench/mtp_slim_smoke.py`。

## 动机

窗口 15.61 ms = verify 12.16 + draft 3.38 + commit 0.07；draft 里最大一块是每个草稿步重读 417 MB 全词表 Q6_K 头。
引擎自带 `--mtp-draft-vocab`（草稿头词表子集）和 `--mtp-q4 all|proj|head`（草稿投影/草稿头换 4bit 副本），生产从没用过。

词表文件 = `terminal/data/draft_vocab.bin`（106,299 ids，md5 `4135aad364e18d71caec866dc37d34e7`，Qwen4 词表 248,320 的 42.8%；
汉字 55,328/55,328、假名/谚文/中文标点全覆盖；real_zh 语料 token 有 1.40% 不在子集内）。
启动日志确认：`strata mtp: draft head over 106299 tokens (170.3 MiB)`；`--mtp-q4: 10 projections as Q4_0 (21.5 MiB)`；
`--mtp-q4: draft head over 106299 tokens as Q4_0 (116.8 MiB read per step, was 170.3)`。

## 五臂 A/B（按 base 窗口长度分布重加权，纯窗口耗时，不吃接受率噪声）

| 臂 | 重加权 ms/窗 | Δ vs base | 同接受率下 decode 折算 | 12 轮 decode 均值 | tok/step 均值 |
|---|---:|---:|---:|---:|---:|
| base | 14.33 | — | — | 168.3 | 2.42 |
| vocab | 13.40 | −6.50% | +6.95% | 181.1 | 2.45 |
| vocab_q4proj | 13.34 | −6.92% | +7.44% | 178.1 | 2.39 |
| vocab_q4head | 13.17 | −8.10% | +8.81% | 181.7 | 2.37 |
| vocab_q4all | 13.17 | −8.12% | +8.84% | 190.0 | 2.55 |

- T4（最大宗窗口）ms：base 15.24 → vocab 14.35 / q4proj 14.31 / q4head 14.15 / q4all 14.05；两轮同向（±0.1 ms）。
- 接受率（12 轮合并）：base 61.9% / vocab 62.6% / q4proj 59.7% / q4head 64.4% / q4all 64.3%；
  配对 tok/step 均值：vocab +2.13% / q4proj −0.14% / q4head −0.71% / q4all +5.88% → 噪声内，无接受率掉点证据。
- ⚠ temp 1.0 下同 seed 接受率噪声 ±4 点，decode 均值差（168→190）含接受率噪声；干净数字是窗口耗时 −8.1%（等接受率下 ≈ +8.8% decode）。

## 结论

1. 词表子集（106,299 词）单独就省 0.93 ms/窗（−6.5%）；再加 `--mtp-q4 head` 到 13.17 ms（−8.1%）；
   `--mtp-q4 proj` 只多 0.06 ms（可加可不加，q4all 与 q4head 实测窗口一样 13.17）。
2. 上线组合：`--mtp-draft-vocab <draft-vocab-qwen4-106299.bin>` + `--mtp-q4 head`
   （草稿只影响接受率，verify 每个 token 仍由主模型判定，输出质量不变；词表子集覆盖全部汉字，real_zh 外溢 1.40%）。
3. 已上线：`config/strata-qwen4-gsq-iq3xxs-512k-uncensored.json` 的 args 追加这两个参数；备份 `.bak-pre-mtpdraft`。
   冒烟（8080 生产配置、两次起服）：ready 9.6 s，两条日志都出现；短问 182 tok / 1003 ms = 181.4 tok/s（草稿接受 96/170），回答正确连贯。
4. swift 两档未动。

## 附：swift-1.5-iq3xxs 针对性内核核查（同一天，纯读+冒烟，不改生产）

问题：swift-1.5-iq3xxs（`config/strata-swift-iq3_xxs-380k.json`，exe = engine-swift-0.1.73-flashnext/strata.exe，
Qwen3.8-Flash-Next，n_embd 2560 / 48 层 / 512 专家）的解码内核是否已经用上 gfx1100 专用核。

1. **已用上**：gfx11 默认集 25 exact + 11 matrix-core 开关全开（含 EXPDEC / EXPERT_V2/V2K / ATTN_LANECELL / MERGE_V2 / HIP_FAST_DEC 等，
   日志 `gfx11 (RDNA3): 25 exact ... on by default`）；gate/up 5 种类型 16/17/18/21/22 全走 AMD 专用 `expdec_gu_kernel`，48/48 层 captured into graph。
   反而 Qwen4（n_embd 2048）对不上 `expdec_gu_ok` 写死的 2560 几何（ED_XB 80）→ gate/up 全 `not covered`。
2. **专家 down 没走专用核**：20/42 全走通用默认核（日志 `down type 20/42 ... not covered: the default kernel runs`）。
   原因：`expdec_down_ok` 要 `STRATA_EXPDEC_DOWN=1`（默认关；20 还要 `STRATA_EXPDEC_D20=1`），而 `native_down_amd_kernel` 要 exp_mode 1/2/4（gfx1100 默认 0）。
   可试（未测，风险小）：`STRATA_EXPDEC_DOWN=1`（+`STRATA_EXPDEC_D20=1`）；引擎注释说 2080Ti 上 Q2_0 down 走 EXPDEC 反慢 ~10%，本机待 A/B。
3. **草稿词表子集 swift 早就在用**：`D:\StrataModels\mtp\rt\draft_vocab.bin` 与 Qwen4 上线那份逐字节相同（106,299 ids），日志 `draft head over 106299 tokens (178.4 MiB)`，无需再加 `--mtp-draft-vocab`。
4. **`--mtp-q4 head` 可用但收益小**：临时配置冒烟（port 8098，未改生产）通过；swift 草稿头已是 Q5_K（178.4 MiB，Qwen4 是 Q6_K 170.3），换 Q4_0 只省 32.4 MiB/步；
   swift 窗口 ~30–45 ms，估计总收益 1~2% 量级（未 A/B）。
5. 12-16 的 hc up Q32_THREADS 1024 + loR 改在 swift exe 里**没有**（swift exe 是 Dec 10 11:59 的 build-tr24-fn 产物）；
   要用需用现 pr7774 源码重编 `build-pr7774-tr24-fn.bat`（flash_next 几何）+ 同口径 A/B；Qwen4 上该改动端到端只 ~1~2%（噪声内），2560 几何下是否同样有效未测。
6. Qwen4 专属、swift 不适用：MTP chain4b 权重、`--kv int8`（swift 仍 k8v4）、`STRATA_RDNA_Q6K=1`/`ROUTE_WIN=1`（Qwen4 档 env）。

冒烟资产：`swsmoke-{base,q4head,q4all}.{engine.log,serve.log,json}` + `profile-swsmoke-*.bin`（本机 `_tests/up0228/`）；生产 swift 配置未动。

## 详细原理（补）

### 草稿头的成本结构：为什么它是 draft 里最大的一笔

MTP 草稿层每个草稿步都要把「草稿头」权重整张读一遍：形状 `[n_vocab][n_embd]`，Qwen4 的 n_vocab = 248,320、n_embd = 2048，头是 **Q6_K**
（约 6.56 bit/权重）→ `248,320 × 2048 × 6.5625/8 ≈ 417 MB`。一个 verify 窗口里草稿层要连续提 3~4 个 draft token（`--spec 4`），
每步都重读 417 MB → draft 占 3.38 ms/窗（窗口 15.61 = verify 12.16 + draft 3.38 + commit 0.07），全部是内存带宽受限的读取。

### `--mtp-draft-vocab <file>`：草稿头只保留一个 token 子集

`rt/draft_vocab.bin` 是一份 int32 的 token id 列表（106,299 个 = Qwen4 词表 248,320 的 42.8%）。引擎绑草稿头时只拷这些行进草稿头 buffer，
草稿 logits 也只在这 106,299 个 token 上算 → 读取量按行数等比缩小：`106,299 × 2048 × 6.56 bit ≈ 170.3 MiB`（原 417 MB）。
- 子集由 `terminal/tools/draft_vocab.py` 生成（`--add cjk` 把整个汉字/假名/谚文/中文标点脚本加进来；原版英文+代码子集里 55,328 个汉字只有 27 个，中文几乎提不出草稿）。
- 代价：不在子集里的 token 草稿**永远不会建议**它 → 可能拉低接受率。`real_zh` 语料里只有 1.40% 的 token 在子集外 → 实测接受率没掉（61.9% → 62.6%）。
- 质量：草稿只是提议，verify 每个 token 仍由主模型按原权重判定并采样 → 输出分布不变。

### `--mtp-q4 head|proj|all`：草稿头/投影在加载时反量化再量化成 Q4_0

`MtpDrafter::make_q4_head`（`mtp.cpp`）：把 `dhead_` 里这 106,299 行（Q6_K）拷回 host，逐行 `mtp_to_float` 反量化为 float，
再用 ggml 参考量化器 `mtp_quant_q4_0` 重编码成 Q4_0（每 32 值 18 B），**原地替换**（buffer 按两种格式里更宽的行预留）。
→ 草稿头每步读 116.8 MiB（原 170.3）；`--mtp-q4 proj` 另外把 10 个草稿投影（Q8_0 → Q4_0，21.5 MiB）也换掉，只多省 0.06 ms。
`all` = head + proj，实测窗口与 `head` 相同（都是 13.17 ms）→ 选 `head`。

### 为什么窗口 −8.1% 而 decode 折算 +8.8%

窗口时间 = verify + draft + commit。draft 从 3.38 ms 压到约 2.2 ms → 窗口 14.33 → 13.17 ms（−8.1%）。
decode tok/s 还乘接受率（tok/step），temp 1.0 的接受率噪声 ±4 点会盖住均值差（168 → 190 不含干净信号）；
干净判据是「等接受率下」：窗口 −8.1% ≈ decode +8.8%。
