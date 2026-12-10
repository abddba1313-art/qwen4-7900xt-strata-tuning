# MTP 草稿层精度：Q4_K → Q8_0，接受率 +6.9 点（2026-12-11）

一句话：**在用的 MTP 草稿层专家是 4-bit 的，换成 8-bit 后接受率从 59.2% 涨到 66.1%、decode 从 167.1 涨到
~178 tok/s，代价只有 +403 MB 显存，prefill 不变。** 这是这一天唯一拿到的实质收益，其余六节全是排除法。

本文是 `D:\Strata\strata专家自学习配置.txt` 第九十三～九十九节的对应记录，数字与口径完全一致。

---

## 1. 为什么之前是 4-bit

引擎自带的 MTP 打包工具 `terminal/tools/mtp_pack.py` 头注释写明：专家格式在
`q2_0 / q4_0 / iq4_nl / q8_0` 之间**按实测接受率选**，不是按重建误差。2026-12-07 上线的那一版选了 Q4_K
（`gu_type 12`，experts.bin 453 MB），之后没人回头验过精度这一维。

`mtp.cpp` 里能改的只有 experts 的格式，dense 的九个矩阵被硬编码钉死（见第 4 节）。

## 2. 做法：同一个 shard，只换专家编码

用已打过 12-07 MTP 补丁的 shard1（`E:\models\qwen4-35b\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`）
重新导出，不换模型、不换版本：

```
python tools/mtp_rt_qwen4.py     --gguf  <shard1>     --out   D:\StrataModels\mtp\qwen4-rt-q8-20261207     --experts-q8
```

| | dense.bin | experts.bin | gu_type | 合计 |
|---|---|---|---|---|
| q4k（原） | 69,106,688 B | 452,984,832 B | 12 (Q4_K) | 522 MB |
| q8（新） | 69,106,688 B（**cmp 逐字节相同**） | 855,638,016 B | 8 (Q8_0) | 925 MB |

只有专家变，dense 一个字节没动——所以收益只能来自专家的量化损失。

## 3. 实测：6 个 seed，5 胜 1 负

生产 uncensored 配置，仅 `--mtp` 路径不同；真实中文语料 47K、256 generated、temp 1.0、每轮新进程、
同一 learned 表副本。脚本 `bench/mtp_q8_ab.py`。

| seed | q4k 接受 | q8 接受 | Δ |
|---|---|---|---|
| 11 | 71.9% | 67.1% | −4.8 |
| 12 | 53.3% | 61.3% | +8.0 |
| 13 | 63.6% | 76.9% | +13.3 |
| 21 | 53.1% | 61.5% | +8.4 |
| 22 | 54.3% | 61.5% | +7.2 |
| 23 | 61.6% | 64.5% | +2.9 |
| **合计** | **874/1477 = 59.2%** | **912/1397 = 65.3%** | **+6.1** |

第三批（seed 11/12/13 复测）再得 469/692 = 67.8%、decode 182.1，并入后 **66.1%（1381/2089）**。
decode 均值 167.1 → ~178（+5.1~7%）。prefill 三组均值 4,575.8 → 4,639.4（+1.4%，噪声内）。

## 4. 走到头了：dense 全 BF16 不可行

加 `--dense-bf16` 重新导出后，引擎拒绝加载：

```
strata generate: mtp: fc_embedding.weight is missing (q8_0)
```

原因在 `engine/src/core/mtp.cpp:489`：

```c
const char* required[] = {"fc_embedding.weight","fc_hidden.weight","self_attn.q_proj.weight",
    "self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight",
    "mlp.shared_expert.gate_proj.weight","mlp.shared_expert.up_proj.weight","mlp.shared_expert.down_proj.weight"};
for (const char* n : required) if (!q8(n)) { err = "mtp: " + n + " is missing (q8_0)"; return false; }
```

这九个张量走 `native_mmvq`（多列 MMVQ），没有 BF16 变体。`Q8` 集合里只剩
`self_attn.indexer.index_qk_proj.weight` 一个不受限——改它一个没有意义。

## 5. 想换更准的权重？公开渠道没有

| 候选 | 结果 |
|---|---|
| `Qwen/Qwen4-35B-A3B`（官方 BF16） | **是旧版**。实测 −5.7 点（三个 seed 全输），decode 170.5 → 161.5 |
| `www.modelscope.cn/models/Qwen/Qwen4-35B-A3B` | 与 HF **逐字节相同**（`np.array_equal = True`，max\|diff\| = 0.0），更新时间只差 2 分钟 |
| `Youssofal/Qwen4-35B-A3B-MTPLX-*[-FP16]`（12-10） | 独立的 `mtp.safetensors`（580 MB，45 个 F16 张量），但**反量化后与官方 corr = 0.00036**、mean\|w\| 差 4.8 倍 → 是 MTPLX 自有布局，不兼容 |
| `mlx-community/*-oQ*e-mtp` | `config.json` 无 `num_nextn_predict_layers`，不带 MTP 头 |
| `ISTA-DASLab/.../mtp-patch-20261207.bin` | **唯一内容更好的版本**，但只以 Q4_K 字节形式分发，高精度不可恢复 |

顺带排除了转换 bug：两包（shard1 Q4_K 源 / 官方 BF16 源）的 `pre_fc_norm_embedding`、`pre_fc_norm_hidden`、
`hc_norm`、`q_norm` 四个 norm **逐值相同**（diff 恒 0），所以 −5.7 点不是 `--enorm-plus1` 之类的约定差异，
是权重内容本身不同。

**结论：Q8_0（gu_type 8）是本机 MTP 精度终点。改引擎支持 BF16 无收益。**

## 6. 顺带的三个测量

**spec 长度 × 草稿器（八组）** —— 假设「新草稿要重调 spec」被否证，spec 4 仍最优：

| 草稿器 | spec 3 | spec 4 | spec 5 | spec 6 |
|---|---|---|---|---|
| MTP | 178.8（72.2%） | **180.4（62.4%）** | 146.4（40.1%） | 133.2（34.3%） |
| DFlash2 | 111.6（28.0%） | 111.8（27.8%） | 111.7（27.6%） | 131.1（34.3%） |

每步耗时反解：`step_ms ≈ 7.3 + 2.2 × spec`（固定 7.3 ms = 一次目标前向 + KV，每草稿 2.2 ms）。

**真实语料 vs 合成语料** —— 合成英文条款模板偏乐观 8.6 点：

| 档 | decode | 接受 |
|---|---|---|
| 短问答（用户原话 10 条） | 183.9 | 65.9% |
| 真实语料 8K | 159.5 | 52.7% |
| 真实语料 21K | 178.7 | 63.6% |
| **真实语料 47K** | **153.2** | **53.8%** |

语料来源：`longctx-proxy` 会话快照里的 82 段真实中文技术正文（20,935 字），不是构造的。
→ **引用 decode 时以真实语料为准：生产 uncensored 的真实 decode ≈ 153~180。**

**接受率 → decode 的映射**（同一配置三 seed 实测，非外推）：48.4% → 152.7、56.7% → 166.8、
63.3% → 178.9、84.7% → 217.3。每 +10 个点接受率约 +20~25 tok/s。

## 7. 上线与回滚

```
config/strata-qwen4-gsq-iq3xxs-512k-uncensored.json
    --mtp  D:\StrataModels\mtp\qwen4-rt-q4k-20261207     (旧)
        -> D:\StrataModels\mtp\qwen4-rt-q8-20261207       (新)
```

备份 `*.bak-pre-mtpq8`。冒烟：真实 prompt 200 token 回答连贯正确（瑞利散射 ∝1/λ⁴、蓝光散射效率为红光
5–10 倍），reasoning_tokens 99、无退化。回滚即还原 json，q8 目录保留。

显存：加载后仍余 2,817 MiB free，20 GB 卡无压力。

## 8. 这对「要不要训练 MTP」的意义

真实基线是 53.8%（不是合成语料的 62.4%），按第 6 节的映射，训练到 75% 接受率约到 195~205 tok/s，
即 **+27~34%**——比早先按 62.4% 基线算的 +11~22% 值钱。但训练要 12~14 小时、跨两天，
卡点在「让引擎吐 hidden state」（源码只有 `STRATA_LOGITS_DUMP`，没有 hidden 出口，须改 C++ 重编）。

---

## 附：原始记录（配置档第九十三～九十九节）

九十三、spec 长度×草稿器 八组扫描：现配置已是最优，假设否证（2026-12-11）

★要验的假设：现役 `--spec 4` 是按旧草稿（45% 接受）定的；12-07 换新 MTP 把接受率拉到 63% 后，
  spec 的最优值可能已经变了。若 63% 下 spec 5/6 更好，是白拿的收益，训练草稿可以往后放。
★口径：uncensored 生产配置（int8 KV、cvec 控制向量）、同 pack、46,900 token 合成 prompt、256 generated、
  temp 1.0、每轮新进程、同 learned 表副本；**`STRATA_SPEC_COST=0`**（固定窗口，测的是 `--spec` 本身而不是自适应策略）。
  只改临时 json，生产未动。脚本 `D:\Strata\_tests\up0228\spec_scan.py`。
  | 草稿器 | spec 3 | spec 4 | spec 5 | spec 6 |
  |---|---|---|---|---|
  | **MTP** | 178.8（接受 72.2%，2.44 tok/step） | **180.4（62.4%，2.84）** | 146.4（40.1%，2.59） | 133.2（34.3%，2.69） |
  | DFlash2 | 111.6（28.0%，2.88） | 111.8（27.8%，2.91） | 111.7（27.6%，2.91） | 131.1（34.3%，3.37） |

★结论：
  1) **MTP spec 4 仍是最优**（180.4），spec 3 与它差 0.9%（噪声内）→ **假设否证，没有白拿的收益**，
     现配置不用动，训练草稿这件事也就没有被推后。
  2) 接受率随 spec 单调降（72.2% → 62.4% → 40.1% → 34.3%），但 tok/step 在 spec 4 达峰（2.84）——
     最优点是"接受率×窗口"的乘积，不是接受率本身。
  3) DFlash2 在叙述性内容上全线落后（111~131 vs MTP 180），且它最优点在 spec 6（131.1）——与 code 档用 spec 6 一致。
     再次确认第八十九/九十节的分工判断。
★每步耗时反解（MTP 四档拟合）：step_ms ≈ 7.3 + 2.2 × spec
  （spec3=13.6 / 4=15.7 / 5=17.7 / 6=20.2 ms 实测反推）→ 固定开销约 7.3 ms（一次目标模型前向 + KV），
  每个草稿约 2.2 ms（草稿前向 + 验证）。这个系数可用来估算任何"接受率/窗口"组合的产出。

★接受率→decode 的映射（§76 同一配置三 seed 实测，非外推）：
  | 接受 | 48.4% | 56.7% | 63.3%（当前均值） | 84.7% |
  | decode | 152.7 | 166.8 | **178.9** | **217.3** |
  → 每 +10 个点接受率约 +20~25 tok/s。据此：训练后 75% ≈ 200、80% ≈ 210、85% ≈ 217（**预测，非实测**）。
  换句话说，就算自己重训草稿成功，uncensored 档的收益是 +11~22%（180 → 200~220），不是质变；
  而 code 类内容现在用 DFlash2 已实测 236.8 tok/s，比"训练后的 uncensored"还快。
★注：本节 180.4 与第九十节的 157.2 差异来自 `STRATA_SPEC_COST`（本节关、九十节为生产默认开），两数不可混引。


九十四、code 档从启动器撤下 + 更正 236.8 的口径（2026-12-11）

★用户实测反馈："code 版本速度并不快"。查下来是**我引错了一个数**：
  §90 里那条 code 类 236.8 tok/s（接受 57.9%）出自**短 prompt**（几十 token），
  不是 47K 口径。把它当成 code 档常态、进而说"code 什么都不用做"是错的，本节更正。

★code 档 47K 的真实数字（同 47K、同 exe、同 pack，不同日期）：
  | 口径 | 数字 | 出处 |
  |---|---|---|
  | 短 prompt、temp 0、DFlash2 spec 6 | 236.8（接受 57.9%） | §90 |
  | 47K、temp 0、DFlash2 spec 6（3 轮） | 173.0/172.0/163.4 → **169.5** | §76 |
  | 47K、temp 0、新 MTP spec 6（3 轮） | 162.8/166.1/172.1 → 167.0（−1.5%，噪声内） | §76 |
  | 47K、temp 1.0、代码、spec 4、Cyber-Frost | **203.1**（接受 1.87 tok/步） | §40 |
  | 47K、temp 1.0、代码、spec 5、Cyber-Frost | 183.6（−9.6%） | §40 |
  → **47K 口径 code 档 167~203，与 uncensored 的 180 同一水平**；236.8 只在短 prompt 成立。
  → 连带更正：§93 末尾"code 档 236.8 比训练后的 uncensored（200~220）还快"是错的，
    169.5 < 200~220，**训练后 uncensored 预计反超 code 档**。

★两档差异实测（逐参数比对，非印象）：
  `--draft/--draft-model/--draft-fallback/--draft-conf/--draft-tap/--mtp-draft-vocab` 与 `--spec` 之外
  **其余 22 个 flag 完全相同**；`--temp` **两边都没有设** → 「code 档 = 确定性 temp 0」这个理由不成立。
  所以 code 档的唯一实质内容 = 用 DFlash2 + spec 6 而不是 MTP + spec 4。
  而 §93 的扫描（47K、合成叙述 prompt）显示 spec 4 最优；§40 又显示 code 上 spec 4 最好（203.1）——
  两条都指向"spec 6 不是 code 档的长处"。

★处置（用户 2026-12-11："把 code 版本从启动器里消除，没啥用"）：
  `strata-qwen4-gsq-iq3xxs-512k-code.json` → `D:\Strata\_archive\`（**只挪位置，未删**）。
  启动器 `launcher.py:configs()` 扫 `ROOT.glob("strata-*.json")`，移出根目录即从列表消失，无需改代码。
  验证后启动器列出的配置 = 512K uncensored / 380K swift-iq3_s / 380K swift-iq3_xxs 三条。
  引用未处理（三处，都是文字或历史脚本，不影响运行）：
    `_tests\readme-new.md:217`、`_tests\readme-old.md:163`（提到该档存在）、`_tests\up0228\mtp_new_ab.py:195`（CODE_DF2 臂）。

★待关的口子（未做）：§40 的 203.1（Cyber-Frost + spec 4）与 §90 的 DFlash2 + spec 6 从未同轮对拍，
  §93 的 spec 扫描也只在 uncensored 上做过。若日后要给 code 类内容提速，先在 uncensored 档加 `--temp 0` 重跑
  或把 spec 降到 4 试，比重建第二个配置便宜。


九十五、真实中文语料的接受率实测：47K 只有 53.8%，合成语料偏乐观（2026-12-11）

★缘起：§93 的 spec 扫描用的是合成英文条款模板，担心它高估/低估 MTP 的真实表现，所以补测真实语料。

★语料来源（真实，非构造）：`longctx-proxy-2.9\proxy\sessions\*\snap\*.json` 里 82 段 assistant 正文
  （用户在 Cherry Studio 实际读到的中文技术讨论原文），剥离 `Assistant:` 前缀与 `[...middle truncated...]` 标记后
  共 20,935 字符；短问答档另用本次会话中用户的原话 10 条。留存 `D:\Strata\_tests\up0228\corpus\real_zh.txt`。
  脚本 `D:\Strata\_tests\up0228\realprobe.py`；配置 = 生产 uncensored（MTP spec 4、`STRATA_SPEC_COST=1`、int8 KV），
  每档一次 240 token、temp 1.0、每档新进程、同一 learned 表副本。

★实测（**注意 47K 档是 21K 语料回绕拼接，重复度高，其 prefill 不作结论**）：
  | 档 | prompt tok | prefill | decode | 草稿接受 | tok/step |
  |---|---|---|---|---|---|
  | 短问答（10 条原话） | 170 | 705.6 | **183.9** | 139/211 = **65.9%** | 2.38 |
  | 真实语料 8K | 3,439 | 3,399.0 | 159.5 | 129/245 = 52.7% | 2.16 |
  | 真实语料 21K | 8,433 | 4,093.8 | 178.7 | 143/225 = **63.6%** | 2.47 |
  | 真实语料 47K（回绕） | 47,966 | 4,619.3 | 153.2 | 129/240 = **53.8%** | 2.53 |

★结论：
  1) **合成语料偏乐观。** §93 的合成英文 47K 是 62.4% 接受 / 180.4 tok/s；真实中文 47K 只有 **53.8% / 153.2**。
     → 引用 decode 时应以真实语料为准：**生产 uncensored 的真实 decode ≈ 153~180**（取决于内容与运气）。
  2) **单轮方差极大，本表 n=1 不能当定值。** §76 同一配置三 seed 是 48.4% / 56.7% / 84.7%；
     本节 8K=52.7%、21K=63.6%、47K=53.8% 之间的散布属同一量级，判"长度相关性"证据不足。
  3) 短问答档 65.9% 且 decode 183.9 —— 与"短 prompt 草稿更准"一致（§90 的 236.8 是 DFlash2 短 prompt 口径）。
  4) **训练空间上修**：真实基线 53.8%（不是 62.4%），而 §93 的映射是每 +10 点 = +20~25 tok/s。
     若训练把均值拉到 75%，真实 decode 约 **195~205**（对比现在 153），即 **+27~34%**，而不是先前说的 +11~22%。
     → 这让"训练 MTP"的性价比明显上升，是本节最实质的变化。

★脚本坑（已修，留给下次）：`parse_log()` 读整个 engine.log，**校准请求也会写一行**，
  按 `zip(plan, recs)` 顺序对齐会整体错一位（首轮因此把校准的 2,192 tok/s 印成 Q-short）。
  正确做法是按 prompt token 数匹配，或跳过第一条。本次结论按日志原文逐行核对后给出。


九十六、MTP 专家精度 Q4_K → Q8_0：+6.1 点接受率、decode +5.1%，白拿（2026-12-11）

★由来：用户指出「让引擎吐 hidden 直接生成 MTP」——查证后确认 hidden 是训练数据不是权重来源，
  但由此发现一处从未验证的地方：**在用的 MTP 专家是 4-bit 的**。mtp_pack.py 头注释写着专家格式
  是按实测接受率在 q2_0/q4_0/iq4_nl/q8_0 里选的，而第 76 节上线的是 Q4_K（gu_type 12）。
  → 先测精度，再谈训练。

★资产（**同源，无版本风险**）：直接由已打 12-07 MTP 补丁的 shard1
  （`E:\models\qwen4-35b\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`）重新导出，
  `terminal/tools/mtp_rt_qwen4.py --experts-q8` → `D:\StrataModels\mtp\qwen4-rt-q8-20261207`。
  **dense.bin 与 q4k 版逐字节相同（cmp 确认）**，只有 experts 不同：
  | | dense.bin | experts.bin | gu_type | 合计 |
  |---|---|---|---|---|
  | q4k（原） | 69,106,688 B | 452,984,832 B | 12 (Q4_K) | 522 MB |
  | q8（新） | 69,106,688 B（相同） | 855,638,016 B | 8 (Q8_0) | 925 MB |
  → 只多 **403 MB** 显存；实测加载后仍余 2,817 MiB free，20 GB 装得下。

★A/B（生产 uncensored 配置，仅 `--mtp` 路径不同；真实中文语料 47K、256 gen、temp 1.0、每轮新进程、
  同 learned 表副本；脚本 `_tests\up0228\mtp_q8_ab.py`，6 个 seed 分两轮）：
  | seed | q4k 接受 | q8 接受 | Δ |
  |---|---|---|---|
  | 11 | 71.9% | 67.1% | −4.8 |
  | 12 | 53.3% | 61.3% | +8.0 |
  | 13 | 63.6% | 76.9% | +13.3 |
  | 21 | 53.1% | 61.5% | +8.4 |
  | 22 | 54.3% | 61.5% | +7.2 |
  | 23 | 61.6% | 64.5% | +2.9 |
  | **合计** | **874/1477 = 59.2%** | **912/1397 = 65.3%** | **+6.1** |
  | decode 均值 | 167.1 tok/s | **175.6 tok/s** | **+5.1%** |
  → **5 胜 1 负，两轮方向一致**（第一轮 62.4→68.2 / +5.4%，第二轮 56.2→62.5 / +4.7%）。
  | prefill（3 轮均值） | q4k 4,575.8 | q8 4,639.4 | +1.4%（噪声内，未回退） |

★上线（已做）：`strata-qwen4-gsq-iq3xxs-512k-uncensored.json` 的 `--mtp` 改指 q8 目录，
  备份 `*.bak-pre-mtpq8`。冒烟：真实 prompt 200 token 回答连贯正确（瑞利散射 ∝1/λ⁴、蓝光散射效率 5–10 倍），
  reasoning_tokens 99、无退化。回滚：`cp *.bak-pre-mtpq8` 还原 json（q8 目录保留）。

★意义（对「要不要训练 MTP」的判断）：**精度损失是接受率的一部分，而且补回来的成本只有 40 分钟**。
  §95 的真实基线 53.8% 里，有约 6 个点是 4-bit 量化吃掉的。这也提示：若继续走精度路线，
  还有两档未试——① dense 也升精度（现为 q8_0 混合，可试全 BF16，`mtp_pack.py` 从 1.72 GB BF16 张量打）；
  ② experts 已是 Q8_0，再往上只有 F16/BF16（+1.7 GB）。训练应先让位于这两档。


九十七、dense 全 BF16 不可行：引擎硬编码要求 q8_0，Q8_0 专家是精度上限（2026-12-11）

★要试的：dense 部分现为 q8_0 混合（69 MB），若升到 BF16（107 MB）能否再换几接受率点。

★做法（已回滚）：给 `terminal/tools/mtp_rt_qwen4.py` 加 `--dense-bf16` 开关
  （`elif name in Q8 and not a.dense_bf16:` → 大投影走 `bf16()`），从已打补丁的 shard1 重新导出
  `qwen4-rt-q8-bf16dense`（dense 106,707,968 B / experts 855,638,016 B）。

★结果：**引擎拒绝加载**。`strata generate: mtp: fc_embedding.weight is missing (q8_0)`，exit 1。
  源码原因（一手）：`engine/src/core/mtp.cpp:489`
  ```
  const char* required[] = {"fc_embedding.weight","fc_hidden.weight","self_attn.q_proj.weight",
      "self_attn.k_proj.weight","self_attn.v_proj.weight","self_attn.o_proj.weight",
      "mlp.shared_expert.gate_proj.weight","mlp.shared_expert.up_proj.weight","mlp.shared_expert.down_proj.weight"};
  for (const char* n : required) if (!q8(n)) { err = "mtp: " + n + " is missing (q8_0)"; return false; }
  ```
  这 9 个张量必须 q8_0，因为走的是 `native_mmvq`（多列 MMVQ）路径，没有 BF16 变体。
  `Q8` 集合里只剩 `self_attn.indexer.index_qk_proj.weight` 不受此限——**一个张量，实验无意义**。
  → 包已删除，开关保留在脚本里（无副作用，`--dense-bf16` 不传即原行为）。

★结论：**MTP 的精度上限就是 agora 的配置**——dense 强制 Q8_0、experts 已到 Q8_0（gu_type 8）。
  再往上只有 experts 的 F16/BF16（+1.7 GB 显存，Q8→F16 的误差远小于 Q4→Q8），不值一试。

★Q8 版第三轮复测（seed 11/12/13，与第九十六节同口径）：76.4% / 52.7% / 77.1%，合计 469/692 = **67.8%**、
  decode 182.1。并入第九十六节：三组合计 **1381/2089 = 66.1%**（q4k 为 59.2%），差 **+6.9 点**，
  且三个独立批次的均值分别为 65.3 / 67.8 / 62.5（第 96 节第二轮）——**方向稳定**。


九十八、官方 BF16 源实测 −5.7 点：Qwen4 仓的 MTP 是旧版，引擎改 BF16 无意义（2026-12-11）

★缘起：问「引擎能不能改到支持 BF16」。查了源码，技术上能——`engine/src/kernels/cuda/bf16_gemv.cu`
  已存在，`mtp.cpp` 只是没接。**但先查了「有没有值得喂的 BF16 权重」，答案是没有。**

★一手证据（GGUF header 直读 shard1 的 blk.40）：
  | 张量 | shard1（12-07 补丁后） |
  |---|---|
  | attn_q / attn_k / attn_v / attn_output | **Q4_K** |
  | ffn_gate_shexp / up_shexp / down_shexp | **Q4_K** |
  | nextn.eh_proj | **Q4_K** |
  | indexer.q_proj | BF16 |
  | 各 norm | F32 |
  → **本地 shard1 的源头精度就是 Q4_K**。现有 dense/expert 的 Q8_0 已是"Q4_K → 反量化 → Q8_0"，
    再升 BF16 也只是把同一份 Q4_K 值换个容器，不会更准。

★唯一的 BF16 来源实测（**否证**）：从 `Qwen/Qwen4-35B-A3B`（官方仓，最后更新 2026-12-08）
  用 `mtp_fetch.py`（加 `STRATA_MTP_REPO` 覆盖）拉下 31 个 `mtp.*` 张量（1.72 GB，真 BF16），
  经 `mtp_pack.py --experts q8_0` → `mtp_rt.py`（本轮参数化了 H/FF/NE，原写死 Flash-Next 的 2560/640/512，
  现从专家张量形状推断 → 2048/512/256）生成 `D:\StrataModels\mtp\qwen4-rt-q8-official`。
  dense.bin 与现役 q8 版**逐字节不同（首 4 MB 差 87.2%）**，确认是不同源头。
  | seed | q8（Q4_K 源，现役） | q8off（官方 BF16 源） | Δ |
  |---|---|---|---|
  | 11 | 63.5% | 57.8% | −5.7 |
  | 12 | 62.0% | 52.1% | −9.9 |
  | 13 | 60.8% | 59.6% | −1.2 |
  | **合计** | **447/720 = 62.1%** | **425/753 = 56.4%** | **−5.7** |
  → **三个 seed 全输**，decode 170.5 → 161.5。

★结论：**官方仓的 MTP 是 12-07 更新之前的版本**（Qwen 仓 12-08 更新的是模型主体，MTP 未跟进）。
  12-07 的新版 MTP 目前只有 `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` 的 `mtp-patch/` 一个来源，
  且它只以 **Q4_K** 形式提供（补丁打在量化 GGUF 的 blk.40 上）。
  → 因此：**改引擎支持 BF16 无收益**——没有高精度权重可喂；Q8_0 就是本机可达的最优精度。
  资产保留 `D:\StrataModels\mtp-bf16-q4`（1.72 GB）+ `qwen4-rt-q8-official`（备份用，**不上线**）。

★脚本改动（均为参数化，不传即原行为，无副作用）：
  `mtp_fetch.py` 加 `STRATA_MTP_REPO` 环境变量（原写死 Qwen3.8）；
  `mtp_rt.py` 从专家张量形状推断 H/FF/NE、加 `--dense-bf16`；
  `mtp_rt_qwen4.py` 加 `--dense-bf16`。


九十九、HF 全站搜 12-07 版高精度 MTP：三个候选全否（2026-12-11）

★用户指示：去 HuggingFace 找 12-07 新版 MTP 的高精度权重。搜了三类，全部否证。

★① ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF（现役来源）
  文件列表只有 `mtp-patch/{mtp-patch-20261207.bin,.json,patch_mtp.py}`，**只以 Q4_K 形式提供**
  （补丁直接替换量化 GGUF 的 blk.40，不是独立权重）。无 BF16/F16 变体。

★② Youssofal/Qwen4-35B-A3B-MTPLX-Optimized-Speed[-FP16]（2026-12-10，MTPLX 3.0，最像目标）
  两个仓的 `mtp.safetensors` **是同一个文件（579,729,704 B）**，含 58 个张量：
  45 个 F16（fc_embedding/fc_hidden/全部 hyper_connection/norms）+ 13 个 U32（MLX affine 4-bit，
  带 scales/biases；attn 的 q/k/v/o、shared_expert、switch_mlp 专家、router 都是量化）。
  **实测解包失败**，两条独立证据：
  a) **维度对不上官方**：header 里 `q_proj.weight` 是 [8192, 512] uint32。官方的 q_proj 是 8192×2048
     （本轮从 `Qwen/Qwen4-35B-A3B` 拉的真 BF16 张量量得：33,554,432 B = 16,777,216 个 bf16 值）。
     512 uint32 按标准 8-value packing 解出 4096 值、按 4-value packing 解出 2048 值——
     但 `scales` 是 [8192, 32]，两种 packing 分别暗示 group 128 / 64，与 README 自述的 group 32 都不符。
  b) **反量化结果与官方毫无相关**：按 4-value packing 解出 [8192, 2048]（形状正确）后与官方 BF16 比对，
     `corr = 0.00036`、mean|w| 0.0918 vs 官方 0.0191（差 4.8 倍）→ 解出来的不是同一组权重。
  → 判断：**这个包是 MTPLX 自有的 MTP 实现，与 Qwen 官方/ISTA 的布局不兼容**，不能转。

★③ mlx-community/Qwen4-35B-A3B-oQ{3,4,6,8}e-mtp（12-07）、pedroberaldo/…-oQ4h-fp16-mtp（12-04）
  `config.json` 里 **没有 `num_nextn_predict_layers`、没有 mtp 相关键**，文件列表里也没有独立 MTP 文件
  ——"mtp" 只是仓名里的卖点标注，MTP 头不在其中（或已被丢弃）。

★④ ModelScope 复核（用户指 https://www.modelscope.cn/models/Qwen/Qwen4-35B-A3B/files，2026-12-11 补）
  仓库结构、更新时间（MS 2026-12-08 06:27:55 UTC / HF 12:08 06:25:25 UTC，差 2 分钟 = 同批同步）、
  31 个 MTP 张量的 shard 分布与形状**完全一致**；`mtp.fc_embedding.weight` 直接 range 下载后与 HF 版
  **逐字节相同（np.array_equal = True，max|diff| 0.0，corr 1.000000）**。
  → ModelScope 与 HF 是同一份，官方两个渠道都不含 ISTA 补丁里那次改动。
  另核对：两包（shard1 Q4_K 源 vs 官方 BF16 源）的 `pre_fc_norm_embedding` / `pre_fc_norm_hidden` /
  `hc_norm` / `q_norm` 四个 norm **逐值相同**，所以第 98 节的 −5.7 点不是 `--enorm-plus1` 之类的 norm 约定差异，
  而是 **ISTA 补丁确实改了权重内容本身**（且只以 Q4_K 分发，高精度不可恢复）。

★结论：**HuggingFace 上不存在 12-07 版 MTP 的 BF16/F16 权重**。12-07 的更新目前只有一个分发渠道
  （ISTA 的 Q4_K 增量补丁）。→ 第 98 节"改引擎支持 BF16 无意义"的结论成立且加强，
  **Q8_0（gu_type 8）是本机 MTP 精度的终点**。
★资产与脚本（保留，不占生产路径）：
  `D:\StrataModels\y_mtp.safetensors`（553 MiB，MLX 包原件）、`mtphdr.bin`（header 样本）、
  `_tests\up0228\mlx_mtp_convert.py`（转换器，**解包逻辑未经证实，勿直接使用**）、
  `D:\StrataModels\mtp\qwen4-rt-mlx-20261210`（该脚本产物，**未验证、未上线**）。
