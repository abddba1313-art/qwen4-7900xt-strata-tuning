# 2026-12-10 工作记录：TTFT 两轮实测 + Swift 跨几何移植

摘自本机 `strata专家自学习配置.txt` 第八十三~八十六节，原文未改（仅加标题层级）。
每一项都带本机实测数字与依据；负结果同样保留，避免重复试。

## 八十三、TTFT 第二轮：PLE 表搬出 RAM + 撤 #3431 守卫（2026-12-10，均已落地）

★① `--ple-io ram` → `direct` + `--ple-row-cache 8388608`（纯配置）：
   CLI 实测（47K ids、max-new 256，wall = 载入+预填+解码）：
     ram + 守卫生效   wall 35.1 s，prefill 3,433.7，decode 156.9，日志 `PLE table locked in RAM in 7.5 s`
     ram + 守卫撤     wall 32.2 s，prefill 4,334.3，decode 180.0
     direct + 8M 行   wall 23.9 s，prefill 4,340.5，decode 167.4
     direct + 1M 行   wall 20.7 s，prefill 4,337.3，decode 181.4
   → 载入省 8~11 s，**预填与解码都不降**（decode 157~181 是已知 ±16 噪声带内）。已改生产 json（备份 .bak-pre-ttft）。
   注：serve 路径的 `/health` 就绪时间仍是 20.1 s —— 说明那 20 s 里 PLE 表不是主项（serve 侧还有视觉塔等），
   这条收益在 CLI 路径确定拿到，serve 启动要另查（未做）。
★② 撤 `STRATA_PLE_BATCH=0` 守卫（启动器注入的那个）：
   源码一手：`generate.cpp:25744-25790` 已有 #3431 根因修复——把 1 TiB 以下地址空间预留、引擎跑在新线程上，
   注释原文就是"about one start in ten an alias covered the engine thread's stack"，**默认开启**
   （只有 STRATA_STACK_ISOLATE=0 才关）→ 守卫的前提（v0.1.45 时代）在本树（0.1.73 / v0.2.25）已不存在。
   实测：批量 PLE 共 **20 次启动**（8+12）全部给出同一前缀 `248044 2 351 324…`、max logit 12.3~15.5、无退化轮
   （对照：守卫打开时反而 2 次启动出现 2 个不同 id 流）。
   收益：47K prefill **3,433.7 → 4,334.3（+26.2%）**，decode 156.9 → 180.0（噪声内，不降）。
   已改 launcher.py：勾选框默认关（保留可手动开），备份 launcher.py.bak-pre-ttft。
★serve 路径复测（新配置，端口清空后单跑）：up 20.1 s，首轮 3.58 s，续聊 0.13 s，编辑重发 0.20 s，新对话 0.17 s。
   → 与改动前（20.2 / 3.60 / 0.13 / 0.45 / 0.40）相比：首轮没变快，说明 serve 的首轮不在 PLE 上；
   要再降只能动"预热真实前缀"或"砍 prompt 长度"。

## 八十四、TTFT 第三轮：③⑤⑥ 的执行结果（2026-12-10，③⑤ 判无效，⑥ 是唯一剩下的线性杠杆）

★③「启动后预热真实前缀」——**不成立，已否**。实测（serve，系统提示 = 32 个技能的 description 拼成 80,186 字符）：
    新对话第 1 轮（全量读）                TTFT **7.21 s**
    同一对话续 1 轮                        TTFT **0.09 s**
    **另一个新对话、系统提示完全一样**      TTFT **7.20 s**  ← 关键
  → 本引擎按"对话"停车（--conversation-cache-slots），**不跨对话复用同一个系统前缀**。
    所以启动时预热一段前缀，用户真开口时是新对话，仍要从头读（7.2 s）——文件里那条是 llama.cpp 的行为
   （单 KV 比公共前缀），Strata 不适用。**除非客户端保持同一对话，否则预热白做。**
★⑤ `STRATA_PREFILL_CPU_SHARE=auto`——**空转，已否**。实测（47K，同 exe）：
    auto：prefill 4,335.4 tok/s，decode 167.1 ；默认：prefill 4,337.6，decode 176.8 → prefill −0.05%、decode −5.5%（噪声内）
    日志本来就有 `every expert is in the GPU cache (10240 of 10240): the CPU prefill share has nothing to take`
    → 本机全部专家在显存，CPU 没有可分担的部分，这个开关在本配置下无意义。
★⑥「砍固定 prompt」——**唯一还能线性的杠杆**（无引擎风险）。本机固定部分当前构成：
    32 个技能的 description 合计 **14,113 字符（≈7,000 tokens）**，其中最大一条
    `prescription-4check-10check` **3,242 字符**（占 23%），其后 classcad-mcp-cad 1,017 / fusion-mcp-cad 980 /
    modern-web-guidance 863 / happyhorse-video 598 / deep-crawler 592 / python-to-exe 540。
    按 4.2k tok/s 计，**砍 3,000 字符 ≈ 1,500 tokens ≈ 0.36 s**；砍一半技能描述 ≈ 7,000 tokens ≈ 1.7 s。
  → 注：技能 description 只用于"何时触发"，正文不影响；要砍就砍 description 的散文，保留触发关键词。
    这一步动的是 Cherry 的技能文件（全局共享，影响所有 agent 的触发），故未擅自改，等用户点头。
★汇总：serve 路径现在的首字 = 载入 20 s + 首轮 3.6 s（24k） / 7.2 s（30k 系统提示）；续聊 0.09~0.2 s。
  已定的两项收益（第八十三节）在 CLI 路径确定（+26% 预填、−8~11 s 载入），serve 载入那 20 s 仍未拆开。

## 八十五、这两天的 qwen4 改进哪些能搬到 Swift（iq3_xxs / iq3_s）（2026-12-10）

★前提事实（决定了能搬什么）：两套 Swift 配置跑的是 **老 exe** `engine-patched-0.1.70-batch\strata.exe`（11-29），
  不是 0.1.73 那个。把 Swift pack 喂给 0.1.73（q4_lite 几何）会直接拒绝：
  `strata generate: native_experts.txt: layer 0 blob is 1868800 B but its formats make 1196032`。
  原因在几何编译期常量：`geometries/q4_lite.hpp` 写死 **n_expert 256 / 40 层 / hidden 2048**（qwen4），
  而 Swift pack 头是 **v3/v4, n_expert 512, blob 1,868,800 B（iq3_xxs）/ 2,176,000 B（iq3_s）**。
  → 内核级补丁（V 预取、IQ down 融合核、栈隔离）都编在 q4_lite 那个 exe 里，**Swift 用不到**；
    要拿，得用同一份源码按 `flash_next`（引擎默认几何，不传 -DSTRATA_GEOMETRY）另编一个 exe。

★能直接用的（配置级，已落地，都实测过预填/解码不降）：
  Swift 分块 `--prefill auto:16384` → **32768**（iq3_xxs，47K ids、128 token 解码）：
      6144  → 8 块  1,783.9 tok/s
      16384 → 3 块  2,266.2 tok/s
      24576 → 2 块  2,377.8
      32768 → 2 块  **2,386.7 tok/s（比 6144 快 +33.8%）**，decode 59.5 不变，rc=0 不崩
    iq3_s 同改（`--prefill 32768`）：3 块 2,045.0 tok/s（iq3_s 的 pack 更大 50.3 GB，块内仍按 2 万 token 走）。
    日志里引擎会打 WARNING（8192 以上在 7900 XTX 上崩过，#1630），本机实测 24576/32768 均 rc=0；
    若哪天崩，回 16384（仍比原值快 27%）。
  Swift 加 `--ple-row-cache 8388608`：**无收益**，2,265.5 vs 2,266.2（prefill）、decode 59.4 vs 59.1 → 不加。
  撤 `STRATA_PLE_BATCH=0`（启动器那勾选框）：Swift 走同一条 launcher 环境注入，**已经一起生效**。
  qwen4 `-code` 配置补上 `--ple-io direct --ple-row-cache 8388608`（原为 ram），与 uncensored 对齐。

★搬不了的（别浪费时间）：
  hipBLASLt 调优表是 qwen4 形状（2048×512 那套 GEMM），Swift 维度不同 → 命中不了，等于没开；要收益得重跑一次 tune。
  MTP 草稿 / spec 4 / `STRATA_SPEC_COST` 这些是 qwen4 pack 的草稿权重，Swift 用的是 `D:\StrataModels\mtp
t`，不能混。
  TTFT 预热前缀那套（第八十四节）在 Swift 上同样不成立（按对话停车）。

★若要给 Swift 也吃内核收益：构建命令 `D:\StrataSrc\build-pr7774-tr24.bat`（不带几何参数或 -DSTRATA_GEOMETRY=flash_next），
  产物需先过算子级门（prefill_fused_iq_test / prefill_decode_golden），再换 Swift 配置里的 `exe` 字段；未做，属下一步。

## 八十六、Swift 吃到 qwen4 那批内核收益：按 flash_next 重编 + 算子级门（2026-12-10，已上线）

★做法：同一份打补丁的源码（D:\StrataSrc\pr7774\src\engine），换几何常量重编一个 exe。
  `D:\StrataSrc\build-pr7774-tr24-fn.bat` = build-pr7774-tr24.bat 去掉 -DSTRATA_GEOMETRY=q4_lite（回到引擎默认 flash_next），
  构建目录 D:\StrataSrc\build-tr24-fn。编出 strata.exe 38,642,176 B（178/178 链接通过）。
  为什么必须重编：q4_lite.hpp 写死 n_expert 256/40 层/hidden 2048（qwen4），Swift pack 是 512 专家 48 层，
  直接喂 q4_lite 版会报 `layer 0 blob is 1868800 B but its formats make 1196032`。

★算子级门（两项都过）：
  ① prefill_decode_golden 跨几何逐位：q4_lite 版 `--write` 与 flash_next 版 `--write` 生成的文件 **6,817 B 完全相同（cmp 无差）**；
     flash_next 版拿 q4_lite 的 golden 校验：`oracle (ggml to_float): 0 of 5242880 values differ`，`decode digests: 144 of 144 groups equal`。
  ② prefill_fused_iq_test：本 pack 实际用到的两对全过——
     IQ2_XS / IQ4_NL（Swift iq3_xxs，gu17/d20）fused vs int8 模型 rel RMS 4.03e-05、worst 1.05e-03；
     IQ3_XXS / IQ4_NL（Swift iq3_s，gu18/d20）rel RMS 4.97e-05、worst 8.81e-04。
     该门 exit=1 只因 `IQ3_XXS / IQ3_XXS（down=IQ3_XXS）not covered`——我们三个 pack 都不用这个 down 格式。

★实测（47K ids、同机、同 pack、greedy）：
  Swift iq3_xxs：老 exe 2,385.2 → **新 exe 2,657.4 tok/s（+11.4%）**，decode 59.5 → 59.2（128 token 口径，不变）
  Swift iq3_s  ：老 exe 2,045.0 → **新 exe 2,261.1 tok/s（+10.6%）**，decode 55.6 → 55.5（不变）
  → 与 qwen4 那一次的 +10.9% 同量级，来源相同（IQ down 走融合 FP16 张量核 + V 预取）。

★线上部署：新建自包含引擎目录 `D:\Strata\engine-swift-0.1.73-flashnext\`
  = 新 exe + 生产 0.1.73 的全套 DLL（amdhip64_7 / hipblaslt-100202 / libhipblaslt 等）+ rocm、rocblas、hipblaslt、tuning 四个目录联接（junction）。
  关键坑：只建 rocm 联接不够，rocBLAS 初始化会找 `<exe目录>
ocblas\library\TensileLibrary.dat` 直接退出（rc=0xC0000409）。
  两个 Swift 配置的 `exe` 字段已指向它（备份 .bak-pre-swift），自包含跑通 rc=0、prefill 2,608.3 / 2,248.1。
  回滚：把 exe 字段改回 `D:\Strata\engine-patched-0.1.70-batch\strata.exe`。

★Swift 上试过但没收益的（别再加）：
  STRATA_HIP_WMMA=0 → prefill 2,772 → 2,218（−20%，qwen4 那条不能照搬）
  STRATA_SPEC_COST=1 → decode 69.5 vs 71.4（无收益，第一次 78.0 是离群）
  STRATA_ROUTE_WIN=1 → 2,655（−4%）
  --spec 6 → 67.1、--spec 3 → 64.0（spec 4 最好）
  --ple-row-cache 8388608 → 预填/解码均无变化
