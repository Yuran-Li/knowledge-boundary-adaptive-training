# KBAT 研究进度与实验证据

本文是唯一权威研究进度文档。状态与结果以对应运行的日志、回执和原始报告为依据。每次正式实验结束后在此更新进度、关键发现、研究判断、局限和证据位置。历史记录不授予新实验执行权限。

## 固定 1024 基线

本地 `main` 已快进合入工程提交 `39e5d8e6837f119937752382433b7ae6ad10b987`，汇集 Qwen Phase2、Gemma P1 与 Qwen L2 的签收实现。后续新方法统一从正式主线开发，起点由本地标签 `kbat-v2.0-cpu-verified` 标识。复核范围见 [验收摘要](acceptance1024.md)，数据和调用见 [首页](../README.md)。历史 400/512 记录保留原口径，本轮仅做 CPU 回归，未新增研究实验。

## 当前方向与进度

Knowledge Boundary Adaptive Training（KBAT）是工作名称。论文中的方法名称、最终算法和技术贡献尚未确定。我们研究模型自主解题行为和对外部数学指导的响应，关注数学推理 post-training 的三个目标。

|目标|要回答的问题|可观测证据|
|---|---|---|
|Capability Acquisition 获取|原先未解的题能否独立解出？|相对 fresh Initial 或 R1 的新增成功、Pass@K 与 Avg@K|
|Capability Consolidation 巩固|首次成功后能否重复独立成功？|同一检查点的重复成功率、Avg@K，以及跨轮持续成功。三者分开报告|
|Capability Retention 保留|已会的题和留出能力是否退化？|已解题回退、历史 All-correct 表现和 Omni Validation 表现|

当前工作研究问题可随证据调整。

1. **RQ1.** Do problems with similar autonomous success rates exhibit different responses to external guidance?
2. **RQ2.** How do different forms of supervision affect capability acquisition and retention?
3. **RQ3.** Can knowledge-boundary information guide the allocation and strength of supervision to improve independent reasoning performance?

|阶段|状态|本轮决策|
|---|---|---|
|5A–5D|COMPLETED|保留 A/B/C 对照和机制分析，区分首次成功、重复成功与保留|
|6A · D2 · Guidance-weighted GRPO|COMPLETED|相对 C2 未过冻结巩固门槛，不追加该臂|
|6B · E2 · Entropy-Adaptive Fine-Tuning（EAFT）|COMPLETED|相对 A2 保留改善、P 组获取下降，存在取舍|
|6C · F2 · Finetuning with Sampling|PROPOSED|联合分析建议暂缓，尚未开展|
|7A · G2 · Auxiliary SFT with Continued OPSD|COMPLETED|较 C2 提高 P 组平均获取，保留与外部验证未过门槛。维持 C2 为主对照|
|7B · Truncation Recovery Diagnostic|COMPLETED|在共同评分题上，延长预算部分缩小 Numina 差距。G2 仍有终止问题和保留损失，维持 C2 主对照|
|7 · Proposed Method|待实验决定|基于 6A–6C 实际暴露的局限决定研究方案|
|512 题 · KL 方向与在线 Mixed 路由|COMPLETED|四组 Level 1 及 CPU 核验完成。保留 B0 为性能基线，M1 为后续训练对照候选|

**2026-12-18 多伦多时间**，D2、E2 和 G2 的正式训练、独立评估及配对分析均完成。见 [6A–6B 联合分析](#phase-6a6b-联合分析)。此前提出的均权对照仍未实施。G2 与固定前缀续写诊断已完成，见下文 Phase 7A、7B。

## Qwen Mixed+Zero 512 · Omni-MATH Rule 固定八抽

2026-12-23，brandon 上的 `qwen-m1-omni1500-k8-v1` 已完成独立 CPU 验收。沿用 Qwen3-4B-Instruct-2507 和第 32 步权重，仅补 M1 第 3–8 抽 9,000 条，复用 27,000 条。全部 1,500 题均有原件，5 个历史超时视图集中在同一题，无新增未知。耗用 8.368 GPU 小时。

8K 共同完整 1,499 题，B0、M1、M1-F 的 Avg@8 分别为 53.29%、53.77%、53.95%，Pass@8 为 69.51%、69.51%、69.11%。M1 相对 B0 净增 58 抽，配对差 +0.48 [−0.18, 1.18] 个百分点，净覆盖为零。M1-F 相对 M1 的前两抽差为 +1.47，第 3–8 抽为 −0.24，合计 +0.18 [−0.46, 0.83] 个百分点。现有证据不足以确认 Forward KL 优于 Reverse KL。该开发题单已多次使用，题级区间不包含训练种子波动。详见 报告（外置 `runs/research/qwen-m1-omni1500-k8-v1/REPORT.md`）、统一外评（外置 `runs/research/qwen-m1-omni1500-k8-v1/EXTERNAL_EVAL.md`） 和 验收索引（外置 `runs/research/qwen-m1-omni1500-k8-v1/INDEX.md`）。

## 512 题 · KL 方向与在线 Mixed 路由

**2026-12-23，多伦多时间。** 四组从 Qwen3-4B-Instruct-2507 的同一 B0 和未训练 LoRA 独立启动，B0 的 weight_id 为 `3277a0ba7863748edf136b573c4f32e5b8bff837b06e053353ef1464d54377fc`。冻结数据 `mixed_zero_512/v1` 的 manifest SHA-256 为 `95d84ad81bad173e67f543faaaf3d2e3bee5b10791101818265b0e5be8918f01`。Verified Zero 256 题历史八抽全败。Observed Mixed 256 题中 244 题实抽八次，只有 113 题八抽均可判，另 12 题实抽四次。历史标签只用于选题和配批，缺失不计失败。

各组同序训练一轮，每步 16 题，每题在线四抽，共 32 步。OPSD 的冻结教师可见完整解，师生在教师 Top-128 内重归一化，逐项单侧裁剪上限 0.06。M0、M0-F 全量 OPSD，M1、M1-F 仅在当步同组四抽答对一至三次时使用 GRPO，分别路由 196、171 题。后缀 F 表示仅将 OPSD 从 Reverse KL 改为 Forward KL。首批同态缓存复用，后续按各自策略采样。未独立测评训练集。

|模型|Omni 4K Avg@2 (%)|8K Avg@2 (%)|8K Pass@2 (%)|8K Avg@2 相对 B0 及 95% 区间（百分点）|
|---|---:|---:|---:|---:|
|B0|43.50|53.30|59.40|参照|
|M0|42.30|53.10|59.00|−0.20 [−2.60, +2.10]|
|M1|43.80|53.81|61.12|+0.60 [−1.70, +3.01]|
|M0-F|40.40|53.80|59.60|+0.50 [−1.70, +2.70]|
|M1-F|42.80|54.30|60.20|+1.00 [−1.20, +3.20]|

**主结果。** Omni 500 题两抽，8K Avg@2 为主指标。M1 有一条 8K 评分超时，涉及该项的配对限 499 题。题级联合 bootstrap 固定抽次、预算和模型的对应关系，PCG64 种子 42，重抽 10,000 次。原主比较 M1 − M0 为 +0.60 [−1.70, +2.91] 点，新增主比较 M0-F − M0 为 +0.70 [−1.50, +2.90] 点，交互为 −0.10 [−3.61, +3.41] 点。M1-F 点估计最高，四组相对 B0 均无明确增益。M0-F 从 4K 到 8K 提高 13.40 点，但其 4K 比 B0 低 3.10 点。

**局限和判断。** MATH 只取原先导 100 题，AIME 2025 和 2026 各 30 题，均三抽。4K 使用原始 token 前缀，B0 全部复用。AIME 对终答格式敏感，放宽标签空白的诊断不替换主分。单训练种子、开发集重复使用及未校正多重比较限制推断。保留 B0，若后续需要训练对照，优先考虑 4K Avg 和 8K Pass 较高的 M1。待验证的问题是在保持 4K 答案交付率的条件下，在线 Mixed 使用 GRPO 能否在独立样本和不同训练种子上稳定提高 8K Avg@2。未启动后续实验。

**运行和证据。** brandon，8 张 RTX 6000 Ada，训练与采样各四卡。Python 3.12.9、PyTorch 2.6.0、vLLM 0.8.4、Transformers 5.13.0、PEFT 0.15.2。训练沿用 formal400、Math-Verify 0.8.0 和匿名复核，外评沿用 Math-Verify 0.9.0 与 AIME 整数标签。合计 48.33 GPU 卡时。CPU 从落盘记录复算指标与配对统计，未重复判分。

- Reverse 运行 mixed-zero512-m0-m1-level1-v1（外置 `runs/research/mixed-zero512-m0-m1-level1-v1/INDEX.md`），代码 `7b82b1e709f71115c583ae24d46e287463f8b718`，完成回执（外置 `runs/research/mixed-zero512-m0-m1-level1-v1/LEVEL1_COMPLETE.json`）。
- Forward 运行 mixed-zero512-forward-level1-v1（外置 `runs/research/mixed-zero512-forward-level1-v1/INDEX.md`），代码 `dde04117c2dce8fb154399fb3d24201cf1bbab59`，联合报告（外置 `runs/research/mixed-zero512-forward-level1-v1/REPORT.md`）、独立核验（外置 `runs/research/mixed-zero512-forward-level1-v1/VALIDATION.json`）、完成回执（外置 `runs/research/mixed-zero512-forward-level1-v1/COMPLETE.json`）。

## 研究演进与证据

> 历史代码路径以[归档恢复树](HISTORICAL_INDEX.md)为准。下文的运行记录及原始结果保持外置。

下文用 `E` 代表 `experiments/numina15_boundary_r2`，`G` 代表其下的 `guidance_learning_pilot`。历史报告、回执和评估文件从 `KBAT_HISTORY` 下读取，代码路径从当前仓库读取。阶段目录和资源映射见 [环境说明](environment.md#资源映射)。历史结果摘自已有报告，没有重新运行实验或重新评分。

**上游标准训练另有一套 Phase 0–3 编号。** 原项目 `E/RESEARCH_PLAN.md` 第 1 节从自主恢复、外部辅助恢复、训练后边界变化与定向干预提出早期问题。后续已完成数据冻结与冒烟、标准 SFT/RLVR、能力诊断、实证分析，并补充 SFT + forward KL 0.1。探索性 Test 的 256 道可评分题上，标准 SFT 和 RLVR 相对 Initial 的单次准确率变化分别为 −23.7 和 +1.5 个百分点。见 `E/AUTHORIZATION_PHASE0_3.md`、`E/POST_TRAINING_STATUS.md` 末条、`E/POST_TRAINING_ANALYSIS.md` 的 Independent performance 及 `E/SFT_KL_0P1_REPORT.md`。以下使用 Guidance Learning 主线编号。

|已完成阶段|已有结果与证据范围|原项目证据，相对 G|
|---|---|---|
|1 Pilot、1C|先诊断 100 道历史 Zero，再扩展至 500 题。461 道共同题上，提供 Relation 后准确率从 1.14% 升至 8.35%，Pass@8 从 7.38% 升至 17.79%。这是提示下表现，尚未训练| `GUIDANCE_LEARNING_PILOT_REPORT.md` 表 1，`expanded_characterization/PHASE1C_EXPANDED_REPORT.md` 表 1–2|
|2|461 题、两轮。Initial、Relation OPSD、Full-solution OPSD、Full-solution SFT 的训练题 Avg@16 依次为 1.03%、1.74%、2.59%、6.81%，Omni Validation Avg@8 为 45.17%、45.88%、47.87%、23.15%。OPSD 与 SFT 学习率分别为 5e-6、5e-5| `phase2_learning_comparison_461/PHASE2_LEARNING_COMPARISON_REPORT.md` 第 5–16、49–54 行及同目录配置|
|3|Primitive OPSD 训练 452 题。共同训练题中的 407 道 fresh Initial 失败题上，Primitive、Relation、Full-solution OPSD 分别获取 25、33、41 题。后两臂原训练集多 9 题| `phase3_primitive_opsd/PHASE3_PRIMITIVE_OPSD_REPORT.md` 第 3–11 行|
|4A|414 道 fresh Initial K16 未解题中，SFT 与 Full OPSD 共获取 131 题，交集 18 题。预测逐题收益差的折外 Spearman ρ 为 0.323，基础控制模型为 0.218。仅为训练题离线分析| `phase4a_supervision_predictability/PHASE4A_SUPERVISION_PREDICTABILITY_REPORT.md` 第 3–11 行|
|4B|只训练 1,000 道历史 Mixed 题，G4，全参数 GRPO。500 道未参与优化的历史 Zero 题上 Avg@8 变化 +0.05 pp，95% 区间 [−0.43, +0.53]| `phase4b_boundary_dynamics/PHASE4B_BOUNDARY_DYNAMICS_REPORT.md` 第 3–9 行|
|5A、5B|Shared R1 和 A/B/C 各两轮续训完成，见下方统一对照。5A 还完成离线升级分析和 SFT 审计| `phase5a_kbat/{completion.json,offline_escalation/REPORT.md,sft_audit/SFT_AUDIT_REPORT.md}`、`phase5b_no_sft/completion.json`|
|5C|7 个有效历史批次、6 个不同前态。SFT 系数 1 相对 0 有 5/7 批出现示范拟合改善且正确自主轨迹 NLL 相对上升。相比更新前，两条件平均 NLL 均下降| `phase5c_sft_mechanism/PHASE5C_SFT_MECHANISM_REPORT.md` 第 3–11 行、`interpretation.md` 第 3–11 行|
|5D|324 道可分析题上，错误持续性与 A3−C3 Avg@8 差的 ρ 为 0.013 [−0.093, 0.115]。稀疏成功限制了对小效应的识别| `phase5d_error_consistency/PHASE5D_ERROR_CONSISTENCY_REPORT.md` 第 3–17 行|
|6A Diagnostic|402 道持续失败题中，A/C 在 R2 分别有 34/15 题进入 RLVR，在 R3 分别有 49/29 题进入 RLVR。R3 独立完整配对 401 题中，A/C 至少成功一次各 44/32 题，总正确次数 73/74，Avg@8 为 2.28%/2.31%| `phase6a_transition_diagnostic/main_table.csv` 第 2–5、12–16、44–53 行|
|6-Efficiency 离线分析|七轮共 46.66 小时，373.28 GPU·h。按日志重建的生成窗口占 76.27%。12 批隔离计时仅有计划，实际补测结果 unknown| `phase6_efficiency/TRAINING_EFFICIENCY_REPORT.md` 第 3–13 行、`profiling_plan.md`|

### 研究判断与取舍

- **2–3**。Full-solution OPSD 在现有实验中兼顾获取与保留。Primitive OPSD 未显示额外优势，暂不优先投入新成本提取 Primitive。
- **4A、5D**。训练前行为特征有一定离线预测价值。动态训练中的错误一致性与持续性尚未显示可靠的增量预测能力，暂不扩大这类特征搜索。
- **5A–5B**。SFT escalation 增加了部分历史 Zero 题的成功覆盖，Avg@8 优势不明确，已有能力出现明显退化。Retention KL 部分缓解退化，可能牺牲获取。Continued Full-solution OPSD 是当前重要强对照。
- **5C**。单步重放提供局部优化干扰的证据，样本小且存在复现误差。梯度冲突是否为长期遗忘的主要原因仍为 `unknown`。
- **6A Diagnostic**。SFT 升级策略可增加后续获得 Mixed 奖励的训练机会，但这些机会尚未稳定转化为更高的独立准确率。6A 研究成功后的巩固，6B 研究持续失败时的直接监督，分别做对照。

## 知识边界与测量

经验知识边界取决于模型、上下文、采样参数、生成预算和评分器。0/8 只说明本次预算内未采到成功。相似的自主成功率下仍可能出现不同的指导响应，需配对测量。

|口径|定义与用途|当前源码，相对 G|
|---|---|---|
|历史 K8|冻结 Initial 无提示采样，0/8、1–7/8、8/8 分别选取 500 Zero、1,000 Mixed、500 All-correct。用于分层和初始保留池| `../configs/protocol.json`、`phase5a_kbat/data5.py` 的 region、prepare|
|训练 G8|每轮每题用当前学生无提示生成 8 条，按本次二元奖励和已提交动作历史路由。8/8 跳过直接更新，下轮仍重新判断。1–7/8 用普通 GRPO，D2 仅在指定条件下加权。0/8 按分支决定监督| 各阶段 `routing.py` 的 action、plan、commit 和 `trainer5.py`|
|独立评估|无提示，按题和种子配对。成功数 s 对应 Avg@K = s/K、Pass@K = 1[s>0]。缺失评分保留 unknown，比较取指标所需的完整配对。训练题的独立采样与留出泛化分开解释| `phase5a_kbat/analysis5.py`、`phase5b_no_sft/compare.py`、`phase6a_guidance_credit/analysis6.py`|

早期 Omni 诊断的 K32 分层、上游 GRPO 的 G4 和当前训练 G8 不可混用。Phase 1C 的 A/B1/B2/C/U 是提示响应组，Phase 5D 表中的 C1/C2 也可能表示队列编号，均需结合表头区分训练臂。

## 可核实的分叉

混合源树检查时的 HEAD 为 `efc85d03adc4ef92e905cb0242d55456f85d209d`。实验目录在该树里未跟踪。以下原项目历史运行的源码 commit 均为 **unknown**。短哈希为接管时源文件的 SHA-256 前缀，路径适配后的文件另有私有映射。它们不能证明当年运行使用的完整源码版本。

下表的目录均相对于 G。5A、5B、6A 的入口读取本目录的 `config.yaml`，经 `run5.py` 用 torch.distributed.run 启动本目录的 `trainer5.py`。四个训练 rank 配四个生成 worker。历史正式训练的路由均使用当轮无提示 G8。组内全对跳过，混合奖励用 RLVR。R1 全错时使用 Full-solution OPSD。

|对象|目录及入口|分叉与预期方法差异|本地证据|
|---|---|---|---|
|Shared R1|phase5a_kbat，`bash launch_train.sh full`|从冻结 Initial 开始，第一轮无 SFT，供后续分叉|完整 round1.pt、适配器、完成回执和 A/B/C 的 fork.json 均存在|
|A2/A3|同上，同次 full 调用|已经接受过 OPSD 的题再次全错则升级 SFT，不加 RET|两轮完整断点和适配器存在|
|B2/B3|同上|与 A 的预期差异是 SFT 批附加 Retention KL，抽样数为 SFT 题数的一半向上取整|两轮完整断点和适配器存在|
|C2/C3|phase5b_no_sft，`bash launch_train.sh full`|相对 A 取消持续全错时的 SFT，继续完整解答 OPSD，无 RET|C 的两轮断点、适配器和完成回执存在|
|D2|phase6a_guidance_credit，`bash reproduce.sh full`|从 Shared R1 单独跑 R2，相对 C2 仅加历史门控的正确推理 token 加权|原项目 completion.json、REPORT.md 和 formal/D/fork.json|
|E2|phase6b_eaft，仓库根 tools/e2.sh|从 Shared R1 单独跑 R2，相对 A2 只替换 SFT token CE|外置 outputs 下的 completion.json、REPORT.md 和 formal/E/fork.json|
|G2|phase7a_auxiliary，仓库根 tools/g2.sh|从 Shared R1 单跑 R2，保留 C2 全部 OPSD，在 A2 历史升级条件下叠加固定弱 SFT|外置 outputs 下的 completion.json、formal/G/fork.json 和 figures/verified.json|

数字是累计轮次。Initial 使用冻结 Qwen3-4B-Instruct-2507 和经 Phase 2 指纹核验的初始 LoRA。Shared R1 只训练一次，843 题 RLVR、570 题 OPSD、587 题 SKIP、0 题 SFT。A2、B2、C2、D2、E2、G2 均从该完整状态分叉，A3、B3、C3 分别延续各自 R2 状态。训练器优先恢复本次运行的 `latest.pt`。5A 入口会在本工作树生成 shared，不能直接用于从归档分叉的新臂。

原项目 5A 的 `formal/{A,B}/fork.json`、5B 的 `formal/C/fork.json` 和 6A 的 `formal/D/fork.json` 均记录父断点 SHA-256 `e813f2d545a4337bb1d6c24461b6c9e14636da5df8cb179311e467dddcc3d38d`，更新数 250，adapter 指纹相同。2026-12-17 本机 CPU 复核了完整文件摘要、优化器步数、四个 rank 的 RNG、题目历史、池、游标和顺序。见 `phase5a_kbat/checkpoint5.py`、`trainer5.py` 及原项目 `PHASE5A_KBAT_PILOT_REPORT.md` 第 7–25 行。

|接管时的源目录|run5.py|trainer5.py|routing.py|objectives.py|
|---|---|---|---|---|
|5A|32d68cc96f|47549f293e|c031828bf0|dd90492abc|
|5B|63ff269f72|47549f293e|8d3c400911|dd90492abc|
|6A|1001d25c47|79d74609ba|4a9d1843b7|c9e349ba6f|

三份配置指纹均为 `1e4e8cd2731d`。C 的源配置链接已复制为普通文件。主线共 2,000 题，每批 8 题，每题 8 条，每轮 250 批、16,000 条回答。BF16 骨干、FP32 LoRA（rank 64、alpha 128、dropout 0），AdamW 学习率 1e-5、betas (0.9, 0.95)、梯度裁剪 1。采样温度 0.7、top-p 0.8、top-k 20、上限 4,096 tokens。按 seed 42 起逐轮洗牌，训练种子由轮次、批次和 slot 决定。详见各 `config.yaml`、`phase5a_kbat/data5.py` 的 schedule、seed 和 `phase2_learning_comparison_461/train.py` 的 setup。

GRPO 使用组内标准化奖励、clipped policy loss 和系数 0.001 的 KL。OPSD 对同一学生轨迹用完整解答上下文的冻结 Initial 做全词表 reverse KL。SFT 监督参考解答响应 token。A/B 只检查历史是否曾执行 OPSD，不要求连续全错。B 有 SFT 且保留池可用时，抽取 Initial 正确自主轨迹做 forward KL，按 SFT 题占活跃题的比例缩放。见 `phase5a_kbat/{routing,objectives,trainer5}.py`。

## 八个检查点的统一比较

以下均为百分比，来自原项目 `G/phase5b_no_sft/PHASE5B_NO_SFT_REPORT.md` 第 38–105 行及同目录 `summary.csv`。每列采用八个检查点共同完整评分的题，括号为题数。Numina 汇总使用各题前四条独立回答。Omni 为 100 题 Validation 中的 88 道完整题。

|检查点|Zero Avg@8 (497)|Zero Pass@8 (497)|Mixed Avg@4 (999)|All-correct Avg@4 (500)|Numina Avg@4 (1,997)|Omni Avg@8 (88)|
|---|---:|---:|---:|---:|---:|---:|
|Initial|1.06|6.84|50.35|98.10|50.01|45.17|
|Shared R1|3.45|13.48|56.78|96.45|53.42|46.73|
|A2|5.38|19.52|50.85|88.60|48.89|44.60|
|A3|5.61|20.32|52.25|90.70|50.35|42.19|
|B2|4.38|15.90|53.43|94.90|51.65|46.16|
|B3|4.48|14.29|56.28|95.40|53.13|44.32|
|C2|5.43|16.70|56.33|95.20|53.48|46.88|
|C3|5.96|17.10|57.86|95.35|54.37|46.59|

同轮 A−C 只改变持续失败时的 SFT 升级，B−A 只增加 RET。B−C 同时改变两项。以下为 Avg 差值（pp，百分点）和按题配对的 95% bootstrap 区间，采用 5B 统一报告第 3–13、184–217 行和 `paired_bootstrap.csv`。

|比较|Zero Avg@8|All-correct Avg@4|Omni Avg@8|
|---|---:|---:|---:|
|A3−C3|−0.35 [−1.71, +0.96]|−4.65 [−6.45, −2.90]|−4.40 [−7.53, −1.56]|
|B3−A3|−1.13 [−2.11, −0.15]|+4.70 [+3.20, +6.25]|+2.13 [−0.71, +4.97]|

单训练种子，区间只反映题目抽样不确定性。相同起点、题序和种子仍可能产生不同回答，第 251 批 A/B/C 的全错题数分别为 2/3/4。比较涵盖后续路由反馈，不能识别单题监督的因果效应。新实验需按实际配对重算分母，不直接相减不同报告的均值。

## Phase 6A · D2 · Guidance-weighted GRPO

目标是改善曾接受 OPSD 后进入 Mixed 的问题的巩固和重复自主成功。唯一主对照为 C2，C3 多一轮训练。D2 虽复用三轮配置，`phase6a_guidance_credit/trainer5.py` 限定累计批次 251–500，仅执行 R2。

`protocol.py` 校验完整 Shared R1 和训练动作。清单只按 R1 实际 OPSD 且训练 0/8 固定。C2 资料只用于既有对照核验和配对分析。`credit.py` 用冻结 Initial 的两种上下文对同一段采样 token 计分。只有清单题本轮混合组中的正确回答才可加权。推理段的权重先按正 logp 差截断至 1 nat 后加 1，再在有效位置内归一化。答案段保持原权重，边界不可靠时回退。仅乘 clipped policy loss，KL 独立。CPU 数值测试显式加载 C 的 objectives.py 作比较，训练器仍导入自己的 objectives.py。

`launch_eval.sh` 启动独立的 evaluation5.py 及评分进程。历史 Zero 和 Omni Validation 用 K8，Mixed 和 All-correct 用 K4。D2 主清单另按原协议补齐非 Zero 的四条。实际代码按题和种子验证。主清单 570 题，P/R 是离线分层。外置资源还包括历史 C2、Phase 5D 和诊断的逐题证据。没有重新划分题目或新建数据集。

主终点是 570 题清单上 D2−C2 的配对 Avg@8。历史 Zero 447 题，历史 Mixed 123 题，后者每臂补四条。P 组 402 题同时满足历史 Zero、fresh Initial 和 R1 独立评估均 0/8，R 为其余 168 题。C2 中进入 Mixed 的两组分别有 15、84 题。99/570 仅是 C2 的历史机会数。D2 实际触发 110 题，其中 106 题产生非恒定加权。分组定义见原项目 `reporting/STRATA_CHECK.md` 第 5–21 行。

工程筛选要求同时满足主 Avg@8 差 ≥ +1 pp、重复成功差 ≥ 0 pp、Omni Avg@8 和 All-correct Avg@4 差各 ≥ −1 pp。重复成功取逐题 s(s−1)/56 的均值。按题配对 bootstrap 10,000 次，seed 42。达标后建议独立验证，可在相同门控、同一回答内打乱权重位置。未达标时按原规则不建议追加该臂训练。本次未达标。见 `protocol.py` 第 51–56 行、`analysis6.py` 第 104–125 行。

## Phase 6B · E2 · Entropy-Adaptive Fine-Tuning

**已完成。** EAFT 能否缓解已有能力退化，同时保留持续失败问题上的知识获取能力？参考 [Entropy-Adaptive Fine-Tuning: Resolving Confident Conflicts to Mitigate Forgetting](https://arxiv.org/abs/2601.02151)。KBAT 上的正式结果见下方联合分析。

|设计项|约定|
|---|---|
|父状态与预算|完整 Shared R1，使用与 A2 相同的冻结清单、R2 题序、历史状态和训练设置。完整访问 2,000 题一次，累计批次 251–500，止于 R2|
|主对照|Phase 5A A2。**唯一预期改变是将普通 SFT token CE 替换为 EAFT entropy-weighted CE**。保留 A2 的参考解答、掩码、其他目标和评分口径|
|逐题动作|无 OPSD 历史的首次 Zero 用 Full-solution OPSD，有 OPSD 历史且再次 Zero 才用 EAFT。Mixed 用普通 GRPO，8/8 跳过。无 Retention KL，不组合 Guidance-weighted GRPO|
|辅助对照|C2 检视相对持续 OPSD 的权衡，B2 检视相对 SFT + RET 的权衡。两者均不能单独隔离 EAFT 的效果|
|预算与终点|保留父配置 epochs=3 和原配置摘要，子配置单列 E2。4 个训练 rank、4 个生成 worker，每批 8 题 × G8，共 16,000 条新回答。全跳过批也计批次，单独记录实际 optimizer 更新。无 R3|
|实现|见 `G/phase6b_eaft/{config.yaml,eaft.py,train_e2.py}`。直接调用 5A 的 routing.plan(A)、trainer5.examples、非 SFT 的 objectives.backward 和 SUM 梯度聚合。每批由学生裸题新采样决定动作，内部 SFT 标签在 E2 表示 EAFT。保留池和游标随状态恢复，RET 采样为空|

### 直接监督的数值定义

依据[论文公式 (2)–(3)](https://arxiv.org/html/2601.02151v1)、[作者代码](https://github.com/PRIS-CV/EAFT)及 [LLaMA-Factory 的 _eaft_cross_entropy](https://github.com/hiyouga/LlamaFactory/blob/main/src/llamafactory/train/trainer_utils.py#L723-L746)。使用同一可训练学生以裸题和原金标前缀作 teacher forcing。5A 的 `objectives.hidden` 已从 prompt 最后一位开始取预测，保留 `settings.encoded` 的原解答、EOS 和换行，不再移位。每 128 个有效位置一块，原始 logits 转 FP32，top-20 内重新 softmax，以自然对数计算熵，权重为停梯度的 H/3，指数 1。完整词表 CE 含 top-20 外的目标。每题累加加权 CE，除以该题全部有效示范 token 数。外层仍按 A2 活跃题数归一化并联合更新。

每题保存有效长度、普通与加权 CE、均值、极值和 [0,1] 十等分权重直方图。汇总路由计数与按 token 加权的分布。权重同时改变监督位置的相对贡献与总强度，无法单独归因。触发率和权重仅作机制描述，不能据此认定模型具有错误知识。

### 预先固定的独立评估与判读

- 复用 5A evaluation5 的顺序、解码、原始提示及评分，历史 Zero 500 题 K8（2042–2049），Mixed 1,000 题和 All-correct 500 题 K4（32000–32003），Omni Validation 100 题 K8（31000–31007），共 10,800 条。Numina 为训练题独立评估，用 Math-Verify 0.8.0。Omni 为外部验证，固定 0.9.0。禁止访问确认集或补采 D2 的额外种子。
- 两项并列主指标为 E2−A2 的历史 All-correct Avg@4 保留差、P 组 Avg@8 平均获取差。P 组在分叉前冻结，要求历史 Zero、fresh Initial 独立 0/8、R1 训练 0/8 且实际 OPSD、R1 独立 0/8。由父历史与 5A independent_question_metrics.csv 重建，须与 6A strata_manifest.csv 的 402 个 ID 完全相同。不按 R2 实际动作二次筛选，不使用 D2 成绩。
- 辅助报告 P 组 Pass@8、至少两次正确比例、s(s−1)/56（s 为 8 次中正确数），全部 Zero Avg@8 和 Pass@8、Mixed Avg@4、Omni Validation Avg@8。按相同方法另列 E2−R1、E2−C2、E2−B2。分别检查能否达到 C2 的保留点估计和 A2 的 P 组覆盖点估计。
- 每项只使用该对照双方同题同种子且评分完整的配对。保留未知评分及原因，报告排除、分母、双方均值及百分点差。按题配对 bootstrap 10,000 次，seed 42，给出差值的 2.5% 和 97.5% 分位数。单训练种子的区间不含重训不确定性。
- 两主指标点估计都不降且至少一项上升为值得进一步验证，方向相反记录取舍，两项均不升为未见共同改善。区间含零标为方向不确定。分列平均获取、覆盖、保留与泛化，不宣称等效、非劣或必然遗忘。没有 R3，无法观察 EAFT 后下一轮是否转入 RLVR。

### 验收与证据

本机 run_id 为 `e2-eaft-r2-20261217`。代码 SHA、父 SHA、数据版本和 CPU 环境以外置 `run.json` 为准。`outputs/protocol.json` 保存可执行配置、A2 差异、父指纹、输入摘要、P 清单、模块来源、评估设计及 CPU 日志摘要。见 [E2 工作树和接续](recovery.md#e2-工作树和接续)。训练代码为 `f5c7dbc5ed5ba9a304d5d867fa5bdbd501995a21`。实际环境为 Python 3.12.9、torch 2.6.0、vLLM 0.8.4 和 8 张 RTX 6000 Ada。训练 51.147 GPU·h，含测试和评估为 56.430 GPU·h。

`test_cpu.py` 用独立双精度参考和解析梯度验证停梯度、掩码、分块、不同长度和位移。强制 w=1 时检查混合目标、各分片及总梯度、一次 AdamW 更新，容差 atol=2e-6、rtol=2e-5。覆盖 256 种 G8 向量与 4 种历史、无直接监督、全跳过、恢复和配对统计。两套评分器保留原检查，Numina 合成例外仅有 `wrong_alternatives_unboxed`。这些验收不证明真实多卡可用或方法有效。

## Phase 6A–6B 联合分析

**正式结果。** 两次分叉的 fork.json 和冻结协议记录相同的完整 Shared R1 摘要，见上方分叉说明。两臂各 250 批、250 次更新和 16,000 条自主回答，止于累计第 500 批。D2 训练 7.03 小时（56.26 GPU·h），E2 训练 6.39 小时。D2 首次 GPU 冒烟因设备可用性检查退出，随后通过。正式评估均完成。D2 在原项目运行，代码 Git SHA 为 unknown，见 `G/phase6a_guidance_credit/{frozen_code.json,protocol.json,costs.csv,completion.json,REPORT.md}`。E2 见 `$KBAT_RUNS/e2-eaft-r2-20261217/outputs/{protocol.json,training.json,paired.json,completion.json,REPORT.md}`。

- D2−C2 的 570 题 Avg@8 为 −0.417 pp [−1.469, +0.680]，双中概率为 −0.439 pp [−1.397, +0.520]。123 道历史 Mixed 已按协议两臂各补 492 条，主清单完整。P、R 实际非均匀覆盖分别为 16/402、90/168。两组 Avg 收益之差 +2.68 pp [−0.29, +5.71]，未证实分组收益不同。
- E2−A2 的 All-correct Avg@4 为 +5.20 pp [+3.55, +6.90]，P Avg@8 为 −0.8125 pp [−1.50, −0.156]，P Pass@8 为 −4.00 pp [−7.25, −0.75]。E2−C2 的 All-correct 为 −1.40 pp [−2.70, −0.15]。与 B2 相比，E2 的 Mixed 更好，其他指标方向不一。六组指定对照的 Omni Avg 差区间均含零。

**共同完整题的独立评估（%）。** 历史 Zero 498 题、P 400 题、Mixed 1,000 题、All-correct 500 题。Numina 为训练题前四抽 1,998 题，Omni 为外部验证 88 题。A2 两题缺评且均在 P，Omni 12 题参考不可评分，未知不记错。最大有效配对集见正式结果和联合分析附表。

|模型|Zero Avg@8|Zero Pass@8|P Avg@8|P Pass@8|Mixed Avg@4|All-correct Avg@4|Numina Avg@4|Omni Avg@8|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Initial | 1.054 | 6.827 | 0.000 | 0.000 | 50.375 | 98.100 | 50.025 | 45.170 |
| R1 | 3.439 | 13.454 | 0.000 | 0.000 | 56.825 | 96.450 | 53.441 | 46.733 |
| A2 | 5.371 | 19.478 | 1.844 | 9.250 | 50.875 | 88.600 | 48.899 | 44.602 |
| B2 | 4.367 | 15.863 | 1.375 | 6.250 | 53.475 | 94.900 | 51.677 | 46.165 |
| C2 | 5.422 | 16.667 | 1.500 | 6.500 | 56.325 | 95.200 | 53.478 | 46.875 |
| D2 | 5.572 | 15.462 | 1.875 | 6.750 | 56.475 | 94.350 | 53.228 | 46.449 |
| E2 | 4.945 | 14.458 | 1.031 | 5.250 | 55.625 | 93.800 | 52.528 | 46.023 |

**研究判断。** D2 的权重有数值区分，覆盖稀疏无法单独解释负结果。E2 直接监督 456 题，248,558 个有效 token，63.75% 权重低于 0.1。同一学生前向上，按活跃题分母累计的加权 CE 只占普通 CE 的 40.25%。没有同位置熵和目标概率的联合记录，不能确认高置信错误。现有 Relation 分组能描述成功难度，增量决策价值仍待验证。按题配对区间只覆盖单训练种子下的题间变异。

**待验证建议。** 优先考虑一个从完整 Shared R1 跑单轮 R2 的均匀减权对照。仅将 A2 直接监督 CE 乘 0.4025，主比 E2 的 P Avg@8 和 All-correct Avg@4。该系数按历史损失量级校准，不能保证实际梯度匹配。尚未冻结或启动。

**证据。** `$KBAT_RUNS/phase6ab-joint-20261218/` 下的 `PHASE6AB_JOINT_ANALYSIS_REPORT.md`、`EXECUTIVE_SUMMARY.md`、`paired_comparisons.csv`、`transition_analysis.csv` 及机制表。[归档中的CPU 复现脚本](HISTORICAL_INDEX.md)（`experiments/numina15_boundary_r2/guidance_learning_pilot/phase6ab_joint/reproduce.sh`） 默认写新目录，只读历史缓存。

## Phase 6B · EAFT 机制诊断（探索性）

2026-12-18，基于现有 E2 逐题日志与冻结的 A2、C2、R1 独立评估做 CPU 分析。没有新训练或评分。原 6B 判读不变。

- **权重与损失。** 在同一 E2 前向的 456 题上，按题平均的普通 CE、题均权乘普通 CE、实际 EAFT 分别为 0.7336、0.1525、0.2957。题内协方差均值 +0.1432 [0.1334, 0.1521]，454 题为正。按活跃题分母计算，逐题均匀代理与 EAFT 分别保留普通 CE 的 20.74% 和 40.25%。两者匹配每题权重总量，不能据此推断梯度或实际训练效果。十档直方图无法精确还原 token 权重标准差及低于 0.01、0.05 的比例。
- **获取。** P 组 400 道三臂完整题里，30 题 A2 成功而 E2 未成功，23 题 C2 也未成功。其中 A2 实际 SFT 17 题，两臂均直接监督 15 题，这 15 题有 14 题 A2 只成功一次。限定 E2 接受 EAFT 且 A2/E2 完整的 377 道 P 题，A2 独有与 E2 独有组题均权差 −0.0063 [−0.0810, +0.0628]。分组取决于训练后行为，不能因果归因或由 K8 未成功认定知识缺失。
- **保留。** 同题同种子的 A2→E2 直接配对中，All-correct 净增 104 次正确，可解析错误、不可解析路径分别净增 49、55 次。Mixed 净增 190 次，分别为 141、49 次。两域全对比例提升 13.0、7.2 pp，截断均未减少。错误状态之间也会转移，以上分项与分别对 R1 作差的口径不同。
- **建议，未实现或启动。** 本次优先建议逐题动态均权 SFT 作为唯一候选对照。沿用 A2 路由与完整 Shared R1 单轮 R2，在当前学生金标前缀上求整题停梯度均权，移除题内位置差异，主比 E2 的 P Avg@8 和 All-correct Avg@4。上节 0.4025 常数方案匹配的是历史损失量级，回答不同问题，暂不并行开展。
- **证据。** `$KBAT_RUNS/phase6b-mechanism-20261218/` 下 `REPORT.md`、`eaft_weights.csv`、`joint_routes.csv`、`feature_contrasts.csv`、`forgetting.csv`。区间以题为单位重抽 10,000 次，seed 42，互斥组内分别抽题。[归档中的离线复现入口](HISTORICAL_INDEX.md)（`experiments/numina15_boundary_r2/guidance_learning_pilot/phase6b_mechanism/reproduce.sh`）。

## Phase 6C · F2 · Finetuning with Sampling

**PROPOSED，联合分析建议暂缓。** 研究改变监督推理轨迹与学生分布的匹配程度，能否改善获取与保留的权衡。参考 [Finetuning with Sampling: SFT Learns Better Than You Think](https://arxiv.org/abs/2610.02140)。目前仅记录研究方向，具体父断点、主对照、采样方案、预算和终点待定。

## Phase 7A · G2 · Auxiliary SFT with Continued OPSD

**问题与定位。** Does auxiliary supervised learning improve capability acquisition beyond continued on-policy self-distillation without substantially compromising retention? A2 的 SFT 和 E2 的 EAFT 均替换持续 Zero 的 OPSD。G2 保留 C2 的完整 OPSD，检验额外弱监督的增量价值，作为未来自适应方法的固定权重对照。没有严格复现 RSTG 的主张。本节取代此前均权对照的优先级，最终方法仍待决定。

**校准。** 独立运行 `g2-cal-r1-20261218`，提交 `89cb90703f26f0a6da1f256281826e7978c0fab8`。从 Shared R1 训练中实际 0/8 且执行 OPSD 的 570 题中，按冻结 R2 顺序取前 64。复用 C2 首批同适配器、同种子的 3 题，余下 61 题用单卡、原种子与采样配置合并请求，生成 488 条。只在当前仍全错的题上计算同一冻结学生、裁剪前的 FP32 LoRA 梯度。按原批号单独平均符合条件题的向量，不含同批其他任务。批范数比中位数 r 用于计算 0.1/r。10% 是工程启发式，不保证全批梯度比、实际参数位移或能力收益。

**校准结果与判断。** 55 题仍全错，24 个有效批，单卡 RTX 6000 Ada 生成加测量 0.421 GPU 小时，0 次参数更新。r=6.70868，批 bootstrap 95% 区间 [4.63442, 9.99761]，固定 **λ=0.014906067461295556**。批贡献中位 10%，P10–P90 为 3.78%–18.50%，最大 57.72%。区间上界超过下界两倍，触发复核。单题最小 OPSD 范数 2.33e−5，导致其题级比值达 27.1 万，所在批聚合比值为 10.13。各批分母均 ≥0.252。逐批留一 r 为 6.585–6.832，前后半段中位分别 6.998、6.267，去掉小分母题所在批和最大比值批后 r=6.267。主估计不排除它们。基于这些检查保留原候选，作为固定弱监督对照。不能保证每题贡献微弱。

**训练协议。** 从完整 Shared R1 `e813f2d545a4337bb1d6c24461b6c9e14636da5df8cb179311e467dddcc3d38d` 恢复 LoRA、AdamW、4 rank RNG、顺序、题史、池与游标。父配置保留，单列 G2 差异。NuminaMath-1.5 数据版本 `1b05109f9e5c1ad06c0663519502416c30b300f8`。仅 R2，累计 251–500，250 批 × 8 题 × G8，共 16,000 条自主回答。沿用 C2 的 Qwen3-4B-Instruct-2507、bf16、LoRA r64/α128、7 个投影、dropout 0、固定学习率 1e-5、AdamW、裁剪 1、4 训练 rank 和 4 生成 worker。采样温度 0.7、top-p 0.8、top-k 20、上限 4096，顺序、模板和每槽种子沿用 C2。

- 8/8 跳过，1–7/8 普通 GRPO，0/8 全部做 OPSD。唯一变化为 A2 原历史条件成立时，即本次 0/8 且此前执行过 OPSD，额外加入一份普通 SFT。无 RET、EAFT、credit、调度或额外 rollout，评估分组不参与路由。
- `phase7a_auxiliary/g2.py` 调用 5B 的 C 路由、5A 的历史动作判断和原始目标。5A 与 5B 的 `objectives.py` 相同。OPSD 在学生自主前缀上算完整词表 KL(裸题学生‖带完整参考解答的冻结 Initial)，未变温。逐轨迹有效 token 平均，再均分 8 条。SFT 用裸题、金标前缀、原始参考解答加 EOS 和换行，完整词表 CE。逐题各加 λ × CE，所有项只除一次全局活跃题数，分卡梯度 SUM 后统一裁剪、单次更新。全跳过只推进批次。按批记录路由、各题损失与长度、分母、峰值、全局范数、裁剪和更新，沿用原诊断频率。
- 历史 R2 目标触发批内均值的 P10/中位/P90 为 C2 OPSD 0.07265/0.13933/0.28633（234 批），A2 SFT 0.25907/0.61550/1.16952（218 批）。A2 仅 1 批同时有两个目标的范数，涉及不同题，无法作为同题配对校准。历史损失仅作量级参照。

**独立评估预注册。** 主比 G2−C2，另比 A2、E2、Shared R1。只生成 G2，复用 E2 的种子、顺序、采样和两套评分器。历史 Zero 500×8、Mixed 1,000×4、All-correct 500×4、Omni Validation 100×8，共 10,800 条。Numina 为训练题独立评估，Math-Verify 0.8.0。外部验证固定 0.9.0。未知保留，逐指标按共同完整题配对，报告排除原因、实际分母和差值。按题 bootstrap 10,000 次，seed 42，95% 百分位区间只覆盖单次训练下的题间变异。

- 双主指标为分叉前冻结 P 组 402 题 Avg@8、历史 All-correct Avg@4。另报 P Pass@8、至少两次、s(s−1)/56，Zero Avg/Pass@8、Mixed Avg@4、All-correct 四次皆对、Numina 前四次 Avg@4、Omni Avg/Pass@8、Omni High Avg@8，以及解析率、截断率和输出长度。
- 工程筛选要求相对 C2 的 P Avg@8 至少 +0.30 pp、P Pass@8 至少 +1.00 pp，All-correct、Mixed 和 Omni 各自均值至多降 1.00 pp，五项同时满足。独立于显著性判断，无等效性或非劣性主张。
- 探索性分层用 Phase 1C `expanded_characterization/recoverability_groups.csv`。P 内 Relation 0/8、1–7/8、8/8、缺失分别 325、39、6、32 题。A（C0 成功）0，B1 39，B2 6，C 325，U 32。分层四项获取指标同时给四臂共同完整和逐对完整结果。核心差为 0/8 组的 G2−C2 减 1–8/8 组的 G2−C2，两组独立按题重采样。另列 C 对 B1+B2。不得事后按实际触发筛主队列或解释为单题监督因果效应。

**证据与入口。** 校准运行下 `calibration/` 保存 selection.json、逐题和批次记录、questions.csv、batches.csv、coefficients.csv、summary.json 和 REPORT.md。可在开发仓库加载本机配置后用 `"$KBAT_PYTHON" experiments/numina15_boundary_r2/guidance_learning_pilot/phase7a_auxiliary/summary.py "$KBAT_RUNS/g2-cal-r1-20261218/calibration"` 重算汇总，无需模型。正式运行使用独立目录 `g2-aux-opsd-r2-20261218`。提交与环境见 run.json，协议与验收见 outputs/protocol.json、cpu.log 和 smoke.json。具体启动和停止命令见 [G2 恢复说明](recovery.md#g2-工作树和恢复)。本轮正式授权已执行完毕。

**工程验收（2026-12-18，多伦多时间）。** 正式候选代码为 `990e8cfe0ff54a47661003cef75a1fc3672c6eb9`，协议 SHA-256 为 `3fa2b9313be5002b5839ca8e25f0dbc1d112e9b231c54f007c8d857455beeebd`。独立工作树通过完整 CPU 验收，含 9 组 G2 回归，两套 grader 校验通过，保留已知 wrong_alternatives_unboxed 例外。Python 3.12.9、PyTorch 2.6.0、PEFT 0.15.2、vLLM 0.8.4。四张 RTX 6000 Ada（0–3）临时回放 A2 第 251 批，2 题触发辅助监督，联合损失 0.132468，裁剪前全局梯度范数 1.08685，峰值分配 12.23 GiB。秩间父指纹与更新后指纹各自一致，临时断点重载成功。44.12 秒，0.049 GPU 小时。冒烟目录已清理。此处只记录正式启动前的验收。此记录仅补充验收结果，不改变已冻结的工作树。

### G2 正式结果（2026-12-18，多伦多时间）

**完成与核验。** 运行 `g2-aux-opsd-r2-20261218` 沿用上述冻结提交、父状态和 λ。主服务 12:43 启动，19:41 完成训练核验，20:50 完成评分、分析和图表校验，两项服务均已退出。4 个训练 rank 和 4 个生成 worker 使用 RTX 6000 Ada。250 批全部更新，累计 500，16,000 条训练回答。474 题 OPSD + SFT，88 题单独 OPSD，836 题 GRPO，602 题跳过。227 批触发辅助损失，259,523 个示范 token，13 批触发梯度裁剪。训练约 6.95 小时，55.60 GPU·h。总计 62.10 GPU·h，含冒烟，不含独立校准。Numina 生成后，Omni 因设备利用率等待。按用户指令，仅本次 Omni 用显存准入，保留安全余量。首次接续因模块路径检查在生成前退出，修正外部启动脚本后续跑，无重复训练。评分和评估协议未改。共 10,800 个独立评分记录，Omni 12 道参考不可评分，96 条未知，取其余 88 题。与 A2 配对时另有 2 道 P 题评分不完整。未知均未作错答。

**冻结工程筛选未通过（2/5）。** 下表为逐指标完整配对。差值与按题 bootstrap 95% 区间用百分点，工程门槛仅比较点估计。

|指标|配对题|C2 %|G2 %|G2−C2 [95% CI]|门槛|
|---|---:|---:|---:|---|---|
|P Avg@8（主）|402|1.493|2.394|+0.902 [+0.062, +1.866]|通过|
|P Pass@8|402|6.468|8.209|+1.741 [−0.995, +4.478]|通过|
|All-correct Avg@4（主）|500|95.200|93.950|−1.250 [−2.500, 0.000]|未过|
|Mixed Avg@4|1,000|56.325|54.675|−1.650 [−3.350, +0.050]|未过|
|Omni Validation Avg@8|88|46.875|44.886|−1.989 [−4.688, +0.568]|未过|

- P 组至少两次成功由 7 题增至 14 题，差 +1.741 pp [0, +3.483]，双中概率差 +0.471 pp [−0.169, +1.235]。全部 Zero Avg@8 +0.225 pp，Pass@8 −0.200 pp，两项区间均含零。Numina 前四抽 Avg@4 由 53.425% 降至 52.150%，差 −1.275 pp [−2.200, −0.350]。Omni Pass@8 +2.273 pp [−3.409, +9.091]，不足以确认泛化改善。
- 相对 A2，G2 保留 +5.35 pp、Mixed +3.80 pp，两项区间均高于零。P 组共同 400 题 Avg@8 +0.531 pp、Pass@8 −1.250 pp，两项区间均含零。相对 E2，P Avg@8 +1.368 pp [+0.435, +2.457]，保留 +0.15 pp [−1.40, +1.70]。相对 R1，历史 All-correct −2.50 pp、Mixed −2.15 pp。单次训练的区间不含重训波动。
- **预设探索分层。** Relation 0/8、1–8/8、缺失三组的正确回答数分别变化 +25、−1、+5。前两组 Avg@8 增益之差 +1.239 pp [−1.808, +4.355]，Pass@8 增益之差 +2.462 pp [−12.859, +18.017]。四项交互区间均含零，暂不能用 Relation 证明差异化路由有益。

**追加探索（未预注册）。** P 内仅 G2 成功 20 题，仅 C2 成功 13 题，共同成功 13 题，均未成功 356 题。三道新增成功题合计贡献 20 次正确，其中一题在 G2 训练时已 8/8 跳过。P 总计净增 29 次正确、7 道覆盖，其余 98 道 Zero 净减 20 次正确、8 道覆盖。这 98 题并非原 R 组。P 与其余 Zero 的 Avg@8 增益差 +3.453 pp [+0.525, +6.449]，存在事后选择和多重比较风险。P 的前四抽两臂均正确 34 次，后四抽由 14 增至 43。冻结 K8 判读保持不变。

- 统一前四抽，Numina 净少 102 次正确，其中 97 次来自分叉前未做 OPSD 的 1,430 题，差 −1.696 pp [−2.885, −0.472]。该组无辅助 SFT 资格。按相同题和采样序号配对，正确与不可解析之间的净转移贡献 −60 次，正确与可解析错误之间贡献 −42 次。截断率上升 2.50 pp，可解析率下降 2.588 pp。截断和解析失败有重叠。配对分解仅描述输出变化，不能确定遗忘原因。
- **判断。** 保留 C2 作为综合表现的主对照，G2 作为固定弱监督对照。优先检查输出结束、答案可提取性和跨题影响，暂不据此选择 Relation 门控或更高系数。未启动后续实验。

**复核入口。** 本次运行 `outputs/` 下的 `training.json`、`questions.json`、`results.csv`、`relation.csv`、`delta.csv`、`REPORT.md`、`completion.json` 和 `figures/verified.json`。独立 CPU 复核在 `$KBAT_RUNS/g2-review-20261218/`，加载本机路径配置后运行 `"$KBAT_PYTHON" -IB "$KBAT_RUNS/g2-review-20261218/review.py" "$KBAT_RUNS/g2-aux-opsd-r2-20261218/outputs"`。使用缓存评分，输出逐组配对、五臂共同分母、转移、分层与种子敏感性表。正式回执和训练工作树不变。

## Phase 7B · Truncation Recovery Diagnostic

**COMPLETED · 2026-12-18。** 运行 `phase7b-truncation-recovery-20261218` 从 7A 研究记录 `6e8e48a` 分支。只改变 C2、G2 既有独立评估的回答上限，4,096 → 8,192。C2 主对照为 Continued Full-solution OPSD，G2 在其上加固定辅助 SFT。两臂 round2.pt 的 SHA-256 分别为 `cb6c20cab91373c65661f160c1e55b8c5fad106fdf4281d02f1bc67198011db0`、`d45f034fe7353ae441b37d25fb3546a0af6559b5a67d80cbb45ddfade0a19e59`，与各自 adapter 逐张量核对。沿用 G2 冻结协议 `3fa2b9313be5002b5839ca8e25f0dbc1d112e9b231c54f007c8d857455beeebd` 和两套历史评分器。无训练、补样或重新生成原回答。

- 原始提示按冻结 tokenizer 无损还原，拼接原回答 ID，不加消息或指导。vLLM 0.8.4 在 EOS 和上限同时触发时先报 length。C2 两条、G2 三条末位 EOS 继承原回答及评分。其余真实截断 C2 3,437 条、G2 3,787 条全部续写，双方共同截断 2,432 对。等题号、等回答索引用相同预定续写种子。不能视为单次 8,192 生成的逐位复现。
- 推理 `8ed01f7`、评分 `dd0c278`、主分析 `ecec812`、校验与补充分解 `a91e1c2`。8 张 RTX 6000 Ada，torch 2.6.0、Transformers 5.13.0、bf16。冒烟 8 条直接复用，78 分片共新增 13,407,474 个 token，进程计时 10.45 GPU 小时。首次设备 UUID 不兼容在生成前失败，改用 PCI 顺序数字卡号。推理 22:52、评分 22:53 结束。校验脚本显式读取 Omni 布尔评分后通过，原评分和主表未变。
- Numina 训练题只取前四抽汇总，分层 Zero K8、Mixed 和 All-correct K4。Omni 仅 Validation，原 12 道参考未知。8,192 时 C2 和 G2 各有 84、91 条 Numina 评分超时，全部再次触顶，174 条存在大段重复。未知不作错答。以下每行取四条件同题全 K 完整评分，故原预算列不同于 7A 全队列。Δ 为 G2−C2，恢复量为 Δ8192−Δ4096，单位 pp。按题配对 bootstrap 10,000 次，seed 42。

|指标|N|Δ4096|Δ8192 [95% CI]|恢复量 [95% CI]|
|---|---:|---:|---:|---:|
|P Avg@8|366/402|+1.059|+1.298 [+0.307, +2.425]|+0.239 [−0.239, +0.717]|
|All-correct Avg@4|473/500|−1.321|−1.163 [−2.378, −0.053]|+0.159 [−0.634, +0.951]|
|Mixed Avg@4|940/1,000|−1.569|−0.372 [−1.968, +1.250]|+1.197 [+0.053, +2.367]|
|Numina Avg@4|1,889/2,000|−1.244|−0.463 [−1.376, +0.450]|+0.781 [+0.119, +1.443]|
|Omni Avg@8|88/100|−1.989|−2.131 [−4.972, +0.568]|−0.142 [−2.273, +1.989]|

**观察。** 共同题上 Numina 净差 −94 → −35 次，收回 59/94（62.8%），其中 45 次来自 Mixed。原始 2,000 题上，C2 对而 G2 截断错的 456 条中 G2 恢复 201 条，反向 374 条中 C2 恢复 166 条。原先正确后转错的情况也存在。全部续写中 C2、G2 再次触顶率为 25.84%、35.09%，其中 84.35%、89.24% 的最后 1,024 个 token 含至少三份互不重叠的同一 128-token 片段。P 至少两次成功率仍高 +3.005 pp，Pass@8 差 +2.732 pp 的区间跨零。

**探索性敏感性与机制。** 全 2,000 题若允许未知取任意二元结果，Numina 恢复量界限为 [−0.063, +1.663] pp，不能把 62.8% 外推为确定比例。完整配对的正确数按终止方式分解，正确且自然结束的 G2−C2 从 −110 到 −132，正确但触顶从 +16 到 +97。8,192 下 G2 触顶判对的 207 条中 198 条命中严格尾部重复，C2 为 99/110。两项都用全部配对回答为分母，保留冻结评分。总分回升没有伴随正常完成方面的相对改善。

**研究判断。** 支持训练题中部分预算敏感性，P 平均优势与 All-correct 损失并存。P 优势是否扩大、外部泛化变化及具体监督干扰机制仍不确定。单种子、单次条件续写不支持完全保留或永久遗忘的判断。保留 C2 主对照，后续可分开考察终止效率和跨题监督干扰，未启动其他实验。

**证据。** 外置运行的 `results/REPORT.md`、`EXECUTIVE_SUMMARY.md`、`overall_performance.csv`、`paired_comparisons.csv`、`transitions_original_cohort.csv`、`paired_flows.csv`、`correct_by_termination.csv`、`termination_bootstrap.csv`、`missing_bounds.csv`、`budget_curves.csv`、`figures/` 和 `verified.json`。代码见 `phase7b_truncation/`，入口和身份回执见 [恢复说明](recovery.md#phase-7b-固定前缀续写诊断)。

## Phase 7 · Proposed Method

等待 6A–6C 的实际证据，再围绕暴露的局限形成统一技术动机。以下均为**待验证假设**。

- 高置信度预测可能同时包含应保护的已有能力和需纠正的错误认知。
- 外部数学指导带来的条件概率变化可能提供额外的知识需求信息。
- 同时考虑直接知识获取、自主能力巩固和已有能力保留，可能改善监督分配。

最终算法尚未确定，不默认组合已有方法。

## 恢复与限制

仅在独立工作树根已按 README 配置后，进入表中对应目录。表内 full 均会执行 GPU 工作，必须另有授权。A/B 是同一入口中的两个分支，不能用它只跑某个分支。C 的 full 包括 C3。原有 `latest.pt` 恢复逻辑只在对应运行目录内生效。不得在旧工作目录覆盖运行。

- 5A 准备需原始训练清单、Phase 1C 的 C0、Phase 2 和 Phase 4B 的 Initial 缓存。先准备 logs、cache 和 engineering 目录，原入口依赖 `python -B data5.py` 及 `python -B tests/test_kbat.py >logs/unit-tests.log 2>&1` 的成功记录。保留工程门禁和原始资源核验。
- 5B/6A 恢复依赖显式指定的 Shared R1、5A 的 freeze、缓存、历史批次和 Phase 2 的 smoke_verified 记录。C2 控制模型路径指向历史只读资源，C 数值对照的 Python 实现只从新仓库加载。D2 恢复工具已按运行工作树隔离，见 [恢复说明](recovery.md)。既有服务未迁移或接管。C 的 compare.py 直接读取 R1_INPUTS 下已核验的 cache/order.json，原目录中的同名软链接指向该文件。
- 早期入口包括 Phase 2 的 `launch_train.sh`、Phase 3 的 `run_training.sh`、Phase 4B 的 `prepare.py` 和 `train4b.py`、上一级 `scripts/train.sh`。前两者保留自己的 sampler 和 settings。旧路径哈希、历史输入布局、Hydra 展开结果、CURE 补丁与训练命令需单独核验，不应直接运行。Phase 4B 发现旧命令引用外部 Python 文件时拒绝执行。
- Phase 1 的两个同内容模板核对为 `5392946815`，副本按已有文件名读取。没有调用教师。历史独立推理面板依赖结果目录里的动态 Python 模块，未迁移该面板、确认集或一键旧研究调度器。5A SFT 审计、5D 的旧文本报告及部分旧图表因嵌入结论而缺失。相应脚本在缺失的报告阶段明确停止。历史诊断有的需要旧目录布局或专用回执，只能作为开发参考。
- 所有历史报告函数均须重新核对文字和数据的对应关系。接管快照仍含旧报告模板里的固定汇总叙述，尤其是 Phase 4A。这些历史文字获准留在本人私有科研仓库。不得据此推断新实验结果或将其公开。
