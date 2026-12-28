# P0 · Native-Minimal 与 Router B/1

范围是 1,024 题单轮协议。以下路径按各自提交解析，工作树源码前缀为 `src/kbat/`，历史项目根含 `protocol.json`、`reward_pin.json`、`train_score.py`、`nm_worker.py` 和 worktree。历史 K8 层、512 的 B 臂、Phase 1 候选 A/C 不参与此决策。

## 身份核验

| 生产来源 | 判分证据 | 路由及执行 |
|---|---|---|
| Qwen 790bdd8 | 3 组 plan.config 和 protocol.training 逐项一致，run 的 scorers.reward_fp、routing、train 及每批 graded 回执 | g8.py:44–73 decision → phase1_routing.py:27 route(B,arm) → jobs → divisors |
| Gemma 326d221 | 同上，实际 train_score.py 与 Qwen 逐字节相同。Gemma 的前缀解码与停止符使用本模型身份 | g8.py:37–66 去除 Gemma 前缀再用 B |
| I-SDPO bec386b | 独立计划、首两次 commit 的 scoring/row 摘要和 4K/8K 回执，训练脚本额外读 Qwen 可见键缓存 | g8.py:45–83 先调用 B/M1，OPSD 改为 SDPO，方向 BiKL，混合组改为仅中心化 |
| 正式整合 | baseline/runtime.py:690、706 调用 scoring_client.score_batch → reward.process → grade/execute → 独立 worker → receipt → mixed_jobs，:787 重建分母 | baseline/routing.py 的 decision 进入 router_b.decide。I-SDPO 用已安装增量的 g8.decision 进入同一份 router_b 源码 |

三套历史项目的 reward_pin 文件 SHA256 均为 `bd7ac393a2c8c2a10e9fc62c31aa1a4ad4b3a790ed3dfcb2ab8a162b02386cc5`。排序 JSON 的规则 ID 为 `5fc1165d9c6310f9df4d7855892e8d6787976439b851faa5fc82637341dd3a66`。旧 nm_worker.py 为 `2a9b43ae7366f2581dbc5d6c22e14711dc6afe1696fc303265247292b6b5dd48`，旧 phase1_routing.py 为 `640161864d8a7202f0e9c2ca41bbf177a1bb187080399865bcf069d2f54e212c`。历史 train_score.py 摘要前缀 Q/G 为 6f9c774532a876ca，I 为 e08bd07c0ec3fe64。逐行差别是复用已核验 Qwen visible+rule 对应缓存，以及完成计数从 384 改为 128×臂数。未发现判分规则分叉。首次 128 条共享回答与缓存复用须在成本分析里另记。

## 评分器具体边界

- baseline/worker.py:14–90 在隔离 Python 中按 train 分支加载 mv080，即 Math-Verify **0.8.0**。校验 distribution 清单及逐文件摘要、parse/verify 真实签名。baseline/native.py:10–62 的预测提取按 Latex、Expr 顺序，gold 按 Latex，`fallback_mode=no_fallback`、`extraction_mode=any_match`、`parsing_timeout=3`、`raise_on_error=True`。验证 `strict=True`、`timeout_seconds=3`、`raise_on_error=True`。执行任一候选与可解析核准表示的匹配。无法解析或无可比较目标记 U。
- native.py:65–138 以 verified.layout_final、choices、letter 处理布局和 A–E 选项。存在选择提示且普通布局未找到选项时，仅做已核准的点号转写。原生候选的观察器保留获胜匹配，不从后文另找。:141–215 兼容美元符、排版和标签值。只有唯一正确标签才映射。标签与内容冲突或无法确认时记 U。只使用 answers.jsonl 中的 verified_gold 和 aliases，F/U 不被格式逻辑改判。这里的格式适配没有独立奖励。
- Qwen 走 evaluation/prefix.py，Gemma 走 baseline/prefix.py:9 的本模型截断解码，必要时保留不完整 UTF-8 尾部。训练只使用 8,192 前缀。4,096 回执和 strict 的无 EOS 置零字段只作诊断。未加入 EOS、长度、格式或重复奖励。
- baseline/reward.py:55–136 和历史 train_score.py:23–65 只重试技术故障，最多共三次，已有 attempt 按身份回读。持续独立失败为 F，整批 F 时抛 systemic scorer failure。断言、缺文件、依赖或权限问题直接中止。无备用判分器、LLM、人工或网络兜底。外评按 level1/level2 数据集绑定 mv090（0.9.0）或 aime_int_v2，独立进程和缓存。历史判分器比较代码仍在，未进入本训练入口。

## B/1 的唯一决策顺序

| 当前八个标签 | 保留集合 | GRPO-only / M1 / M1-F / I-SDPO |
|---|---|---|
| 任一 F | 空 | 全部 SKIP_SCORER_ERROR，整批系统故障在此前中止 |
| c=8 | 空 | 全部 SKIP_ALL_CORRECT |
| w=8 | 仅跳过方法为空，其他八条全留 | SKIP_ZERO / OPSD reverse / OPSD forward / SDPO BiKL |
| c≥1 且 w≥1 | 仅 1、0 的原位置 | 全部 GRPO |
| 其余，含 U 且缺一个符号 | 空 | 全部 SKIP_UNRESOLVED |

正常 c+w+u=8。有效组数 A，组内有效数 n，单条回答的分母 A×n，回答内再做 token 均值。A=0 时没有 job，不以跳过项补分母。基线优势为 (r−c/n)/(√(cw/(n(n−1)))+1e−6)，I-SDPO 为 r−c/n。SDPO 的全局熵权归一化是额外步骤。历史标签、teacher、KL 不进入 classify。

## 写死的位置与冻结办法

原 main 的 baseline/routing.py:16–37、45–67、68、94、102 混合状态、方法映射、G8、权重和槽绑定。生产循环并未内联整段路由，但历史三棵 g8.py 复制了包装及分母。评分脚本只在归并阶段调用 decision。新 router_b.py:17 classify、:44 decide、:60 divisors、:66 terms 分离状态、动作及分母。G8 在该协议中有意固定，128 槽、16 题的 binding/历史证据约束保留。只允许一个 B/1，不支持随轮切换。未来按新版本注册独立函数，不能修改 B/1。不得通过更新旧清单批准漂移。

`configs/research/native-b-v1.json` 绑定源码、历史文件、数据、映射别名、两套发行锁。`configs/kbat1024/locks.json` 还绑定协议代码、共同配置、Qwen prefix、外评资源与 guard 本身。`research/source.py` 检查上层兼容锁、脚本和输入封装。`baseline/execution.prepare` 和统一启动的计划解析在设备前执行 `protocol_guard.verify`。I-SDPO 另查上游清单、历史 pins、实际增量和输入封条。错误会给出文件或身份类别。不把新实现锁冒充旧锁。审查源码与可信 Git commit 是信任起点，不具备防御有人同时改写全部代码和信任根的能力。

## 回放

`tests/research_components.py` 对每个方法枚举 4⁸ 种有序标签（含所有 45 种无 F 计数组合），逐位置验证动作、掩码、优势。另回放 Qwen、Gemma 各三臂各 1,024 题和 I 的 32 题，两种前缀共 98,816 个槽视图。8K 的 selected、trained_slots、active、divisors 逐项相同。4K 仅核对诊断。三种 worker 路径的六个合成样例按尝试轮次返回 `10U1FF`、`10U1FF`、`10U11F`。历史奖励没有重算。原始、基线和迁移入口的文件并非全部相同，统一层复用同一 native.py，原封存版本只读保留。
