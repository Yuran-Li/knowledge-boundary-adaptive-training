> **历史协议**　涉及 Numina、461、Phase 0–7、旧 `tools/` 或旧 `src/` 的源码和命令，均以[独立恢复的原树](HISTORICAL_INDEX.md)为根。当前五法操作见[首页](../README.md)。

> 本页为历史协议说明。固定 1024 基线的使用方式见 [首页](../README.md) 与 [方法说明](baselines.md)。

# Verified Zero 400 训练与交接

在 `knowledge-boundary-adaptive-training` 项目根目录用 Python 3.12.9 和已准备好的私有快照执行。复查不需要旧项目环境变量。以下 CPU 命令不会训练或启动推理服务。

```bash
python -IB scripts/verify.py
python -IB scripts/kbat.py --help
python -IB scripts/kbat.py audit
python -IB scripts/kbat.py plan --arm B1
python -IB scripts/kbat.py plan --arm B2
python -IB scripts/kbat.py plan --arm B1 --delta configs/train/topology.json
```

`plan` 打印完整配置、代码版本、数据成员摘要、逻辑差异和硬件差异，可加 `--out` 保存到新文件。`audit` 额外使用本地 tokenizer 对照正式输入签收，复核两轮呈现和有效 token。短指导的 CPU 回归在一键脚本的 `cpu` 子进程里，也可单独运行。

```bash
mkdir -p runs/integration
d=$(mktemp -d "$PWD/runs/integration/case.XXXXXXXX")
python -IB scripts/isolated.py "$d/trace.json" tests/offline_cases.py "$d"
```

## 入口审计

当时的科研入口为项目根目录的 `main`，已包含 `kbat-v1.1`。以下为历史审计记录。归位前原项目目录曾检出 `analysis/phase7b-truncation-recovery`（6c51313）。该版本的 README 以接管为主，缺少 scripts/kbat.py、训练和评估指南及统一配置。补充交付前，本地 main 和 refactor/train-eval-v1 同为 f3175e5，已有独立清单、plan、差异白名单、恢复、增量缓存与统计。[归档中的旧首页](HISTORICAL_INDEX.md) 保留当时用法。

- 旧 `--delta` 可改设备、学习率、指导和 method_id，需显式 allow。旧 `--seed` 只控制 tiny。题批 8、分片梯度槽数、在线长度 4096、种子与调度、部分优化器和 LoRA 选项在运行层写死。评估依赖套件默认解码与原生种子，没有通用覆盖入口。
- 历史参数表及速查见[归档索引](HISTORICAL_INDEX.md)。`options.parse_options` 校验训练或评估的扁平 JSON 和 CLI，`train.plan` 校验封存摘要，`budget.resolve` 用同一份数据顺序推导预算，`runtime.launch` 直接接收该计划。自定义训练集必须另建版本。缺少正式快照时需先恢复本地安装。
- `max_prompt_length` 是检查上限，`max_new_tokens` 是实际采样上限。温度、top_p、top_k 作用于学生。B1 固定同基座关闭 adapter 的教师，token 平均后按固定 G 平均，所有题等权。高于单序列的微批、其他 optimizer、rank、dropout、TP、独立教师和改 loss 仍需改源码。采样进程与训练进程使用不同设备。
- 旧 `B2`、旧 SFT 和 Verified400 B2 不可按名字互换。此次没有为历史方法重写入口。未恢复历史私有环境时，下面是入口核对结果，不能视为当前安装已通过旧版运行验收。

### GRPO 与旧 SFT 的实际入口

历史 train.sh（归档 `experiments/numina15_boundary_r2/scripts/train.sh`） 的 `rlvr` 分支将 `algorithm.adv_estimator=grpo` 等参数直接传给私有 CURE/verl。需要 `KBAT_CURE_ENV` 指向对应环境，`KBAT_MODEL` 指向当时的本地模型。可先解析 Hydra 配置。

```bash
bash experiments/numina15_boundary_r2/scripts/train.sh rlvr smoke --config
bash experiments/numina15_boundary_r2/scripts/train.sh sft smoke --config
```

旧流程的真实 GPU 调用是 `bash experiments/numina15_boundary_r2/scripts/train.sh rlvr smoke run`，SFT 将 `rlvr` 换为 `sft`。仅在已恢复历史输入和校验记录的独立运行树执行。需要 `CUDA_VISIBLE_DEVICES` 分配 2 或 4 张卡、`BOUNDARY_WALL_MINUTES` 为正整数，脚本校验 inputs 下的 Parquet 等文件和 logs/input_hashes.json。pilot 需要 4 张卡和两臂 smoke gate。历史输出目录固定，勿复用活动目录。

历史配置目录（归档 `experiments/numina15_boundary_r2/configs`） 中 rlvr_smoke.yaml、rlvr_pilot.yaml、sft_smoke.yaml、sft_pilot.yaml 为解析快照。实际值由 train.sh 组装。GRPO smoke 每批 4 题 × 4 回答、2 步，pilot 每批 16 题 × 4 回答、125 步。脚本设 actor lr=1e-6、KL loss 系数 0.001、TP=1、生成上限 4096。优势、优化器步数和裁剪由当时的 verl 实现解释，不能套用本版 OPSD 的 scheduler 和梯度公式。

| 历史入口 | 运行边界 |
|---|---|
| Phase 2 461（归档 `experiments/numina15_boundary_r2/guidance_learning_pilot/phase2_learning_comparison_461/launch_train.sh`） | 5 个独立物理卡号作为位置参数，启动 relation OPSD、full-solution OPSD、SFT。脚本通过 smoke 后自动进入正式段 |
| Phase 3（归档 `experiments/numina15_boundary_r2/guidance_learning_pilot/phase3_primitive_opsd/run_training.sh`） | 2 个物理卡号，历史 primitive OPSD 专用准备和门禁 |
| Phase 5A（归档 `experiments/numina15_boundary_r2/guidance_learning_pilot/phase5a_kbat/launch_train.sh`）、5B（归档 `experiments/numina15_boundary_r2/guidance_learning_pilot/phase5b_no_sft/launch_train.sh`） | 旧动态路由与混合监督，依赖原阶段的独立运行树、父权重和账本。其他阶段及 D2/E2 见[实验索引](experiments.md)和[恢复说明](recovery.md) |

## 首次准备和恢复

机器间通过获准渠道复制忽略的私有快照。已安装机器上可用如下命令将相同版本恢复到新工作树。参数为私有安装根和 Qwen 冻结快照，所有路径只在本机指定。

```bash
python -IB scripts/restore_private.py --source "$PRIVATE_ROOT" --base "$BASE"
```

从原封存重建时，F 为 verified-zero500-v1/formal400，BASE 为 configs/base.json 对应本地快照。导入前检查 Git 忽略与跟踪状态，写入同级暂存目录，逐文件核验后原子发布。同版同内容复用，不同内容保留原件及暂存目录。指定 --dest 可再发布一份到主项目。正常运行不执行导入。

```bash
python -IB scripts/import_kbat.py training --formal "$F" --base "$BASE"
```

版本 `data/train/verified_zero_400/v1/` 的 manifest.json SHA-256 为 `4308eed4711af4bc62392dc81bd40f5f69e2bf5280a136f339677ceb2597b9f1`。train.jsonl 为正式白名单的原始字节，只有 id、problem、verified_solution。order.json 是两轮 100 个全局批的原始记录。answers.jsonl 保存核准目标与别名，加载器只做文件摘要核验，训练方法拿不到该字段。manifest.json 还记录原始来源摘要。筛选、OpenR1 原始生成和逐槽评估记录留在各自归档。两臂加载同一版本，全部 400 题，不根据后来的判分删题。

## 生产代码映射

历史输入记录的仓库提交为 `6a8d4b5f51b173238d9fe0cd462e9e566ae3a75c`。正式启动使用 formal400/code 下运行副本。以 training 会话 allocation、step 进程号、engineering/002/handoff.json 和两个摘要清单为依据。首段源码清单文件摘要为 `8b935c8427bd52884fbbf452dd17d5b88ea01d58c94171d7bddd06c9b12e470e`，并行版为 `9bb75002152d59a7120892910e5a93f4f5661db4d8a930c119cef276536131ec`。原 objectives.py 为 `87a5ce790d1c53a71e2457f4ae300a6d77fd262277aac33342536679572b9ac2`。

|封存实现|本版 src/kbat 下实现与边界|
|---|---|
|training_data.neutral、order、prepare|train.dataset、plan、audit 复用正式输入和批次，独立检查 Random(42) 连续两轮 shuffle。路径、摘要和白名单先验校验|
|prompts.render、bundle|prompts.py 原模板，methods.Method.encode 将指导注入点与裸题隔离|
|train_run.setup、adapter、fingerprint、save|runtime.py 提取原初始化、冻结检查、PEFT 保存和指纹，终态用 train.save_model 调 handoff.export|
|online、fast_sample、train_run.sample|runtime.sampler、sample 和 engine.create 沿用 vLLM 参数和逐槽种子，按前态、run、配方、步、槽、输入隔离在线轨迹。SFT 无采样进程|
|objectives、grad_shards|objectives.qloss、aligned、update_question、aggregate 和 runtime.Fleet 复用 128 token 分块、冻结全词表教师、逐题分母、按题序 FP32 加和|
|train_run、fast_train、fast_manager|runtime.launch、loop 共用一次 AdamW、裁剪、成本与步提交。devices.reserve 只接受显式可见分配，双观察与互斥。用本地分配代替历史调度器|
|pack、commit、resume|runtime.loop、state.verify_state 校验配置、代码、父状态、已提交链、LoRA、常量调度器、优化器、RNG、方法状态和游标。新断点独立命名空间，不直接续跑历史 .pt|
|eval_plan.registered|train.historical 与新训练共用 handoff.export。评估须另行显式启动|

B1 第 1–50 步为 1 训练 + 1 采样，第 51–100 步为 4 + 4。B2 为 4 + 0。配置中的历史 rank_count=1 指单优化器。新默认使用并行段布局，全局批 8，单题微批，每设备 2 题，顺序累加后只裁剪和更新一次。拓扑会影响浮点轨迹。种子 42，在线种子 100000 起，K_screen=8 仅溯源，G_route、K_eval 不适用。B1 的 G_distill=1、4,096、反向 KL 温度 1、学习率 5e-6，B2 仅正文、EOS 和换行的 CE、学习率 5e-5。历史 2,937,139 和 500,980 用于账本和固定目标复核。新 B1 不要求生成同样的 token 总量。两套配方的成绩差受学习率和采样影响。Shared R1、R2 B2、C2、G2、7E 和旧 461 的训练与路由保留原路径，共通部分为题级梯度、LoRA 与评分思路，不能直接替换父状态。

## 下一次只改教师指导

1. 在 `src/kbat/methods.py` 增加一个仅接收核准专家解的纯函数，注册到 GUIDANCE。Method.encode 只替换教师看到的文本。改权重时使用 Method.supervision 的权重出口。
2. 在 `configs/train/` 新增差异 JSON，例如 `{"changes":{"method_id":"study/guidance","guidance":"registered_name"},"allow":["method_id","guidance"]}`。先注册真实名称。保持 B1 文件与 pins 不变。只做拓扑预览可用已有 topology.json。
3. 参照 `tests/cpu_regression.py::run` 添加固定轨迹、学生裸题、指导退化、mask 与分母断言。测试策略只在测试进程注册。运行 plan 审核差异，再执行一键验收。新采样、方法状态或优化器行为需要单独扩展并补预算与兼容性证据。

## 训练与断点恢复

先按 experiment_protocol.md 记录假设和唯一变量。运行 ID 必须全新，按批准的卡数显式设置 CUDA_VISIBLE_DEVICES。父分叉加 --parent 指向兼容 LoRA 清单，从指定权重重新初始化优化器。续跑保持相同计划、代码、父清单和 ID。以下是正式运行模板，须按 [历史说明](HISTORICAL_INDEX.md) 准备 ID 和设备。

```bash
python -IB scripts/kbat.py train --arm B1 --run "$ID" --approved-gpu
python -IB scripts/kbat.py resume --arm B1 --run "$ID" --approved-gpu
python -IB scripts/kbat.py eval --models runs/train/"$ID"/checkpoint-100-*/model.json --suite full --mode plan
```

如需进一步验证与旧实现的数值等价性，在同一真实前态固定同批 8 题、同一份当前学生轨迹和 RNG，先核对采样器实际加载指纹。新旧路径各计算首步，比较输入与因果偏移、有效位置、逐题损失、全局梯度、裁剪前后范数、一次 AdamW 后 adapter 和矩状态，再测试中断恢复。预先记录精度容差。不得把重放轨迹带入下一正式步骤。kbat-v1.0 已执行两臂真实多卡 2+1 步恢复。本次研究参数扩展只做 CPU 回归与已有 GPU 产物回放。跨拓扑逐位等价与完整 100 步成本没有验证。
