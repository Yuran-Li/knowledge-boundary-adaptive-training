# Verified Zero 400 训练与交接

在本地集成工作树根用 Python 3.12.9 和已准备好的私有快照执行。复查不需要旧项目环境变量。以下 CPU 命令不会训练或启动推理服务。

```bash
bash scripts/verify_train_eval.sh --cpu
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

## 未来获准后才执行

先按 experiment_protocol.md 记录假设和唯一变量。运行 ID 必须全新，按批准的卡数显式设置 CUDA_VISIBLE_DEVICES。父分叉加 --parent 指向兼容 LoRA 清单，从指定权重重新初始化优化器。续跑保持相同计划、代码、父清单和 ID。以下 GPU 命令未实跑。

```bash
python -IB scripts/kbat.py train --arm B1 --run "$ID" --approved-gpu
python -IB scripts/kbat.py resume --arm B1 --run "$ID" --approved-gpu
python -IB scripts/kbat.py eval --models runs/train/"$ID"/checkpoint-100-*/model.json --suite full --mode plan
```

首次验证在同一真实前态固定同批 8 题、同一份当前学生轨迹和 RNG，先核对采样器实际加载指纹。新旧路径各计算首步，比较输入与因果偏移、有效位置、逐题损失、全局梯度、裁剪前后范数、一次 AdamW 后 adapter 和矩状态，再测试中断恢复。预先记录精度容差。不得把重放轨迹带入下一正式步骤。多卡等价、性能和真实恢复均未在本轮验证。
