# KBAT 1024 外评与增量复用

[首页](../README.md) · [数据与查重](data.md) · [方法](baselines.md) · [Level 1](../configs/kbat1024/level1.json) · [Level 2](../configs/kbat1024/level2.json)

## 五法 Student 的独立 Level 1 和 Level 2 外评

在干净的候选工作树设置 `KBAT_DATA_ROOT`。独立外评使用 `--suite level1` 或 `--suite level2`，共用下表的正式名册、解码、判分和统计。两种 I 方法保留原训练的 Level 1 交接约束。`--g3-fixed` 仅供 Level 2 工程验收。

Lab 上可直接指定已签收的统一候选轮末清单 `ckpt/模型/方法/运行/实例/代次/epoch-001/model.json`。入口只读核对 VERIFIED、归档索引、提交记录和 LoRA。执行时将该轮 LoRA 校验后放在 `$OUT/student/`，用本地独立测评账本。各轮和各套件使用不同输出与备份目录，无需访问训练服务器或训练账本。

`MODEL` 使用已封存 Student 的绝对路径。统一候选用训练根的 `model.json`，保留完整训练链和原锁文件。正式版 `7e53bc6` 的 I 方法按 `complete.json` 指向的 `checkpoint-64-*/model.json` 选取，恢复包内可用 `train/final/model.json`。原三法用 `final/model.json`。旧版需同目录的两份 LoRA 文件、上一级的 `complete.json`、`step-064.json`、`commit-064.json`，三基线另需 `final-files.json`。旧版私有代码版本与外层提交不同。单独的权重文件不足以证明训练来源。

```bash
./kbatctl candidate plan --suite level2
./kbatctl candidate plan --suite level1 --model-manifest "$MODEL"
./kbatctl candidate plan --suite level2 --model-manifest "$MODEL"
```

以上计划只读。独立测评在 `CUDA_VISIBLE_DEVICES` 中列出 1–8 个已分配的 GPU 编号，`--eval-gpus N` 使用列表前 N 张卡预检和推理，默认一张。例如 `CUDA_VISIBLE_DEVICES=4,5,6,7` 配合 `--eval-gpus 4` 只使用 4–7 号卡。每卡最多并发 32 个请求。训练及原训练目录的交接测评仍要求八卡。

获准运行后，按实际平台设置 `PLATFORM`。为每个模型准备独立的本地空输出目录、备份目录和可同盘的私有本地状态目录（权限 0700，可跨实验共享），均用绝对路径，禁止与训练目录重叠。显式设置实例、代次和超时秒数。以下示例测 Level 2，测 Level 1 时将套件改为 `level1`。

```bash
./kbatctl candidate eval --suite level2 --model-manifest "$MODEL" \
  --platform "$PLATFORM" --store "$OUT" --backup "$BACKUP" --ledger "$LEDGER" \
  --instance "$INSTANCE" --generation "$GENERATION" --eval-gpus 8 \
  --timeout-seconds "$SECONDS_LIMIT" --execute
```

结果在 `$OUT/evaluation/report.json`，按相同参数重入复用已核验缓存。独立外评只镜像评估证据，原训练模型与回执需另行保留。不会签发训练恢复索引或 Lab 签收。历史私有 Level 1 数据库不会自动导入。

## 评估封存模型

在 [正式项目根目录](../README.md) 按以下方式运行。B0 和 LoRA 走同一个导出器。禁止按模型显示名、最新目录或缺失权重回退 B0。

```bash
python -IB scripts/kbat.py models list --model gemma3-4b-it
run=gemma3-4b-it-1024-p1-native-minimal-b-g8-8k-level1-v1
refs=runs/integration/refs-1024-v1/gemma3-4b-it
for method in initial m1 m1-f grpo; do
  python -IB scripts/kbat.py export --model gemma3-4b-it --run-id "$run" --method "$method" --out "$refs/$method.json"
done
python -IB scripts/kbat.py eval --model-manifest "$refs/"{initial,m1,m1-f,grpo}.json --suite level1 --cache-only --no-rescore
python -IB scripts/kbat.py eval --model-manifest "$refs/grpo.json" --suite level2 --plan
```

训练结束后使用 `final/model.json` 原件。`kbat.model/1` 保留原生 weight_id、adapter 配置与权重摘要、底座 revision、tokenizer 和模板。`baseline` 补充 1024 数据与方法指纹、来源、消费和成功更新数。先验证清单、架构、LoRA 层与文件，再查缓存。历史 B0 的原生来源可追溯到早期 Initial，无训练 adapter，必须经 1024 注册绑定才能进入本套件。

## 名册、停止与判分

| Benchmark | L1 问题 × K | L2 问题 × K | 本地判分 |
|---|---|---|---|
| Omni-MATH Rule | 500 × 2 | 1,500 × 8 | external-mv090-boxed-v1 |
| MATH-500 | 100 × 3 | 500 × 8 | external-mv090-boxed-v1 |
| AIME 2025 | 30 × 3 | 30 × 8 | aime_int_v2 |
| AIME 2026 | 30 × 3 | 30 × 8 | aime_int_v2 |
| OlympiadBench | 无 | 674 × 8 | 正式本地 AutoScoringJudge 适配 |
| Minerva Math | 无 | 272 × 8 | 正式 F.5 适配 |

L1 每模型 1,480 槽，L2 每模型 24,048 槽。先导是全量中精确的 ID 和抽号视图。两套都使用裸题，温度 0.7、top-p 0.8、top-k 20、8,192 新 token。Qwen B0 在原四基准复用 16K 原生记录的兼容前缀，其余来源在 `native_caps` 逐一计数。取同一轨迹的前 4,096 或 8,192 个原始 ID，按底座判断可见 EOS，遇半个 UTF-8 字符保留 held 证据。不得读预算外文本、重分词、补抽或把未决补零。

- 生成绑定实际权重、输入 ID、原生长度、引擎与停止语义、解码、seed、题号和 draw。改变 K、套件、目录或评分版本不会改变相同生成的键。训练另用更新前策略版本、实际同步 adapter 及封存槽表。
- 预算视图绑定原始输出、切片 ID 摘要、可见长度、EOS 与边界。评分再绑定目标、核准别名或单位和精度选项、评分版本。封存回执保持原始 score_key，由私有分数表和锁校验。新增槽用独立 `cache/kbat1024/<model>/live.sqlite` 事务存储。
- `--plan`、`--status` 和 `--cache-only --no-rescore` 均只读。`models.<arm>.missing` 列出题目 ID 和零基 draw，`score_gaps` 另列缺失的预算。Gemma L2 每模型只命中 1,480 个先导槽。缺口未覆盖时不发布整套成绩。权重或封存文件校验失败会直接退出。
- 将来获准正式计算时按 [评估模板](integration/DAILY_RESEARCH_GUIDE.md) 单模型执行。已有 L1 不再派发，新增任务先做容量检查，再使用共享锁和既有 stream 调度，当前增量外评使用一张卡。中断重入可用 `--resume --approved-gpu`。已完成项走缓存，inflight 或身份不明须人工核账。仅改报告或重读现有成绩无须授权计算。

## 如何读结果

`summary` 对每个预算分别报告百分数。Avg 是各题 K 抽正确比例的题均，Pass 是至少答对一次的题均。Strict 要求自然结束，未自然结束的回答在 Strict 中计错，自然结束但未知的判定保持未知。每个指标都要求本题对应 K 抽完整。保留 UNKNOWN、超时和 Omni/rule-00491。不要用有效分母替换名册数。

`own` 使用该模型的完整题集，`four_common` 使用四模型交集。`pairs` 中 `paired` 是所比较两模型的最大交集。`net_correct` 是净正确抽数，`net_covered` 是净覆盖题数，`net_repeated` 为两者之差。可以直接与 P0 原计数对照。回归只重聚合已有逐槽评分，不重做置信区间、图册或裁决。

---

# 以下为历史 v1.1 / 400 协议

下列示例与资源路径仅供原版本复核。其旧验收可能包含判卷流程，不能用于当前 1024 的只读回归。


# KBAT 离线评估

在 `knowledge-boundary-adaptive-training` 项目根目录执行。Python 环境与私有安装准备见下文。下列命令在 CPU 上运行，生成独立报告目录。将 MODEL 指向新训练产物的原文件即可复用相同的缺口预览。

```bash
python -IB scripts/kbat.py versions
mkdir -p runs/integration
D=$(mktemp -d "$PWD/runs/integration/review.XXXXXXXX")
python -IB scripts/kbat.py export --out "$D/refs"
MODEL="$D/refs/B1.json"
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode plan
python -IB scripts/kbat.py eval --models "$D/refs/"{B0,B1,B2}.json --expect B0 B1 B2 --suite formal400 --mode verify
python -IB scripts/kbat.py eval --models "$D/refs/"{B0,B1,B2}.json --expect B0 B1 B2 --suite formal400 --mode report
python -IB scripts/kbat.py export --expect O461 --out "$D/legacy"
python -IB scripts/kbat.py eval --models "$D/legacy/O461.json" --expect O461 --suite Legacy --mode report
```

从已封存资料增量导入。先按 [训练说明](training.md) 建立训练快照与模型引用。F 为 formal400，E 为 external-benchmarks-cpu-20261220T020650Z，M 和 O 分别为 math500-cross-461-v400-v1 与 omni-cross-461-v400-v1。BASE 和 VERIFIER 为本地冻结基座和 Math-Verify 0.8.0 第三方发行目录。只在显式迁移时读取历史来源。另一机器优先用 restore_private.py 恢复同版快照。

```bash
python -IB scripts/import_kbat.py benchmarks --formal "$F" --external "$E" --base "$BASE" --math "$M" --omni "$O"
python -IB scripts/import_kbat.py dependencies --external "$E" --verifier "$VERIFIER"
python -IB scripts/import_kbat.py formal --formal "$F"
python -IB scripts/import_kbat.py math --math "$M"
python -IB scripts/import_kbat.py omni --omni "$O"
```

最后两条可按来源分别重跑。每次查完成回执绑定的 CHECKSUMS.sha256 和实际文件，重建临时分片，与同版逐文件比较后复用或原子发布。重建需保留 MATH 协议记录的原始 test.jsonl、旧 461 终态和 Omni 原生分片。版本冲突保留双方，须单独核对和发布新版本。扩展程序未封存时不要导入活动目录。

## 自定义评估与复现

[历史版本中的研究用法和逐步命令](HISTORICAL_INDEX.md)覆盖初始模型、checkpoint、独立缓存、补缺和重新统计。套件文件由 `--suite` 选择。另用 `--config configs/eval/study.json` 提供扁平覆盖项，允许 suite 或 benchmarks 二选一，以及 samples、temperature、top_p、max_new_tokens、cache_namespace、gpu_id、output_dir、run_name。显式 CLI 同名参数优先。模型输入、模式、批准范围与 run ID 通过 CLI 传入。gpu_id 仅用于计划和实际生成，CPU 报告不要带它。

- `--initial` 置于模型列表开头，`--adapter` 置于末尾。多模型不允许重复 weight_id。生成和补缺只接受单模型。仅 plan 会预览，其他模式须显式指定。计划和报告均会创建独立证据目录。
- resume 需要同一模型、协议、run 和父目录，读取已批准的键集合，并取与当前缺口的交集。原始 missing.json 保留，重扫结果保存为 missing-before-*.json。实际生成后再发起 score 和 report。verify 会读取已有回答检查终止状态。
- 特定种子、长度和解码参数进入每个生成键。变更 K 可复用相同前缀。报告按实际 K 计算，K=1 不计算双抽指标。配对差值为命令中后一个模型减前一个模型。独立 cache_namespace 不访问封存库，后续同名缓存可复用。
- 训练、评估的每次调用保存解析配置、命令和状态。评估目录中的 reference 快照只用于核对文件字节，供下一次评估使用的清单仍是训练端原件。

## 版本和解释

- configs/eval 下 formal400 为历史 21,120 槽，external 为完整外评 17,920 槽，full 加再答后为 24,320 槽。可单选 Verified400、Omni、pilot、MATH500、AIME25、AIME26、Legacy。名册、种子、模板、原始主键和目标位于 data/benchmarks/各基准/v1，pins.json 绑定摘要。先导沿用原 ID、提示和种子，只是 500 题中的成员视图。T3 历史划分未更改。
- Omni 1,500 已用于研究决策。训练再答独立报告。Legacy 100 题仅 88 题可判。AIME 按年分开，保留检索关联风险和原有标签、换行、无框终答处理。重叠、开发使用历史限制盲测解读。
- formal400 原生槽 63,360，归档 math 新增 13,600，omni 新增 14,400（含两组旧 Validation 各 800 个归档引用）。三臂 MATH 复用先导 2,400，新增 9,600，另有 461 的 4,000。扩展视图中的 4K、8K 截断为前缀诊断。只运行完整套件计划不能证明扩展统计复现。
- cache/eval 下不可变缓存按来源版本封存，answers.zst 为分帧原始文本和 token，slots.jsonl 绑定偏移、摘要、模型和原判。formal 保留 original、ratings、adjudication 和封存对照表。math、omni 的 views 保存原生及前缀判分。新增回答和版本化评分只进入 live.sqlite。评分缺失、失败和未知均不触发重新生成。
- 训练导出和评估读取共用 src/kbat/handoff.py 的 kbat.model/1。清单的 adapter 相对清单所在目录，基座从 models/location.json 恢复，configs/base.json 锁定精确 revision 和全部必要分片。复制时保留模型和清单相对关系。文件 SHA 与内容指纹独立，身份由基座与 LoRA 实际文件确定。显示名、套件、目标或裁决变化不改生成键。指定 --expect 还会核实已知基线。裸模型显式空训练元数据，不接受损坏的 LoRA。
- eval_plan、stream_eval、score_eval、paired 分别对应 evaluation/protocol.py、runner.stream、score.py 与 metrics.py。保留单引擎 32 活动槽、FINAL_ONLY、裸提示和逐槽种子。生成键绑定权重、tokenizer、模板、提示 token、题目、抽次、种子、解码、停止和原生预算。判分键另含可见范围、原始输出、解码规则、目标和评分版本。裁决只用于同一回答和规则。
- --mode plan 只读预览。verify 校验原生回答和终止状态并重聚合。report 复用已有评分。score 只对缺判槽运行本地评分器，可加 --limit 16。对原生 16K 单项加 --prefix 4096 或 8192 后先 score 再 report，使用 token 切片与 UTF-8 边界处理，真 EOS 优先。前缀单独计分。Verified400 需要复核的新答案标为 pending_review。
- runs/eval 下每次保存配置、清单原文快照、模型解析、槽账本和 summary.json。清单快照用于核对字节，重新评估使用训练端原件。report.md、contributions.json 和 summary.json 给出共同完整题、两两完整题、逐题贡献和差值。Avg 为逐题正确率的均值，Pass 为有正确回答的题占比，自然终止指标只计正确且真 EOS 的回答。未知题从相应共同分母排除。按题配对 bootstrap 10,000 次、PCG64 seed 42、百分位 95% 区间。区间不包含重训波动。

## 依赖和授权边界

Python 3.12.9，torch 2.6.0，transformers 5.13.0，tokenizers 0.22.2，peft 0.15.2，safetensors 0.8.0，numpy 2.2.4，orjson 3.11.4，zstandard 0.23.0，vLLM 0.8.4，cachetools 6.2.2。用相同离线发行包恢复。验收需要 Linux libseccomp.so.2。评分器使用项目忽略的 third_party/mv080 和 mv090，分别校验 distribution.json。依赖版本见 [原冻结说明](dependencies.md)。仅复制独立发行包，不加载旧工程或虚拟环境私有模块。评分共享原始提取和等价规则，独立进程受资源限制。修订规则必须另建版本。

下列命令仅为未来授权模板。分配一张明确可见的合规设备，跨工作树使用同一 KBAT_DEVICE_LOCKS 路径。单模型 plan 输出 missing.json 供审批，批准文件须明确 run、weight_id 和 keys，仅允许已批准且仍缺失的槽。使用计划 ID 可通过 resume 复核同一配置，独立新 ID 用 generate。不得用模板自动批准。kbat-v1.0 的隔离 smoke 已完成真实 GPU 生成。下面是正式套件模板，未执行完整生成。

```bash
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode generate --run "$ID" --approval "$APPROVED" --approved-gpu
python -IB scripts/kbat.py eval --models "$MODEL" --suite full --mode resume --run "$ID" --approval "$APPROVED" --approved-gpu
```

对于新分配给外部窗口的范围，可在确认分工后用单模型 eval 加 `--mode register --run "$ID" --approval "$SCOPE"` 登记。SCOPE 为上文同格式的明确槽清单，登记仅写本机在途记录，不操作外部进程。已封存历史作业使用不可变导入器，无需另行登记。

SQLite 主键原子领取，逐槽完成后持久化。重启只提交仍确认缺失的键。已领取未签收的槽保持 inflight，须对照原窗口与分片核清去向，禁止自动过期重发。证据冲突时先复核。首个批准请求要在后端核查真实 adapter 路径、活跃 LoRA ID 和实际加载文件摘要，记录底座 revision、tokenizer、运行版本和硬件。CPU 仅验证到后端请求构造和离线证据。
