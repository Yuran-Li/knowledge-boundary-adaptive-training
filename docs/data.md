# KBAT 1024 数据与恢复

[返回首页](../README.md) · [轻量锁](../configs/kbat1024/data.lock.json) · [外评](evaluation.md)

## 训练集

默认数据标识 `kbat_1024_three_strata/v1`。以私有安装根 `KBAT_DATA_ROOT` 为起点，使用 `data/train/kbat_1024_three_strata/v1/`，原始 manifest SHA-256 为 `65b4e0acb864cc9371fedd69a076abf59959f01755ad8d65cc114a4234f19512`。不需要运行筛选程序。

| 文件 | 读取者与用途 |
|---|---|
| `train.jsonl` | 每行 `id, problem, verified_solution`。学生和冻结参考只收到裸题输入。特权教师另接收完整专家解。GRPO-only 在构造模型输入前投影为题号和题面。 |
| `answers.jsonl` | `id, verified_gold, aliases`，仅奖励和离线完整性检查读取目标。 |
| `order.json` | 每批 `step, epoch, index, ids`，index 指向原训练文件。种子使用批内展示顺序，不能按文件行号替换。 |
| `manifest.json` | 固定文件摘要与构建证据摘要。启动核验原件，错序、错目标或符号链接都拒绝。 |

NuminaMath 的 Clean 来源行提供题目和原始专家解。OpenR1 的历史 DeepSeek-R1 回答只用于筛选见证。原始上游仓库 revision 在这组交付证据中未记录，使用构建运行 `kbat-1024-three-strata-cpu-v1` 的来源行号 C、存储号 n、题组 ID、题簇、审核和内容摘要回连。数据从 18,160 候选中产生历史核准池。先保留原 512，再按封存的层内优先级与去重裁决补足，禁止重筛。

| Qwen 历史层 | 核准候选 | 原 512 | 新增 | 入选 | 每批原有 + 新增 |
|---|---:|---:|---:|---:|---:|
| Zero | 400 | 256 | 128 | 384 | 4 + 2 |
| Mixed | 267 | 256 | 0 | 256 | 4 + 0 |
| All-correct | 747 | 0 | 384 | 384 | 0 + 6 |

筛选时使用 Qwen3-4B-Instruct-2507 B0，revision 见 [底座配置](../configs/kbat1024/qwen3-4b.json)。裸题温度 0.7、top-p 0.8、top-k 20、长度上限 4096，种子 `2000000 + 8 × 原 order + 零基抽号`。按累计 1、2、4、8 抽检查早停，早期按当时主判据，后期还检查交付判据。历史 Mixed 有 12 题只抽 4 次，48 个未抽槽和 453 个未决槽单列。32 题符合旧版命中加未交付口径，没有明确错答。原专家解、已核准别名与原判据全部保留。旧自测中 53 题的 66 个别名仍有复核标记，本轮没有重新裁决。标签只用于配批和分析，Qwen 与 Gemma 各自按在线 8K 判定。训练题再答只能作训练诊断。

## 外评数据

正式名册在 `data/kbat1024/v1/level2/`。`questions.json` 只存输入，`targets.json` 独立存目标，`roster.jsonl` 固定 `bench, id, original, prompt, seeds, cap`。`eligible_ids.json` 保留基准内成员。两底座各自的 `whitelist.jsonl` 固定 L1 的 ID 和 draw。不能重新抽取前 N 行。Gemma 扩展输入由本地专属模板编译，先核验已封存的 660 条提示。L1 已用于研究决策，L2 覆盖 L1。

- Omni-MATH Rule、MATH-500、AIME 2025/2026 复用 `data/benchmarks/{Omni,MATH500,AIME25,AIME26}/v1`。原始来源快照摘要见这些 manifest 的 `sources` 与 [原始锁](../configs/eval/pins.json)。此次六基准按正式 L2 的种子表取八抽，AIME 保留原来更多抽次的历史记录。
- Hothan/OlympiadBench，revision `91184b52131e7fc9455fef848035173aea8cc01a`，`OE_TO_maths_en_COMP`，674 条。上游分片名 train，在本项目仅供外评。使用原 id 及 final_answer、单位、精度、多解适配。
- math-ai/minervamath，revision `ee46ddc498933b1977577953250ca5c66be64f96`，`default/test`，272 条。使用源序号与题面摘要构成 ID，保留原 answer 和题目专属单位、精度元数据。两份适配的参考核验记录在 `data/kbat1024/reference-v1.json`，摘要由轻量锁绑定，禁止根据答卷改目标。

## 保护、去重与限制

封存构建核验 8,270 行保护引用，含不同版本重叠。完整母库 4,428、Omni 发布版 2,821、MATH-500 500、AIME 两年各 30、历史 T 461。按源 ID、规范化与宽松题面、既有隔离和近似裁决保护，词 1–2 元、字符 5 元、公式 4 元 TF-IDF 阈值分别为 0.61、0.58、0.72，公式长至少 18。构建时 262 条近似链接的原裁决保存在 `data/kbat1024/conflicts-v1.csv`。训练候选各层排除 2、5、21 条，保留正式批次原序。

L2 增补按 `dedup_rules.json`、`decontamination.csv` 检查全部 1,024 题，含训练时跳过的题。高风险判据含文本 ≥0.80、词 ≥0.83、相同数字多重集且两项构建信号达阈值，或相同数字、公式 ≥0.90 且词 ≥0.38。与训练集有 3 条相似标记，跨基准有 11 条标记，无需按封存决定剔除。基准内仅移除精确重复，跨基准保留标记。3,006 是基准内条目合计，不能推断预训练无污染。可判的完整题数另按模型、预算和指标计算。

## 恢复与日常核验

私有安装与 Git 分离。默认由 `git rev-parse --git-common-dir` 的上级定位。新机从可信的原安装按字节还原上述目录及 `data/train/mixed_zero_512/v1/train.jsonl`、`third_party/mv080`、`third_party/mv090`。还原 Qwen 完整快照，用私有 `models/location.json` 的 `snapshot` 指向 revision 目录。Gemma 文本权重、签收 LoRA、初态、兼容依赖、逐槽回执和本地适配依赖在私有发布内，按 `inventory.json` 逐个核验。仅将已核验副本发布到空目标，遇冲突另建根目录。不得重写原始 manifest 或手改锁来消除失败。

```bash
export KBAT_PYTHON="$(command -v python)"
read -r -p 'Lab 私有资产绝对路径 > ' KBAT_DATA_ROOT
export KBAT_DATA_ROOT="${KBAT_DATA_ROOT:?需要私有资产根}"
python -IB scripts/kbat.py data verify --suite all
python -IB scripts/kbat.py verify --cpu
```

Git 只保存源码、配置、公开统计和摘要。私有发布从签收原件提取，模型和原始文件逐字节校验，逐批链按原 commit、step、bound、自动奖励和评分请求摘要关联。它只支持回放已签收的结果，不含整套原始答卷，也不能用来重新判卷。恢复原始历史研究时仍需保留原封存备份。
