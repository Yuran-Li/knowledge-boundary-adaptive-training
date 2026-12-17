# 本地环境与外部边界

2026-12-17 的只读检查采用解释器版本、distribution metadata、torch/version.py 与本地 Git 记录。CUDA 列为 PyTorch 构建版本。未探测驱动、GPU 或内核可用性。

|当前解释器用途|Python|PyTorch|CUDA|vLLM|FlashAttention|Transformers|PEFT|Math-Verify|Ray|verl|
|---|---|---|---|---|---|---|---|---|---|---|
|主训练与分析|3.12.9|2.6.0|12.4|0.8.4|未发现独立包|5.13.0|0.15.2|0.9.0|2.52.0|未发现|
|隔离评分解释器|3.10.20|2.6.0|12.4|0.8.2|2.7.4.post1|4.51.3|0.19.1|0.9.0|2.56.0|0.2.0.dev0|
|旧 CURE 环境|3.11.16|2.6.0+cu124|12.4|0.8.5.post1|2.7.4.post1|4.54.0|0.15.1|0.9.0|2.47.0|0.5.0.dev0|

历史 Phase 2 的配置记录 torch 2.6.0、transformers 5.13.0、PEFT 0.15.2、safetensors 0.8.0、vLLM 0.8.4。不能据此推定所有旧实验都使用相同环境。Phase 2/3 的 sampler 内含 tokenizer 属性和 cachetools 方法名兼容处理。其余训练逻辑主要为本项目的 PyTorch 分布式训练器。分析还用到 NumPy、pandas、SciPy、scikit-learn、Matplotlib、PyYAML、tokenizers 等。没有安装或封装环境。

## 两条评分路径

- Numina 的 reward.py 以独立解释器的 `-IB` 模式运行 verify_worker.py。该 worker 显式从 KBAT_VERIFIER 加载 Math-Verify 0.8.0、latex2sympy2-extended 1.10.2、ANTLR runtime 4.13.2、SymPy 1.14.0、mpmath 1.3.0，仍检查版本。目录为原实验保存的独立第三方发行包，未纳入 Git。解释器本身的 0.9.0 不可替代它。原 15 例预检的例外是 wrong_alternatives_unboxed，原脚本对此返回 1，未调整评分器或预期。
- Omni 通过 src/graders/math_grade.py 与 src/recovery_matrix/math_regrade.py 调用另一套冻结逻辑。KBAT_REFERENCE_FIXES 为原常量表的私有 JSON，导入时校验摘要。KBAT_REFERENCE_REVIEW 指向已有修订文件。KBAT_ROSTER、KBAT_OMNI、KBAT_OMNI_GRADER 分别提供原 Validation 花名册入口、指定版本快照及相应运行配置。运行配置里记录的评分解释器也须存在。没有将题目或答案收入源码。
- KBAT_HISTORY 只作为原布局的资源根。KBAT_MODEL 是已有模型快照，KBAT_DATA 指定训练清单，KBAT_SHARED_R1 指向完整父断点，KBAT_RUNS 必须位于代码树和历史树以外。KBAT_FLAGS 与 KBAT_SMOKE_ID 保存本地历史核验所需标识。不要把这些路径加入 PYTHONPATH。教师地址留空，凭据不由仓库管理。

## 第三方工作树

两个次级环境均有 editable 的 verl。评分解释器指向 Policy-As-GenVerifier（HEAD `a3a9282de62f38b27609871e9f44606ddc25a6e9`），旧训练环境指向 CURE（HEAD `a8e6f0be9dab7ceaaec67a41d84239365eef65c2`）。两者各有六处受跟踪修改，均有 Apache-2.0 许可文件。没有复制外部框架工作树或其本地修改，具体文件与哈希见私有审计。派生配置、补丁生成器和许可见 [第三方说明](dependencies.md)。

CURE 的工作区变动涉及 recipe/cure 的奖励、评估及运行脚本，另有 ray_trainer_cure.py、cure_utils.py。Phase 4B 还从该外部树建立私有 runtime，修改末批保留、成员断言和微批拆分。已核验两组历史前后摘要，ray_trainer_cure.py 为 `0e40829d0c3e` → `0ed6020655a1`，dp_actor.py 为 `e815f8e6cb4c` → `2ecd954563d2`。只保留项目原有的补丁生成脚本，未验证外部源码的再分发权或在新路径重建出的哈希。不可用上游干净版本静默替换。

旧版标准训练引用归档命令、验证器审批哈希与已解析的配置。路径适配后部分代码文件摘要自然变化。要重放旧协议，需另行验证新路径和原始审批链，禁止跳过检查或改写原凭据。当前没有执行这些入口。
