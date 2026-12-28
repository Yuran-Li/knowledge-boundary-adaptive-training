# 科研语义一致性

|对象|保护与实证|仍未证明|
|---|---|---|
|正式三基线|从 main 保留 common、模型、方法、suite、data.lock 字节。各计划都要求旧配置、顺序、文件、底座和源提交一致。对应历史发布回放和数值梯度测试|新设备训练路径|
|训练判分|三个原工程的真实脚本、锁及配置摘要见 [聚合证据](PROTOCOL_EVIDENCE.json)。统一 Native-Minimal 与 B/1 的计算和历史一致。入口在设备前校验，两套依赖独立|真实并发评分超时分布|
|Router|任一 F 的整题跳过优先。无正负对时 U 不补零。只对当前八个标签做在线选择。旧诊断名称保留到兼容接口|两批未触发的真实 I 路径不能从模拟推断|
|OPSD|B0 构造提取为函数，原先 eval、禁 adapter、no_grad 的次序保留。共同文件取 128、0.06，不改数学表达式。GRPO 的旧参考行为保留|真实训练梯度和 LoRA 同步|
|I-SDPO|真实历史树与迁移适配器分离。派生后 19 项检查中 18 项逐项相等，剩余 plan 各自核实完整摘要，再验证计划对象仅 code 不同。旧、新 plan 摘要分别为 `7fb906b5edcebb0e032f3e013f9f293611085e20e476eae2b353760922ca21e9`、`879a468ef876c9400c91698e8e2e3b193f69c680a6043c65a4f992b646d723f7`。保留原始 teacher、EMA、IS、熵及聚合、stress、审计|未获得完整 I 训练结果，不能判断统计效果|
|数据与评估|模型和 tokenizer、chat template、奖励答案、order、外评发布和已知 UNKNOWN 由原 CPU 回归检查。没有重判历史回答、补生成或更改数据|Gemma 外评 Level 2 历史缺口保持|
|双机|平台对象不参与算法默认值生成。使用相同提交、相同版本化源码和受控派生。平台、实际依赖、裸权重及缓存各有独立身份|两台机器运行的数值或统计等价性|

## 证据阅读

`tests/protocol_audit.py` 只读取三组真实项目的已提交 step、graded、graded-4k 及对应 commit。chain 是按 step 顺序的四份摘要列表（commit、step、8K、4K）再做排序 JSON 摘要。actions 是训练口径。详见 [专项报告](ROUTER_B_AUDIT.md)。未发现需要分叉存档的评分定义差异。I 的奖励缓存和混合组优势是历史真实差异，原样保留。共有 42 次 SKIP_SCORER_ERROR 和 39 次 SKIP_UNRESOLVED，未并入 ZERO。

评估缓存身份由原评估流程绑定权重、提示、采样请求、预算与评分协议。新 ID 和独立工作根避免方法间状态覆盖。历史同 family 的兼容复用要求 adapter、version、roster、key 和 claim 一致。统一默认创建独立实验，不承诺跨新 job 物理共享在线生成。不会根据可用显存静默调整配置。
