# 可比性和历史结果复用

`compare ID1 ID2 ID3 --vary method` 将 ID1 与每个其余 ID 比较，输出字段、左右值、原因、分类、建议和已有指标。可用 `--vary loss,teacher` 等逗号分隔显式变量。方法变量涵盖 teacher、loss，不能掩盖分割、预算、奖励或环境差异。完整变量白名单见 research/records.py 的 compare。seed 或 epoch 作为比较变量不开放训练开关。

`axes` 包括底座文件、初始权重、tokenizer/template、数据/顺序、题数口径、batch、组大小、epoch、生成/采样、优化器/调度、seed、LoRA、评分和路由、并行规模、精度、方法、教师、损失、外评及剩余定义。`protocol` 排除 method/teacher/loss/evaluation，常用于筛选。`method_id` 与 `environment_id` 分开，模型、平台和实验实例不互相代替。比较使用展开字段。GPU 型号和驱动属于环境，训练/rollout 并行规模改变是潜在科学差异。

|分类|操作|
|---|---|
|MATCHED_PROTOCOL|已有完成记录可在相同口径下复用，复核预期变量、指标和统计单位|
|MATCHED_PROTOCOL_CROSS_PLATFORM|可作历史参照。关键结论补同平台直接对照，不承诺不同 GPU 的单次结果统计等价|
|EVAL_MISMATCH|先保留权重，核实训练口径后统一评估|
|TRAINING_PROTOCOL_MISMATCH|先查明非预期训练差异，确需严格对照再重训|
|INSUFFICIENT_EVIDENCE|有缺失字段、未完成或源码不同，人工核对，不能自动复用|

已知的训练口径冲突优先于已知评估冲突。其余不充分证据优先于硬件差异。字段级 SAME、VARIABLE、TRAIN、EVAL、PLATFORM、SOURCE、MISSING 同时保留。旧记录无法证明的字段不会从当前配置逆填。历史 Qwen GRPO-only 与 M1 即使显式声明 method，也会因历史 attention backend、CUDA Runtime 证据不足需要人工核实。I-SDPO 暂停两批，没有完整效果指标。比较不自动排队或触发重评。

## Research v2

统一四臂使用 grpo、m1、m1-f、isdpo-kbat。比较时显式声明 --vary method，并复核逐字段差异。将 isdpo 和 isdpo-kbat 放在独立结果列。前者为原配方复现，后者为三项 Mixed 变化，不能称单一标准化消融。与 M1-F 对照仅能解释全错分支整套方案。既有基线仍可原口径引用，跨平台和工程变更不能推断数值等价。原版暂停两批只能作为过程证据。见 [配置差异](experiment_config_diff.md)。
