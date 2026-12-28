# 相对 92ec4ff 的完整差异摘要

按 `git diff --name-status 92ec4ff0b90fe65f2336efc46e64b637d283abff HEAD` 统计，本交付新增 77 个文件、修改 6 个、删除 0 个。逐文件清单与增删行可在验证目录的 `diff-files.tsv` 和 `diff-lines.tsv` 查看或用 `git diff --numstat` 重建。

|目录|新增|修改|范围与科学影响|
|---|---:|---:|---|
|根|1|2|kbatctl、README、.gitignore。默认只读，独立 job。无研究参数变化|
|configs|7|1|保留旧锁、新锁和三类配方/平台注册与示例。唯一变更的旧文件为 kbat1024/locks.json。未改 common、模型定义、三种 baseline 和评估的 JSON|
|src|2|3|新增 router_b.py、baseline/protocol_guard.py。execution.py 增加设备前核验。routing.py 变为适配器。loss.py 提取 frozen_teacher 并读取同一 Top-K/cap。涉及科学调用路径，保持计算和边界行为|
|portable|26|0|来源 0D。相对于 0D 非 pins 部分，调整 cli.py、workflow.py、supervise.py 以及 kbatctl 包装，保留原 freeze 的 PACKAGE 作为外部工具校验依据。未把资产纳入 Git|
|research|17|0|新 CLI、证据管理、快照、部署、三份 Stage 1 入口及 I-SDPO 增量构造。算法核来自历史源码，调度和环境有变化，科学默认值不变|
|tests|5|0|原始回执、组件、进程、管理、冻结合成测试。没有删除原断言|
|docs/integration|19|0|18 份说明与一份不含题目和输出的汇总证据|

锁的相对比较以 configs/research/baseline-v1.lock.json 与 configs/kbat1024/locks.json 为准。只改变 execution.py、loss.py、routing.py 三个源摘要，新增 native-b-v1.json、protocol_guard.py、router_b.py 三个锁项。历史协议文件没有被改写。

不可混同的来源包括上游演练的 92ec4ff、独立 I 的 bec386b、派生 revision、当前 Git commit 和设备验收的输入清单。来源及生成方式见 [来源](CODE_PROVENANCE.md)。[一致性](SCIENTIFIC_INVARIANCE_REPORT.md) 给出调用路径变化的验证边界。
