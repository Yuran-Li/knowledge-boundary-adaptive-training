# 源码与证据来源

本次在 2026-12-28（Toronto）核验。正式仓库为 GitHub 私库 `Yuran-Li/knowledge-boundary-adaptive-training`。仅核对本地配置和已有远端跟踪引用，未联网。默认入口仍在生产 main，本分支独立开发。

| 角色 | Git / 文件身份 | 取舍 |
|---|---|---|
| 正式 main、已有 origin/main | `92ec4ff0b90fe65f2336efc46e64b637d283abff` | 本分支祖先。原处只有未跟踪的 codex_command/。保留 v1.0、v1.1、v2.0-cpu-verified 和 pre-management 既有标签 |
| Qwen 正式历史 | `790bdd86af9537214a1dbbd985438f471fe6bd00` | 从项目 protocol、各臂 plan 和提交回执核对。项目名 qwen1024-phase2-native-minimal-b-g8-8k-level1-v1 |
| Gemma 正式历史 | `326d221f540d73b921a35099b9f27c95313623d4` | gemma3-4b-it-1024-p1-native-minimal-b-g8-8k-level1-v1，保留文本转换权重和原 imports 冻结检查 |
| I-SDPO 独立 Git | `bec386bd9788baa42a89adc07d25fe13f279adf0` | exp/isdpo-bikl，干净。基于 790bdd8 后两次提交，共 10 文件 +469/−45。研究实现和控制器有独立身份 |
| platform/stage0c | `f68049514a4aac61e794399d3642563a54ccdd9f` | 相对正式祖先 23 文件 +7257，含部署身份资源，未改正式算法 |
| platform/stage0d | `9040992cb918f9f553a6f312039c6e90d0b8e01e` | 0C 后 17 文件 +1569/−17。按 Git archive 引入 portable 的非 pins 部分。两个迁移开发树均干净 |
| Stage 1 | SHA256SUMS 的 SHA256 为 `61ce502c8b5c1c6c6ace8e55c3b7e2ec5800a05ecc1b59f592418720d1b1524c` | 保留整个稳定层。与 0D 相比，外层 portable 的清单、cli、derive、foundation、hardware、job、workflow、vendor/gpu_probe 不同，并增加 shared_gate、vendor/probe_extra。六批控制器仅用这一配套版本 |
| 新整合 | `integration/portable-research` | 共同源码 commit 可用 git rev-parse HEAD 核对。`9979f61` 提取正式判分与路由边界，`c0dfda3` 接入跨机调度，`1b8325b` 隔离 Git 和完善回归。最终源码的完整对象号见交付目录的版本文件 |

## 哪些文件参与执行

- `src/kbat/baseline` 承担两个模型的正式三种方法，`src/kbat/router_b.py` 和 `baseline/native.py` 是整合后的共同决策实现。`configs/research/baseline-v1.lock.json` 留存原实现锁，仅用于考古。
- `portable/PACKAGE.sha256` 是**上游 0D 的验真依据**。原始 pins、原 I-SDPO 的 Git 对象和经过验证的训练输入从离线层恢复，避免把历史项目和数据提交到 Git。分支内 portable 的修改单独用 Git 快照绑定。请使用顶层 `./kbatctl`。原工具保留在恢复根的 `tools/portable/kbatctl`。
- `research/stage1` 保存三个原始入口用于核对。运行时按清单从传输层调用，不能把外层 Stage 1 的工具和内层 0D 工具互换。原 Qwen 固定包的代码身份仍为 92ec4ff。
- `research/isdpo/build.py` 在独立新副本上从 bec386b 复原，使用 Git 对象和受限增量安装接口，仅生成 bikl.py、g8.py、phase1_routing.py 三个变更。原 controller、原受保护目录不执行。当前派生提交 `688dbade554ef9d72b8de20867db45fe8f8880d0`，增量 23,737 B，SHA256 `95c8477bee56a2d1acc322455450caa11dce964dbf667da3090419990464ceeb`。这是派生源码身份，和顶层提交分别记录。
- `research/isdpo/adapter.py` 在生成新 inputs.lock 前完成部署绑定。保留历史 reward pin、路径翻译校验及隔离，训练评分调用共享 Native-Minimal。注册独立包名避免被旧源码树同名 src.kbat 遮蔽。Lab 标签仅影响设备资格，Vast 要求八张同型号 L40S 或 RTX 6000 Ada Generation。首次独立研究需恢复 fresh 闭包。这里不接续旧 Lab 作业。

## 保护范围

16:26 Toronto 的只读检查发现 kbat-rq1-handoff-all-v2-parallel.service 活跃。I-SDPO 的 STATUS 为 PAUSED，两批两次更新，state-002.pt 摘要 `d4ec30abd1417d98acf23cf7c1275a2244ecc96ea7f3302e78e54ec65268fbc8`。这是当时的回执状态，不代表设备空闲。未查询 GPU、排队、唤醒或切换其他工作树，未覆盖旧控制器或回执。所有演练在新的、外置的验证目录里完成。
