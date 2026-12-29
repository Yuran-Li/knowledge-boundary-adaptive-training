> **历史协议**　涉及 Numina、461、Phase 0–7、旧 `tools/` 或旧 `src/` 的源码和命令，均以[独立恢复的原树](HISTORICAL_INDEX.md)为根。当前五法操作见[首页](../README.md)。

# 私有科研仓库的依赖边界

## 随历史归档分发的材料

许可和来源声明也保留在当前仓库。以下路径相对 `experiments/numina15_boundary_r2/`。本项目其他源码未统一授予外部使用许可。历史模板中的研究结论允许保留在本人私有仓库。

|文件|来源与修改|随附许可|
|---|---|---|
|`configs/rlvr_pilot.yaml`、`configs/rlvr_smoke.yaml`|沿用 CURE/verl 的 PPO 配置结构，包括 `verl/trainer/config/_generated_ppo_trainer.yaml` 的字段。实验参数与路径有改动|Apache-2.0|
|`configs/sft_pilot.yaml`、`configs/sft_smoke.yaml`|按 CURE/verl 的 `verl/trainer/config/sft_trainer.yaml` 派生配置处理。修改了训练设置和路径|Apache-2.0|
|`guidance_learning_pilot/phase4b_boundary_dynamics/prepare.py`|本项目编写的运行时补丁生成器，含用于匹配外部源文件的短上下文。更改末批、成员校验及微批拆分。未包含生成后的框架|匹配片段按 Apache-2.0 处理|

核对来源为 [RUCBM/CURE](https://github.com/RUCBM/CURE) 的本地版本 `a8e6f0be9dab7ceaaec67a41d84239365eef65c2`。保留 [许可证全文](../LICENSES/Apache-2.0.txt) 和 [上游 NOTICE](../LICENSES/CURE-NOTICE.txt)。本次为四份配置补充注释，解析后的取值未变。最初两次提交中的相应文件也按此归属处理。该来源是可复核的本机版本，不据此断言所有历史任务均使用此提交。

## 必须独立准备的材料

- 已修改的 CURE 和 Policy-As-GenVerifier 工作树、第三方发行包、模型、数据、答案修订、历史缓存、训练断点及私有配置均不随仓库提供。未确认的本地第三方改动不分发。不要将旧环境的 site-packages 或其他研究项目复制进本仓库。
- Shared R1、C2、D2 的训练器使用项目内的 PyTorch 和 LoRA 实现，无需把旧 verl 源码写入 PYTHONPATH。阶段间调用还需要 Phase 2 的 settings、train、sampler，Phase 4B 的 evaluate4b 和 common4b，R2 scripts 下的 prompt、reward、verify_worker、k8、dynamic_k8 及根目录 src。GPU 和多进程行为需在目标机器另行验收。
- 历史 Phase 4B 与旧标准训练使用外部框架。可在仓库外克隆 CURE 并检出上面的版本。另一个本机 editable 安装来自有访问权限的 `Yuran-Li/PAG-reproduction`，基准提交 `a3a9282de62f38b27609871e9f44606ddc25a6e9`。按对应版本文档在独立环境安装。在获准的本机归档中恢复修改并比对摘要，详见 [环境说明](environment.md)。上游干净检出不能代替本地修改。缺失补丁或原审批记录时不要运行这些旧入口。
- 在新机按 `configs/paths.example.env` 填写忽略的本机配置。KBAT_HISTORY 按原有层次只读挂载必要资源。KBAT_SHARED_R1 指向完整断点，KBAT_RUNS 指向两个代码树以外的新目录。两套校验所需的本机资源见 [实验说明](experiments.md)。

## Phase 5A、5B、6A 评分器

Numina 的训练经 trainer5 → reward → verify_worker，独立评估经 evaluation5 → grade_numina5 → verify_worker。两者均在独立解释器中将 KBAT_VERIFIER 放到首位，要求 **0.8.0**。Omni-MATH Validation 经 evaluation5 → math_regrade → math_grade，在 KBAT_OMNI_GRADER 配置内的 math_verify_python 运行，使用该解释器默认的 **0.9.0**。D2 的边界检测仅提取现有 boxed 解析函数。不要用训练主解释器显示的版本推断子进程实际使用的版本。

|用途|官方 PyPI wheel SHA-256|本机安装 RECORD SHA-256|
|---|---|---|
|Numina 0.8.0| `31ca651296d817a9bb3fd58ca1fd0d192dcea709b1e5ecf2d0a4514c16f89087` | `771e5a3e1798100c7ee97a3677b6fa32a757f97a239d1336320ca7276ba97c62` |
|Omni 0.9.0| `3703e7c4885354027fa84409d762a596a2906d1fd4deb78361876bd905a76194` | `9279833d167af15fccdb17ad2d6c105de5de522e176c11699aa79ebf660efc03` |

证据来自三阶段原始调用链、Numina 的审批记录、本机两个真实导入路径及官方 wheel 的逐文件比对。两版均核对了 12 个非 RECORD 文件和安装记录内 14 个带哈希的文件。未重新评分历史轨迹。Omni 未找到逐次运行保存的原始 wheel 摘要，表中是当前已核实与实际安装内容一致的官方发行包，不能证明每次历史调用时的安装字节。

新服务器可用专用 Python 3.10 评分环境，另为 0.8.0 准备空目录。以下为依赖恢复示例，只在新环境执行。先通过 PyPI 获取 [0.8.0](https://pypi.org/project/math-verify/0.8.0/#files) 和 [0.9.0](https://pypi.org/project/math-verify/0.9.0/#files) 的 wheel，在仓库外执行 sha256sum 并与上表核对。安装时使用对应 wheel 的本地绝对路径。依赖版本也应保持分离。

```bash
"$KBAT_VERIFY_PYTHON" -m pip install "$WHEEL_090" latex2sympy2-extended==1.11.0 antlr4-python3-runtime==4.9.3 sympy==1.14.0 mpmath==1.3.0
"$KBAT_VERIFY_PYTHON" -m pip install --target "$KBAT_VERIFIER" "$WHEEL_080" latex2sympy2-extended==1.10.2 antlr4-python3-runtime==4.13.2 sympy==1.14.0 mpmath==1.3.0
```

Omni 的本机运行配置中 math_verify_python 需指向已准备的 0.9.0 解释器。跨机路径变更只写本机副本。加载可信配置后在仓库根离线复核。

```bash
source configs/paths.local.env
unset PYTHONPATH PYTHONHOME
"$KBAT_PYTHON" -IB tools/verify_distributions.py
```

[发行包锁定清单](../configs/math_verify.lock.json) 只含文件名与摘要。程序拒绝版本、来源或 wheel 内容不匹配，校验本机 RECORD 的文件摘要。不同安装器可生成不同 RECORD，工具单独报告该差异。本机的 Numina RECORD 与原批准摘要完全一致。保留原有预检及其已记录的单项例外，不更改评分器或接受规则。
