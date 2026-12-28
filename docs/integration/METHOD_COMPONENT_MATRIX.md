# 冻结组件矩阵

配置指可选择已核验配方。函数实验只代表 CPU 核心可做单变量测试，不代表可用原名正式训练。

|组件|GRPO-only|M1|M1-F|I-SDPO|独立模块|可配置|独立消融|CPU 覆盖|
|---|---|---|---|---|---|---|---|---|
|Reward|Native-Minimal|同|同|同|是|锁 0.8.0|否|三路 fixture、已提交回执|
|Router|B/1|B/1|B/1|B/1|是|版本锁|需新版本|全排列及历史回放|
|GRPO|标准化、参考项|同|同|仅中心化、无参考项|分两种|按方法|否|数值及回放|
|Distillation Loss|无|OPSD|OPSD|SDPO|分两种|按方法|可比较整臂|数值、梯度|
|Teacher|无蒸馏|B0+解答|B0+解答|EMA+解答|部分|按方法|否|prompt/状态，不含真模型前向|
|EMA|无|无|无|新权重 0.05|部分|正式锁|CPU alpha|小状态与更新|
|KL direction|无蒸馏|Reverse|Forward|各半|是|M1 / M1-F|两臂方向对照|数值、梯度|
|Top-K|无蒸馏|128|128|128|部分|正式锁|CPU OPSD k|支持集与扰动|
|KL cap|无蒸馏|0.06|0.06|无|是|正式锁|CPU OPSD cap|逐项截断|
|Importance Sampling|无 SDPO IS|同|同|上界 2|部分|正式锁|CPU 上界|权重与梯度|
|Entropy weighting|无|无|无|exp(−H)|部分|正式锁|CPU beta|全局均值、扰动|
|Epoch|1|1|1|1|否|锁|否|固定计划|
|History state|只读|只读|只读|只读，两批|导出器|无在线输入|否|已保存的实际行|

GRPO-only 的“无蒸馏”并不排除 GRPO reference KL。两类方法之间的对照可能同时改变多项条件，需要逐字段核实。详见 [消融界限](ABLATION_CAPABILITY.md)。
