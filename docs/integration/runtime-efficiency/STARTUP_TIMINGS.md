# 启动与恢复时间分解

单位为秒。各行存在嵌套，不可直接合计。record 为归档字段或报告中的时间，derived 为算术推导，archive_estimate 为历史近似。unknown 和 not_separately_recorded 留空。对应私有 CSV 保存在本地验证目录。

|轮次|区间|秒|证据类型|口径|
|---|---|---:|---|---|
|R1|preflight|15.46|record|R1 report|
|R1|shm|348.96|record|R1 report|
|R1|gpu|34.39|record|R1 report|
|R1|nccl|29.15|record|R1 report|
|R1|gate_sum|427.96|derived|four stages|
|R1|heavy_sum|412.5|derived|shm+gpu+nccl incl nested preflight|
|R2|preflight|15.661|record|R2_STATS.stages|
|R2|shm|348.312|record|R2_STATS.stages|
|R2|gpu|34.494|record|R2_STATS.stages|
|R2|nccl|29.555|record|R2_STATS.stages|
|R2|gate_sum|428.022|derived|four stages|
|R2|heavy_sum|412.361|derived|shm+gpu+nccl incl nested preflight|
|R3|preflight|15.56|record|R3_STATS.stages|
|R3|shm|348.392|record|R3_STATS.stages|
|R3|gpu|37.207|record|R3_STATS.stages|
|R3|nccl|29.742|record|R3_STATS.stages|
|R3|gate_sum|430.901|derived|four stages|
|R3|heavy_sum|415.341|derived|shm+gpu+nccl incl nested preflight|
|R1-grpo|supervisor_to_batch|765|derived|17:07:20 to 17:20:05 UTC|
|R1-grpo|supervisor_to_prepare_pass|521|derived|17:07:20 to 17:16:01 UTC|
|R1-grpo|commit_to_reload_end|198|derived|17:25:06 to 17:28:24 UTC includes handoff|
|R1-grpo|eval_complete||unknown|timed out in prepare|
|R2-grpo|stage|680.753|record|R2_STATS stage inclusive|
|R2-grpo|r2-eval|663.3089|record|R2_STATS times|
|R2-m1|stage|1795.594|record|R2_STATS stage inclusive|
|R2-m1|bounded|1053.4927|record|R2_STATS times|
|R2-m1|reload|173.1528|record|R2_STATS times|
|R2-m1|eval|551.2679|record|R2_STATS times|
|R2-m1|bounded_to_ready|765|archive_estimate|R2 PERFORMANCE_AUDIT|
|R2-m1|eval_to_prepare_pass|399.7303|derived|R2_STATS epoch difference|
|R2-m1-f|stage|2034.718|record|R2_STATS stage inclusive|
|R2-m1-f|bounded|1440.6004|record|R2_STATS times|
|R2-m1-f|reload|173.8879|record|R2_STATS times|
|R2-m1-f|bounded_to_ready|776|archive_estimate|R2 PERFORMANCE_AUDIT|
|R2-m1-f|eval_to_prepare_pass|400.8728|derived|R2_STATS epoch difference|
|R2-m1-f|eval_failed_to_exit|402.9028|record|device handoff failed|
|R1-grpo|batch1|303.2396|record|VAST_PERF total|
|R2-m1|batch1|280.7502|record|VAST_PERF total|
|R2-m1-f|batch1|308.5514|record|VAST_PERF total|
|R2-m1-f|batch2|348.4279|record|VAST_PERF total|
|R3-m1-f|eval_only|690.173|record|R3_STATS|
|R3-isdpo-kbat|first|1027.603|record|includes 128 reused responses|
|R3-isdpo-kbat|second_failed|166.753|record|no physical generation|
|R4-isdpo-kbat|controller|1708.7376|record|independent elapsed|
|R4-isdpo-kbat|second|1689.978|record|independent stage|
|R4-isdpo-kbat|gate_sum||not_separately_recorded|no separate four-stage cohort|
|R4-isdpo-kbat|generation_s|239.0286|record|independent isd batch 2|
|R4-isdpo-kbat|scoring_wait_s|20.0108|record|independent isd batch 2|
|R4-isdpo-kbat|update_s|94.3746|record|independent isd batch 2|
|R4-isdpo-kbat|seconds|357.5562|record|independent isd batch 2|
|Lab|cold|569|derived|clean-after-r4 window|
|Lab|new|169|derived|clean-after-r4 window|
|Lab|upgrade|25|derived|clean-after-r4 window|
|Lab|delta|163|derived|clean-after-r4 window|
