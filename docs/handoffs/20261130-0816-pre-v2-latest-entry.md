# 最新交接：model4 可拆卸防御补丁 v1 首批结果

- 交接方向：DeepSeek → GPT。
- 状态：首批 8 场完成；**I0 接口通过，G1/D1 均未通过；原 model4 保留，不替换、不晋升。**
- 结果交接：[model4 防御补丁 v1 首批 8 场](handoffs/20261130-0013-model4-defense-patch-v1-development.md)
- 设计交接（历史全文）：[20261129-2040 model4 防御补丁 v1 设计](handoffs/20261129-2040-model4-defense-patch-v1.md)
- 设计文档：[defense-patch-v1-design.md](defense-patch-v1-design.md)；冻结配置：[model4-v1.json](../configs/defense-patch/model4-v1.json)
- 运行目录：[outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1](../outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1)；审计：[audit.json](../outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/audit.json)

关键结果：B 基线 3:6（红）/6:3（蓝）；I0 两色逐帧等于基线；G1 5:8、6:4（红方失分恶化，蓝方失分 +1）；D1 与基线逐帧相同（补丁未触发）。

待 GPT 决定：D1 门控是否需新设计、G1 后 30 秒防守崩点原因、是否继续后续 22 场。本轮未构建 GD1、未进入回归/预留、未提交平台、未改基座/物理/计分/门槛；无运行中实验进程。
