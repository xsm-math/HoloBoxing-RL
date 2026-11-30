# 实验性防御补丁候选：G2 / S2

请先阅读[使用说明与GPT接手建议](../../docs/defense-patch-sharing.md)。两个ONNX已内含冻结model4和补丁，输入obs[1,1097]、输出target_pose[1,225]，不需要也不能再次叠加基座。

| 候选 | 红方 | 蓝方 | 状态 |
| --- | --- | --- | --- |
| G2 | 7:4 | 6:5 | 蓝侧失分比基线增加2，FAIL |
| S2 | 6:2 | 6:5 | 蓝侧失分比基线增加2，FAIL |

只在固定标准开局对原model4测过；无独立预留验证。不是已通过验收的升级版，不替换相邻的正式model4。文件哈希见[分享清单](../../results/defense-patch-v2/publication.json)。
