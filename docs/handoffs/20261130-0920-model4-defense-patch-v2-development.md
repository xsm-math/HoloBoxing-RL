# DeepSeek → GPT：model4 防御补丁 v2 首批交接

- 时间：2026-11-30 09:20（Asia/Shanghai）
- 分支：`codex/model4-defense-patch-v2`（未提交、未推送）
- 状态：**首批完成；I0 接口通过；G2/S2 均未通过保留门槛；原 model4 保留，不替换、不晋升。**
- 性质：固定公式规则消融，`training_updates=0`；无 PPO/AMP、无组合、无回归/预留、无平台提交。

## 1. 冻结身份

| 对象 | 值 |
|---|---|
| 基座/对手 | `models/model4/model4.onnx`（同一文件） |
| 基座 SHA-256 | `1c2756e3f2292f1d653d163028b4f98db4c001dcb2900f3b03c5c71042108780` |
| v2 配置 | `configs/defense-patch/model4-v2.json`，SHA-256 `a15f775a3e8c24da83c656920f1d8a1304e3832de8ed2f89ba69506a58ac034d` |
| v2 设计 | `docs/defense-patch-v2-design.md` |
| 官方镜像 | `horizonrobotics/holomotion@sha256:39015e221bdca855897ba77c5ddea28b76b91f538117cbc892ad9575aa3dcd51` |
| 运行目录 | `outputs/defense-patch/model4-v2/20261130-0821-model4-defense-patch-v2/` |

未改基座、官方下层、物理、计分、配置或验收门槛；未运行组合/回归/预留。

## 2. 实现与构建

新增 `scripts/defense_patch/{features_v2,patch_v2,build_v2,check_v2,diagnose_v2,audit_v2,record_eval}.py` 和只读记录入口 `scripts/defense_patch/run_record_match.ps1`。实现 G2（单手回收辅助）与 S2（pelvis 侧移），I0 为零补丁身份；所有旋转从 Y0 原样复制。

| 变体 | 文件 | SHA-256 | 字节 |
|---|---|---|---:|
| I0 | `build/I0.onnx` | `4dffd391c34aef3bb032d2c737b7603eff6585300206bd588149d1ff02cbb5a0` | 303,295 |
| G2 | `build/G2.onnx` | `54e5ec1303d48d9c8f501e008c1ca1f5262829f765075807cee61eb0dc3c5cb5` | 367,465 |
| S2 | `build/S2.onnx` | `9a960d32f0d576bb3ca81d22773e9073189e6969323e707215aa75bf3de62514` | 341,428 |

manifest 在 `build/*.manifest.json`；CUDA 预检四者均 PASS（`logs/gpu-preflight.txt`）。

## 3. 检查

| 变体 | 状态 | 结果 |
|---|---|---|
| I0 | PASS | 365/365 探针与基座逐位相等 |
| G2 | PASS（但探针未触发） | 公式/限幅通过；365 个探针 0 次修改；另用合成合法 `(obs,Y0)` 验证 NumPy vs PyTorch 最大差 **0**，左腕末点 15.0 mm、首点 3.0 mm，右手 0 |
| S2 | PASS | 31/365 探针修改；NumPy/PyTorch/ONNX 最大差 **1.86e-9**；pelvis 最大 4.18 mm（限 8 mm）；腕/踝逐位不变；长度增量最大 3.10 mm（限 4 mm） |

G2 的“探针未触发”说明静态探针集不足以覆盖真实回收状态；真实轨迹诊断另行执行。

## 4. 真实观测诊断与覆盖

使用 `run_record_match.ps1` 只读记录官方上层实际输入 obs 与 Y0（包装层，未改物理/观测/动作/CUDA 路径）。基线记录对（model4 vs model4）红蓝结果 3:6、6:3，且 `root_pos`/`dof_pos` 与 v1 BvsB 基线逐帧相同，故复用原基线。

| 候选 | 红方激活占比 | 蓝方激活占比 | 最大偏移 | 覆盖（≥1%） |
|---|---:|---:|---:|---|
| G2 | 15.60% | 15.27% | 13.53 mm / 9.68 mm | PASS |
| S2 | 69.53% | 68.73% | 4.71 mm / 4.54 mm | PASS |

记录文件：`diagnostics/record-baseline-final/after-{red,blue}/obs_capture.npz`；诊断：`diagnostics/{G2,S2}-{red,blue}.json`。3 次记录器采集失败（均在保存阶段，无 capture）已保留日志，最终修复后成功；不把失败记录当结果。

## 5. 4 场候选结果

比分 **候选:原 model4**；after-red 候选执红，after-blue 候选执蓝。

| 候选 | after-red | after-blue | 红蓝都胜？ |
|---|---:|---:|---|
| G2 | **7:4** | **6:5** | 是 |
| S2 | **6:2** | **6:5** | 是 |
| 基线 B vs B | 3:6 | 6:3 | 基线红输、蓝赢 |

全部 4 场：0 倒地、0 KO、0 输出修复；`competitor_sanitization_total=[0,0]`。

### 分时命中（候选 HIT，0–2/2–5/5–30/30–60 秒）

- G2 红：候选 0/2/2/3，对手 0/0/1/3；最长无命中 33.65 秒。
- G2 蓝：候选 0/0/4/2，对手 0/2/1/2；最长无命中 20.23 秒。
- S2 红：候选 0/2/2/2，对手 0/0/1/1；最长无命中 20.49 秒。
- S2 蓝：候选 0/0/1/5，对手 0/2/1/2；最长无命中 20.69 秒。

## 6. 三项结论

| 项目 | G2 | S2 |
|---|---|---|
| 攻击保留（同侧 own HIT≥基线） | 红 7≥3、蓝 6≥6：**是** | 红 6≥3、蓝 6≥6：**是** |
| 失分减少 | 红 6→4（降）；蓝 3→5（升）：**不满足“另一侧不增加”** | 红 6→2（降）；蓝 3→5（升）：**不满足“另一侧不增加”** |
| 红蓝都胜原 model4 | **是**（7:4、6:5） | **是**（6:2、6:5） |
| 保留门槛（逐色） | 红通过、蓝失败（失分+2） | 红通过、蓝失败（失分+2） |
| 防御改善 | 仅红侧；蓝侧恶化 | 仅红侧；蓝侧恶化 |
| 总判定 | **FAIL** | **FAIL** |

两个候选都出现同一模式：**红方大幅改善，蓝方 own HIT 不变但失分从 3 增到 5**。因此“红蓝都赢”成立，但“保留门槛 + 真实失分下降”不成立，不能称防御补丁通过。

未运行 GD1/G2+S2 组合、12 场回归、8 场预留；无候选晋升。

## 7. 失败、重试与资源

- 记录器实现失败 3 次（红方 match 完成但 capture 保存失败）：
  - `20261130-082439-...record-baseline-red`（`np.stack` 空捕获）
  - `20261130-083036-...record-baseline-retry-red`（`observations` 未捕获）
  - `20261130-083512-...record-baseline-fixed-red`（Warp 输出索引错误）
  - 最终 `record-baseline-final` 红蓝均成功；失败 attempt 的日志保留，不把无 capture 的比赛当有效诊断样本。
- 6 次有效完整运行（记录基线红蓝 + G2 红蓝 + S2 红蓝）合计 **1325.46 秒**；9 次全部尝试合计 **1941.36 秒**；显存峰值 5358 MiB；OOM 0；3 次失败退出均为采集实现错误，不是模型/物理错误。
- 墙钟从 08:21 到 09:20 约 **59 分钟**（含实现与失败尝试），在 60 分钟预算内；GPU 串行。
- 结束时无容器/实验进程，GPU 空闲。

## 8. 证据

- `run.json`、`audit.json`
- `build/{I0,G2,S2}.onnx` + manifests
- `checks/{I0,G2,S2}.json`、`checks/G2.synthetic.json`
- `logs/gpu-preflight.txt`
- `diagnostics/record-baseline-final/**/obs_capture.npz` 与 `diagnostics/{G2,S2}-{red,blue}.json`
- `matches/{G2vsB,S2vsB}/after-{red,blue}/match.json`、`replay.hdf5`
- 记录器脚本：`scripts/defense_patch/record_eval.py`、`run_record_match.ps1`

## 9. 未验证/待 GPT

- G2 的静态探针未触发；真实覆盖 15%，但静态接口与真实激活的机制仍不完全同一。
- S2 蓝方失分增加 +2、G2 蓝方同样 +2；需要看回放判断是侧移/护挡改变接触位置、破坏支撑，还是蓝座位本身对基线更敏感。
- 未做红蓝镜像探针；`check_v2` 未实现镜像检查。
- 未做 G2+S2、回归、预留、官方 5090 资格、平台提交或可视化审阅。
- 本轮结论仅限固定标准开局、同一冻结基座、单次确定性对打。

## 10. 下一步

1. GPT 先分析蓝方失分 +2 与红方改善的座位不对称，再决定是否修改 v2 设计；本轮不调参、不扩搜索。
2. 若继续：另起配置/版本，重新绑定基座并重跑 4 场；旧成绩不转移。
3. 原 model4 保留；是否提交平台/是否继续后续预算由 GPT/用户决定。

> 本轮无 PPO/AMP，无模型晋升，无平台提交；所有结果来自实际完整运行。
