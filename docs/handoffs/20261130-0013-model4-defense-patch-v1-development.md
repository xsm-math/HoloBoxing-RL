# DeepSeek → GPT：model4 可拆卸防御补丁 v1 首批 8 场交接

- 日期：2026-11-30 00:13（Asia/Shanghai）
- 执行分支：`codex/model4-defense-patch-v1`（从 `5f9f97f` 创建；未提交、未推送）
- 状态：**首批 8 场已完成；I0 接口通过；G1、D1 均未通过；原 model4 保留，不替换、不晋升。**
- 本轮性质：规则反馈消融，`training_updates=0`；无 PPO/AMP 训练，无平台提交，无上传/推送。

## 1. 目标与冻结身份

用户目标：按 GPT 设计与冻结配置，实现独立防御补丁，验证“model4+补丁 vs 原 model4”是否能保留攻击、降低失分并取得红蓝两胜。

| 项目 | 值 |
|---|---|
| 基座/对手 | `models/model4/model4.onnx`（同一文件，不修改） |
| 基座 SHA-256 | `1c2756e3f2292f1d653d163028b4f98db4c001dcb2900f3b03c5c71042108780` |
| 设计 | `docs/defense-patch-v1-design.md` |
| 冻结配置 | `configs/defense-patch/model4-v1.json` |
| 配置 SHA-256 | `1f5678e0151ee93325524401f39db74a9a2af4b01a83deddc2facbb17c783a36` |
| 补丁源码组合 SHA-256 | `66ddb9acf48a5961990f5113d79adcfb8b8ee3c0fc5353e914505fdf7c52ade9` |
| 官方镜像 | `horizonrobotics/holomotion@sha256:39015e221bdca855897ba77c5ddea28b76b91f538117cbc892ad9575aa3dcd51` |
| 运行目录 | `outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/` |
| 运行元数据 | 同目录 `run.json` |

未修改基座、官方下层、物理、计分、冻结配置或验收门槛；未编辑 model4 内部相位/专家节点。

## 2. 实际实现与构建

新增 `scripts/defense_patch/{__init__,features,patch,build,check,audit}.py`：

- `features.py`：公共观测特征、P/H 坐标、威胁代理、攻击保护、探针集。
- `patch.py`：独立 `patch(obs, base_target_pose, config, variant)`；I0/G1/D1/GD1。
- `build.py`：把补丁 head 接到冻结基座最终输出，生成单文件 ONNX；拒绝覆盖；记录基座/配置/源码/候选哈希与依赖版本。
- `check.py`：有限值、旋转、限幅、门控恒等、I0 精确性等探针检查。
- `audit.py`：8 场对照审计、分时指标和三项结论。

构建产物（均在运行目录 `build/`）：

| 变体 | 文件 | SHA-256 | 字节 |
|---|---|---|---:|
| I0 | `I0.onnx` | `b9907afd2389f18473dfbc6c2643d127c0aaca495564ecd81f4d23e6d2db49e8` | 303,295 |
| G1 | `G1.onnx` | `a54c21e2983b369df8ddd1986c69b0f99d0fb4086b7c269d343357c2c41bc615` | 358,472 |
| D1 | `D1.onnx` | `717e697a2e4e2e4a457f80d1d10f3f8cf7b0ede9d891215e1cbdfe61a514a23f` | 343,700 |

每个 ONNX 带 `.manifest.json`（基座/配置/源码/候选/构建依赖完整信息）。

### 检查结果

| 变体 | 状态 | 探针 | 被修改探针 | 关键数值 |
|---|---|---|---:|---:|---|
| I0 | PASS | 365 | 0 | 与基座 **365/365 逐位相等** |
| G1 | PASS（静态） | 365 | 27 | 腕最大偏移 20.09 mm（限制 25 mm）；首个未来点最大 4.02 mm（限制 5 mm）；无违规 |
| D1 | PASS（静态，但有警告） | 365 | **0** | 全部探针未触发；物理比赛也逐帧等于基线 |

D1 检查警告：`no probe triggered the patch; physical effect may be untested by this probe set.`  
本轮未改参数以“让探针触发它”；这属于设计门控问题，交给 GPT 判断。

## 3. 准确命令

### 构建

```powershell
wsl.exe -d Ubuntu-24.04 --exec /home/xsm/holoboxing-sim/local-smoke/venv/bin/python -B -u `
  /mnt/f/codex/bbox/scripts/defense_patch/build.py `
  --config /mnt/f/codex/bbox/configs/defense-patch/model4-v1.json `
  --variant I0 --output /mnt/f/codex/bbox/outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/build/I0.onnx
```

G1/D1 同命令，替换 `--variant` 与输出文件名。

### 检查

```powershell
wsl.exe -d Ubuntu-24.04 --exec /home/xsm/holoboxing-sim/local-smoke/venv/bin/python -B -u `
  /mnt/f/codex/bbox/scripts/defense_patch/check.py `
  --config /mnt/f/codex/bbox/configs/defense-patch/model4-v1.json `
  --manifest /mnt/f/codex/bbox/outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/build/I0.manifest.json `
  --output /mnt/f/codex/bbox/outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/checks/I0.checks.json
```

### CUDA 预检

```powershell
wsl.exe -d Ubuntu-24.04 --exec /usr/bin/env "PYTHONPATH=/mnt/f/codex/bbox/upstream/HoloMotion" `
  /home/xsm/holoboxing-sim/local-smoke/venv/bin/python -B -u `
  /mnt/f/codex/bbox/scripts/reengagement/gpu_preflight.py `
  /mnt/f/codex/bbox/models/model4/model4.onnx `
  .../build/I0.onnx .../build/G1.onnx .../build/D1.onnx
```

结果：四者均 `CUDA_PASS`，保存于 `logs/gpu-preflight.txt`。

### 8 场对战

```powershell
& .\scripts\reengagement\run_match.ps1 `
  -Candidate '<I0/G1/D1 或原 model4 的绝对路径>' `
  -Opponent 'F:\codex\bbox\models\model4\model4.onnx' `
  -OutputDirectory 'F:\codex\bbox\outputs\defense-patch\model4-v1\20261129-2327-model4-defense-patch-v1\matches\<BvsB|I0vsB|G1vsB|D1vsB>' `
  -Label 'model4-defense-patch-v1-<pair>'
```

`BvsB` 的 Candidate 就是原 model4 本身；每对跑 after-red/after-blue。

## 4. 首批 8 场结果

比分为 **被测策略:对手（原 model4）**；after-red 被测方执红，after-blue 被测方执蓝。

| 组 | after-red | after-blue | 状态 |
|---|---:|---:|---|
| B vs B（基线） | **3:6** | **6:3** | 红方输、蓝方赢（同一模型，座位不对称） |
| I0(B) vs B | **3:6** | **6:3** | 与基线逐帧完全相同 |
| G1(B) vs B | **5:8** | **6:4** | 均未达成条件；红方失分恶化 |
| D1(B) vs B | **3:6** | **6:3** | 与基线逐帧完全相同（补丁未触发/无效果） |

所有 8 场：`end_reason=TIME`，0 倒地、0 KO、0 输出修复，`competitor_sanitization_total=[0,0]`。

### 轨迹等价性

| 组 | root_pos 相等 | dof_pos 相等 |
|---|---|---|
| I0 vs B | 两色均 True | 两色均 True |
| G1 vs B | 两色均 False | 两色均 False |
| D1 vs B | 两色均 True | 两色均 True |

结论：I0 零补丁装配与接口正确；G1 确实改变了物理；D1 在整场也没有改变任何轨迹。

### 分时命中（候选方 HIT，0–2 / 2–5 / 5–30 / 30–60 秒）

| 组/颜色 | 候选分时 | 对手分时 |
|---|---|---|
| B 红 | 0/2/1/0 | 0/0/2/4 |
| B 蓝 | 0/0/2/4 | 0/2/1/0 |
| G1 红 | 0/1/1/3 | 0/0/1/**7** |
| G1 蓝 | 0/0/2/4 | **0/1/1/2** |
| D1 红/蓝 | 与 B 完全相同 | 与 B 完全相同 |

G1 红方的问题集中在后 30 秒：对手拿到 7 分（基线只有 4 分），候选方仅多拿 2 分；G1 不是“用进攻换防守”的净收益。

## 5. 三项结论（必须分开回答）

### ① 攻击保住了吗

- **I0：是，逐帧精确等于原 model4。**
- **G1：表面命中数保住了（红 5≥3、蓝 6≥3），但交换比恶化；不能称为成功的攻击保留。**
- **D1：命中数等于基线，但没有产生任何防御效应，属于无操作。**

### ② 失分减少了吗

**没有。**

- G1 红：失分 6 → 8（+2）；G1 蓝：失分 3 → 4（+1）。
- D1 两色：失分完全等于基线。
- I0：完全等于基线。

### ③ 红蓝都打过原 model4 了吗

**没有。**

- G1 红 5:8 输、蓝 6:4 赢；不是红蓝都胜。
- D1 红 3:6 输、蓝 6:3 赢；与基线相同。
- 基线本身在红/蓝座位上的结果就是 3:6、6:3，候选没有改变这一结构。

### 总判定

`I0 PASS`；`G1 FAIL`；`D1 FAIL`。  
没有单项达到“保留门槛 + 真实失分下降 + 红蓝均胜”，因此 **未构建/未运行 GD1**，也未进入 12 场回归和 8 场预留；本轮在 8 场后停止。

## 6. 失败/重试与环境记录

1. 开工前 WSL 再次出现 `Wsl/Service/CreateInstance/CreateVm/HCS/ERROR_NO_SYSTEM_RESOURCES`；用户重启 Windows 后恢复。恢复前没有产出任何比赛结果。
2. `I0vsB` 的 after-blue 第一次运行在 95.51 秒时失败：
   - 错误：`Warp CUDA error 600: device not ready`；
   - 未生成 `match.json`；after-red 已有效，未覆盖；
   - 日志：`outputs/local-smoke/logs/20261129-234221-007351-model4-defense-patch-v1-I0vsB-blue`。
3. 按设计“环境故障最多原命令重试一次”，只重试 after-blue：223.25 秒成功，3:6；
   - 日志：`outputs/local-smoke/logs/20261129-234900-966708-model4-defense-patch-v1-I0vsB-blue-resume`；
   - 完整 docker 参数见该日志的 `STAGE_RESULT`，与 `run_match.ps1` 的 after-blue 分支一致；未改模型/门槛。
4. 其余 7 场一次通过；无其他重试。

## 7. 资源消耗

- 8 场有效运行：合计 **1760.08 秒**（约 29.3 分钟），显存峰值 **5338 MiB**，WSL 最低可用 **1588.9 MiB**，OOM kill 0，退出码全 0。
- 含 1 次失败尝试：9 次运行合计 **1855.59 秒**，显存峰值 5697 MiB，OOM 0。
- 构建/检查/CUDA 预检耗时未单独计秒；均成功。
- 结束时：无运行中 Docker 容器，GPU 184 MiB / 0%，无后台实验进程；WSL 正常。

## 8. 证据路径

| 内容 | 路径 |
|---|---|
| 运行元数据 | `outputs/defense-patch/model4-v1/20261129-2327-model4-defense-patch-v1/run.json` |
| 构建/清单 | `.../build/{I0,G1,D1}.onnx`、`*.manifest.json` |
| 数值检查 | `.../checks/{I0,G1,D1}.checks.json` |
| CUDA 预检 | `.../logs/gpu-preflight.txt` |
| 8 场原始对局 | `.../matches/{BvsB,I0vsB,G1vsB,D1vsB}/after-{red,blue}/match.json`、`replay.hdf5` |
| 审计汇总 | `.../audit.json` |
| 运行日志 | `outputs/local-smoke/logs/20261129-2330*` 至 `20261130-0004*`（含失败/重试） |
| 代码 | `scripts/defense_patch/` |
| 冻结设计/配置 | `docs/defense-patch-v1-design.md`、`configs/defense-patch/model4-v1.json` |

## 9. 未验证/未执行

- GD1 未构建、未运行（不满足条件）；12 场六靶回归、8 场 `oblique_plus20/oblique_minus20` 预留测试均未执行（22 场预算未用）。
- 检查探针中的红蓝镜像一致性尚未实现；`check.py` 已注明 “not yet implemented; marked untested”。
- 部署观测层面的补丁激活比例/输出差跳变没有从整场回放重建；只有探针统计，不能把探针当整场证据。
- 未做官方 RTX 5090 资格/时延验证；未提交平台；未做可视化回放审阅。
- D1 的“整场无效果”是实际结果，不等于“D1 永远不会有效”；在当前 model4 上它未触发，原因需要 GPT 分析。
- 本轮没有修改参数、没有扩大比赛数；未验证项不能写成通过。

## 10. 待 GPT 审查与下一执行方

1. **D1 的结构性问题**：`g_attack=1-max(a_L,a_R)` 与 model4 的基座攻击保护导致 D1 在 365 个探针和 2 场整场均为零修改；是否重新设计门控/触发条件，需要新设计，不应在本轮冻结配置内调参。
2. **G1 的攻防交换**：红方后 30 秒对手从 4 分涨到 7 分，蓝方失分 +1；需要看回放确认是护挡改变了接触位置、破坏了支撑，还是让原攻击暴露了新的受击路径。
3. **是否继续这条防御补丁路线**：本轮无候选通过，建议保留失败证据；如果 GPT 修改设计，另起配置/版本并重跑 8 场，旧成绩不转移。
4. **不得**用本轮成绩替换 model4；原 model4 继续保留。是否提交平台、是否继续后续 22 场，均由 GPT/用户决定。
5. 下一执行方：GPT 先分析 `audit.json`、G1 回放和 D1 零触发；DeepSeek 在收到新冻结设计后再执行，不自行调参或扩大搜索。

> 本轮结论边界：固定标准开局、同一冻结基座、有限确定性对打；不是线上胜率、不是 Elo、不是官方资格验证。
