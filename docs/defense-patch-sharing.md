# 给合作者及其 GPT：可拆卸防御补丁 v2

2026-11-30。此分享以 `5bd5ec1a45bb7e29e75e654cd944b0f9cb540bd5` 为基点，只新增文件。原攻击模型、原发布文档、训练代码、底层控制器和默认入口均不修改。合并前也可在独立工作树研究本分支。

**状态：实验候选，不是通过验收的升级版。** G2/S2 在本机标准开局的红蓝完整物理比赛均获胜，但蓝方失分由3增加到5，未通过逐侧防御保留门槛。没有PPO/AMP更新，没有独立预留/泛化验证。请勿自动替换 `models/model4/model4.onnx` 或正式提交模型。

## 1. 接手先看这些

1. 本文：接入边界、命令、限制和升级流程。
2. [实际执行交接](handoffs/20261130-0920-model4-defense-patch-v2-development.md)。
3. [GPT结果分析及下一步建议](handoffs/20261130-0925-model4-defense-patch-v2-review.md)。
4. [完整数学设计](defense-patch-v2-design.md)、[固定配置](../configs/defense-patch/model4-v2.json)、[源码](../scripts/defense_patch/patch_v2.py)。
5. [可机读结果](../results/defense-patch-v2/audit.json)、[分享清单与哈希](../results/defense-patch-v2/publication.json)。

历史设计里的“待实现”是当时状态，冻结配置不追溯改写；当前已实现范围和缺口以实际执行交接为准。历史交接包含本机绝对路径和未分享的大文件位置，不能视作接收方已有文件。

## 2. 模块与结果

```text
合法 obs [1,1097] → 冻结攻击模型 B → 原目标 Y0 [1,225]
          obs + Y0 → 独立补丁 G2 或 S2 → 修正目标 Y
          Y → 原官方冻结底层 → 官方物理和计分
```

- G2：仅在自身当前与基座未来计划均收拳时，辅助一手回护；100ms目标偏移上限15mm。
- S2：小幅横移pelvis；原腕、踝目标和所有旋转不改；100ms上限8mm，额外长度增加≤4mm。
- 原攻击模型始终工作，不进行前后半场攻防切换。禁用补丁直接返回Y0。
- 输入只能来自官方obs和基座最终输出；没有新增相机、对手历史、速度、隐藏状态或外部记忆。
- 单文件ONNX中包含冻结基座和修正图，便于满足官方接口；源代码与配置独立，升级时重新装配。

| 被测策略 | 执红：自身:对手 | 执蓝：自身:对手 | 判定 |
| --- | --- | --- | --- |
| 原model4 | 3:6 | 6:3 | 同侧基线 |
| G2 | 7:4 | 6:5 | 红蓝都赢，蓝失分+2，完整门槛FAIL |
| S2 | 6:2 | 6:5 | 红蓝都赢，蓝失分+2，完整门槛FAIL |

蓝方首次命中：原5.040s，G2为7.275s，S2为20.690s。全场得分相同不等于攻击节奏完整保留。蓝方后30s基线4:0、G2为2:2、S2为5:2。

本次分享的候选来自原运行，未重新导出：

| 对象 | SHA-256 |
| --- | --- |
| 原model4 | `1c2756e3f2292f1d653d163028b4f98db4c001dcb2900f3b03c5c71042108780` |
| [G2.onnx](../models/experimental-defense-patch-v2/G2.onnx) | `54e5ec1303d48d9c8f501e008c1ca1f5262829f765075807cee61eb0dc3c5cb5` |
| [S2.onnx](../models/experimental-defense-patch-v2/S2.onnx) | `9a960d32f0d576bb3ca81d22773e9073189e6969323e707215aa75bf3de62514` |

这些文件已内含model4，不要把G2/S2再当基座重复叠加补丁。回退使用原model4文件。

## 3. 文件和依赖边界

- `scripts/defense_patch/`：v1/v2研究代码。v2使用 `features_v2.py`、`patch_v2.py`、`build_v2.py`、`check_v2.py`、`diagnose_v2.py`、`audit_v2.py`。
- v2复用v1的探针和审计函数；v1文件保留用于历史对照。**旧GD1组合存在已知偏移/绝对位置错误，不要执行该分支。G2+S2尚未实现或验证。**
- `scripts/reengagement/build_policies.py`：复用现有ONNX装配函数 `export`；其中其他历史策略不是本分享推荐模型，不要执行其默认main来构建无关策略。
- `scripts/reengagement/{run_match.ps1,eval_with_cache.py,gpu_preflight.py}` 与 `run_record_match.ps1/record_eval.py`：原环境评测/记录入口。
- `results/defense-patch-v2/`：原审计JSON及本次文件清单。未上传整场原始JSON、HDF5回放、obs缓存、私有SMPL、仿真资产或冻结底层权重。因此摘要可读，逐帧独立复核需原作者共享获授权材料或接收方重跑。

官方子模块提交为 `f52dd81ae935a828b0296f5ee0f833beb7378bf0`。已记录构建环境：Python3.11.18、NumPy2.2.6、PyTorch2.9.1+cu128、ONNX1.18.0、ONNX Runtime1.22.0。CUDA比赛使用固定官方镜像，普通CPU ONNX检查不能替代CUDA资格或完整物理验证。

不另装框架；优先使用接收方已有官方环境。资产与环境准备见仓库既有[最小仿真复现](最小仿真复现.md)，不在本分享中改写。

## 4. 使用与重建

以下从仓库根目录、已有依赖的Python环境执行。先初始化仓库指定的官方子模块；已有完整检出则不重复下载：

```bash
git submodule update --init upstream/HoloMotion
python scripts/defense_patch/build_v2.py --help
python scripts/defense_patch/check_v2.py --help
```

新建唯一输出目录，再分别构建I0、G2、S2；下面以G2示例，构建器拒绝覆盖文件：

```bash
python scripts/defense_patch/build_v2.py \
  --config configs/defense-patch/model4-v2.json \
  --variant G2 --output outputs/defense-patch/local-review/build/G2.onnx
python scripts/defense_patch/check_v2.py \
  --config configs/defense-patch/model4-v2.json \
  --manifest outputs/defense-patch/local-review/build/G2.manifest.json \
  --output outputs/defense-patch/local-review/checks/G2.json
```

先检查I0零补丁等价，G2/S2检查通过后才能开始比赛。重建SHA可能因依赖和导出序列化不同变化；记录新SHA和数值对照，不能直接继承已发布二进制的成绩。`check_v2` 的已知覆盖缺口包括镜像检查未实现、G2原365探针零触发；检查PASS不代表全部设计要求已验证。

评测包装脚本当前绑定原作者的 `F:\codex\bbox`、WSL发行版、Python路径及缓存目录，**不是任意电脑上开箱即用的比赛脚本**。接收方GPT应在自己的独立分支适配这些路径，保留镜像摘要、资源校验、CUDA与官方评测调用，记录适配差异。必须先准备有来源且校验一致的底层缓存与资产，不能创建空缓存蒙混运行。

在原环境准备齐全时，实际比赛入口如下，每次自动串行运行候选执红、执蓝两场：

```powershell
& .\scripts\reengagement\run_match.ps1 `
  -Candidate 'F:\codex\bbox\models\experimental-defense-patch-v2\G2.onnx' `
  -Opponent 'F:\codex\bbox\models\model4\model4.onnx' `
  -OutputDirectory 'F:\codex\bbox\outputs\defense-patch\share-review-G2' `
  -Label 'defense-share-G2'
```

`audit_v2.py` 默认引用原v1基线路径；接收方必须用自己同身份、同侧基线重新配置审计入口，不能用这里的历史3:6/6:3替代不同环境的新基线。

## 5. 合作者升级攻击模型时

1. 保持新攻击模型文件不动，把新模型视为黑盒B。
2. 新建配置，写新基座路径/SHA、来源提交及新实验ID。当前构建器SHA不匹配会拒绝装配，这是预期保护，不应删除校验。
3. 确认1097输入与225输出的语义、P/H坐标、点序和100ms时域仍一致；不能只看形状。
4. 新基座先跑I0及其同侧完整自对战；检查补丁在新基座真实轨迹上的激活和镜像一致性。
5. 分别装配G2/S2到新输出目录，交换红蓝、同资源完整对战，保留攻击/受击/胜负/前后半场及停攻指标。
6. 原基座成绩不迁移到新版本；任一条件退化记录FAIL，保留新攻击模型本身。源码层解耦并不保证闭环行为独立。

## 6. 给接收方GPT的研究建议

先读实际交接和分析，再决定实验；文件中的历史执行建议不自动启动工作。

- 优先研究更温和的G2：只增加一个0.5倍幅度消融，其余条件固定，检验蓝方是否恢复优势且红方仍赢。此候选尚未实现/测试，不能称已验证优化。
- S2保留为红侧收益强但蓝侧起攻延迟大的对照，不直接与G2叠加。
- 使用候选真实闭环记录分析回护/侧移与腕速、接触、身体状态的关系。现有15%/69%激活率是基线轨迹上的离线分析。
- 补齐镜像/P-H变换检查。不要按红蓝颜色或前后半场硬切换补丁。
- 优先保持全部已赢条件，提高较弱侧净胜分，再减少红蓝差距；不得通过削弱强侧制造“均衡”。
- 相同确定性开局重复播放不是独立样本；扩展对手与开局时先冻结开发/预留，结果不支持的结论不写入发布说明。

本分享仅提供代码、已知负结果和研究建议；不合并主分支、不自动训练、不发布正式提交模型。
