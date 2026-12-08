# 芦鸣识别产品规格

从野外录音中检测短鸣声事件，适配少样本的本地原型分类。支持 WAV 输入、背景和未知拒判、事件区间及基于交并比的离线评估。

**领域** AI/ML · 语音/音频

野外录音分析人员识别短促声事件。PCM→时频特征→原型分类→时间去抖→事件匹配评估。

## 生产工作流

### 多类短声识别

`python3 -m examples.demo detect`

- 流程为 从 WAV 解码 → 提取帧特征 → 原型推断 → 组装时间事件。
- 成功时输出两类可识别短鸣声和起止秒数。
- 边界或失败表现为频带不受支持时拒绝分析。

### 背景与未知类别拒判

`python3 -m examples.demo reject`

- 流程为 校准原型 → 估计背景门限 → 对异常声拒判。
- 成功时输出本底静音与未知声音的帧拒判原因。
- 边界或失败表现为错误的训练标签或阈值引发 ValueError。

### 事件级评估

`python3 -m examples.demo evaluate`

- 流程为 识别确定性合成信号 → 与标注配对 → 逐类汇总。
- 成功时输出交并比配对和事件级 P/R/F1。
- 边界或失败表现为空匹配返回零指标；异常重叠门限引发 ValueError。

### 人工审听区间评估

`python3 -m examples.demo review`

- 流程为 接收每段录音已审听的半开区间 → 剔除完全位于空档的事件 → 按录音和类别求全局最优一对一配对 → 逐类汇总并输出可核对编号与原时间。
- 成功时四分之一门限样例（标注 0–10、8–18，预测 1–13、0–5）得到两条命中且无漏报。
- 边界或失败表现为非法审听区间或门限引发 ValueError；空匹配返回零指标。

### 冷凝风机巡检工单判定

`python3 -m examples.demo inspection`

- 工作流依次执行读取带采集时间的录音切片 → 投影声事件到巡检窗口 → 合并时间覆盖及重复告警，判定检修、监控或补录。
- 同一次告警保留多来源证据，重复出现达到门槛后触发检修。
- 短于分析窗的切片不贡献覆盖，重复文件键对应不同录音时拒绝。

## 职责与接口

| 模块 | 职责 |
|---|---|
| `reedcall_acoustics/signal.py` | 验证单声道离散信号及采样时基 |
| `reedcall_acoustics/pcm.py` | 将有符号 16 位 PCM 解码并聚合多声道 |
| `reedcall_acoustics/wave_input.py` | 读取 WAV 容器并验证帧数与编码 |
| `reedcall_acoustics/framing.py` | 以固定窗和步长将音频切成保留位置的分析帧 |
| `reedcall_acoustics/window.py` | 使用 Hann 窗减少频域泄漏 |
| `reedcall_acoustics/energy.py` | 从去直流后的波形计算帧均方根 |
| `reedcall_acoustics/goertzel.py` | 测量一个指定频带中心的归一化频谱功率 |
| `reedcall_acoustics/filterbank.py` | 在多个预设区间提取相对频带能量 |
| `reedcall_acoustics/crossing.py` | 计算波形的过零频率比例 |
| `reedcall_acoustics/spectral_centroid.py` | 把谱能量的频率质心归一化 |
| `reedcall_acoustics/flatness.py` | 衡量分析频点的一致程度和音调集中度 |
| `reedcall_acoustics/features.py` | 组合带时间戳的响度和多种音频识别特征 |
| `reedcall_acoustics/analysis_grid.py` | 按配置统一训练和检测的分析时基 |
| `reedcall_acoustics/training_set.py` | 读取每个类别的有声训练向量 |
| `reedcall_acoustics/centers.py` | 按类别估计原型中心及观察数量 |
| `reedcall_acoustics/feature_weights.py` | 按同类内散布给出有界维度权重 |
| `reedcall_acoustics/distance.py` | 计算原型和观察特征之间的加权均方根距离 |
| `reedcall_acoustics/noise_floor.py` | 估计当前录音低能量分位的背景水平 |
| `reedcall_acoustics/decision.py` | 区分安静、距离过远、模棱两可和具体类别 |
| `reedcall_acoustics/prototype_model.py` | 训练并冻结分析参数、类别原型和拒判配置 |
| `reedcall_acoustics/observed_labels.py` | 为每帧生成保留时间坐标的分类记录 |
| `reedcall_acoustics/label_runs.py` | 将同类别连续帧折叠为半开索引段 |
| `reedcall_acoustics/bridge.py` | 用相同类别桥接极短的安静缺口 |
| `reedcall_acoustics/boundaries.py` | 将帧中心位置映射为半开声音事件区间 |
| `reedcall_acoustics/events.py` | 按持续时间与帧置信度汇总具备时基的声事件 |
| `reedcall_acoustics/detection.py` | 贯通帧推断、安静桥接和事件输出 |
| `reedcall_acoustics/iou.py` | 用半开时间区间计算事件交并比，并合并审听区间、计算仅按已审听时长的重叠分数 |
| `reedcall_acoustics/matching.py` | 按录音、类别和审听覆盖做确定性一对一事件匹配：配对数最多→整组重叠质量最高→稳定编号字典序 |
| `reedcall_acoustics/metrics.py` | 按命中和缺失的数量汇总事件检测质量 |
| `reedcall_acoustics/evaluation.py` | 输出逐类评估、总体指标、已配对索引和平均交并比；`evaluate_reviewed` 返回带稳定编号、录音和原时间的入选配对 |
| `reedcall_acoustics/review.py` | 人工审听区间评估的便捷入口，汇总审听几何、最优配对与可核对结果 |
| `reedcall_acoustics/inspection.py` | 按绝对时基合并多采集器告警和录音覆盖，并判定检修或补录 |

用户可通过 `__init__.py` 导出的入口直接组合上述模块。示例数据及调用方式位于 `examples/demo.py`。验证覆盖离线示例的计算结果、边界和拒绝行为。自动化测试套件延后维护。
