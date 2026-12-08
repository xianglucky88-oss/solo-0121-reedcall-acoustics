# 芦鸣识别

从野外录音中检测短鸣声事件，适配少样本的本地原型分类。支持 WAV 输入、背景和未知拒判、事件区间及基于交并比的离线评估。

需要 Python 3.11 或更新版本。运行时只使用标准库。样例使用确定性的本地合成输入。

```bash
python3 -m compileall -q reedcall_acoustics examples
```

在仓库根目录运行样例，程序将结果以 JSON 写到标准输出。

| 操作 | 命令 | 可观察结果 |
|---|---|---|
| 多类短声识别 | `python3 -m examples.demo detect` | 输出两类可识别短鸣声和起止秒数 |
| 背景与未知类别拒判 | `python3 -m examples.demo reject` | 输出本底静音与未知声音的帧拒判原因 |
| 事件级评估 | `python3 -m examples.demo evaluate` | 输出交并比配对和事件级 P/R/F1 |
| 审听区间评估 | `python3 -m examples.demo review` | 按已审听半开区间做录音/类别一对一最优配对，输出可核对的编号、原录音时间与分数 |
| 冷凝风机巡检工单判定 | `python3 -m examples.demo inspection` | 按录音绝对时间定位告警，合并双采集器对同一响声的观测，结合巡检覆盖率决定标记检修或补录。 |

## Python 调用

```python
from reedcall_acoustics import AnnotatedClip, detect, read_wave, train

with open('training-low.wav', 'rb') as low, open('training-high.wav', 'rb') as high:
    model = train([
        AnnotatedClip('low_call', read_wave(low)),
        AnnotatedClip('high_call', read_wave(high)),
    ])
with open('recording.wav', 'rb') as audio:
    events = detect(read_wave(audio), model)
print(events)
```

- `read_wave` 接受二进制文件对象。音频为无压缩 16 位 PCM，采样率须高于 3 kHz 才能覆盖全频带。多声道按帧平均为单声道。
- 训练需要两个及以上类别，各类样本需含有效声音。`label_frames` 提供背景、距离过远或竞争类别接近的逐帧判定；`detect` 将连续类别聚合为半开秒区间。
- `evaluate` 对同类预测和标注做确定性一对一配对，再汇总类别指标和整体指标。配对先最大化合格配对数，再最大化整组重叠分数和，并列时按预测编号、标注编号取字典序最靠前的一组；本仓示例现场生成合成 WAV，可直接使用前述命令离线复现。

## 人工审听区间评估

冷凝风机评测的人工审听只覆盖每段录音的指定时段。`evaluate` 与 `evaluate_reviewed` 接收按录音编号给出的已审听半开时间区间（秒，录音内相对时基）：

```python
from reedcall_acoustics import Event, evaluate_reviewed

predictions = [Event('fan', 1, 13, recording='clip-001', id='P1'),
               Event('fan', 0, 5,  recording='clip-001', id='P2')]
references  = [Event('fan', 0, 10, recording='clip-001', id='A1'),
               Event('fan', 8, 18, recording='clip-001', id='A2')]
reviewed = {'clip-001': [(0.0, 18.0)]}  # 完整审听；也支持 [(start, end), ...]
result = evaluate_reviewed(predictions, references, reviewed, threshold=0.25)
# result['overall'] == {'tp': 2, 'fp': 0, 'fn': 0, ...}
# result['pairs'] 中 P1->A2（5/17≈0.2941）与 P2->A1（0.5），
# 每条配对带 recording、原始起止秒数与审听重叠明细，可逐项核对。
```

审听语义：

- 配对按 `(录音编号, 类别)` 隔离，不会跨录音或跨类别配对；事件携带的 `id`/`event_id` 是重排输入后仍可核对的稳定编号。
- 一个事件跨越审听空档时仍是同一个身份；重叠分数只统计事件与审听集合的交集，分母为两者在已审听时段内的并集（审听覆盖下的 IoU）。
- 完全位于审听空档中的预测和标注不进 TP/FP/FN，也不出现在配对中（编号见结果的 `excluded_predictions`/`excluded_references`）。
- 已审听但没有标注的片段中出现的预测仍计误报；新增完全未审听的录音或空档事件不会改变既有配对与统计。
- `reviewed=None` 表示完整时间轴，`evaluate(..., reviewed=...)` 保留原有 `overall/by_label/pairs/mean_iou` 返回结构（`pairs` 仍为 `(预测下标, 标注下标, 分数)`）。
- 审听区间还接受 `[(recording, start, end), ...]` 三元组、`ReviewInterval` 对象，或单个 `(start, end)` 简写；区间会校验合法性并合并相接/重叠段。

## 冷凝风机巡检工单判定

巡检窗和录音起点使用含时区的时间戳。再出现间隔超过告警的合并间隔才计为新事件，重叠录音只计一次覆盖，并保留多个采集器证据。重复次数达标时进入 `inspect`；覆盖不足且未达到告警门槛时进入 `record_again`，其余返回 `monitor`。

基线使用生产入口验证，自动化测试套件延后维护。
