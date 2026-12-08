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
| 冷凝风机巡检工单判定 | `python3 -m examples.demo inspection` | 按录音绝对时间定位告警，合并双采集器对同一响声的观测，结合巡检覆盖率决定标记检修或补录。 |
| 设备校准对照 | `python3 -m examples.calibration_demo compare` | 半增益/双增益并加零位的录音与参考录音给出同一边界、逐帧理由和置信度。 |
| 不可用采样对照 | `python3 -m examples.calibration_demo unavailable` | 不可用样本不训练、不估底噪、不桥接告警，并从巡检覆盖中扣除。 |

## Python 调用

```python
from reedcall_acoustics import AnnotatedClip, Calibration, detect, read_wave, train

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
- `evaluate` 对同类预测和标注按交并比进行贪心一对一配对，再汇总类别指标和整体指标。本仓示例现场生成合成 WAV，可直接使用前述命令离线复现。

## 设备校准

训练剪辑、WAV 读取和巡检录音都可附带 `Calibration`，描述记录样本与
物理样本的关系 `记录值 = 物理值 * gain + offset`：

```python
from reedcall_acoustics import Calibration, Recording, Signal

calibration = Calibration(gain=0.5, offset=0.2, unavailable=[(3712, 3968)])
signal = Signal(rate, recorded_samples, calibration)
```

- `gain` 为设备线性增益，`offset`/`zero` 为零位校正值；还原时按
  `(样本 - offset) / gain` 进入特征和底噪估计，训练与检测、巡检共用该
  物理响度口径。
- `unavailable` 是用原始采样索引表示、明确不可用的半开区间。落在其中的
  帧不会被训练、不会被底噪估计采用、也不会被安静桥接改写成告警；巡检
  从有效覆盖中精确扣除这段时长，再按实测覆盖决定是否需要补录。
- 没有校准信息的旧录音按原物理口径处理，开销与结果与原行为一致。

## 冷凝风机巡检工单判定

巡检窗和录音起点使用含时区的时间戳。再出现间隔超过告警的合并间隔才计为新事件，重叠录音只计一次覆盖，并保留多个采集器证据。重复次数达标时进入 `inspect`；覆盖不足且未达到告警门槛时进入 `record_again`，其余返回 `monitor`。

基线使用生产入口验证，自动化测试套件延后维护。
