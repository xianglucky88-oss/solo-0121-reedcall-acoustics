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
- `evaluate` 对同类预测和标注按交并比进行贪心一对一配对，再汇总类别指标和整体指标。本仓示例现场生成合成 WAV，可直接使用前述命令离线复现。

## 冷凝风机巡检工单判定

巡检窗和录音起点使用含时区的时间戳。再出现间隔超过告警的合并间隔才计为新事件，重叠录音只计一次覆盖，并保留多个采集器证据。重复次数达标时进入 `inspect`；覆盖不足且未达到告警门槛时进入 `record_again`，其余返回 `monitor`。

基线使用生产入口验证，自动化测试套件延后维护。

## 归档 WAV 流式离线巡检（不展开整段样本）

`reedcall_acoustics.archive` 提供直接从归档 16 位 PCM WAV 完成同一巡检的入口：逐块读取、有界缓冲，内存中只保留一个分析帧与滑动缓冲；底噪门槛仍按**整段录音全部分析帧能量的五分之一分位**口径估计（第一遍只统计帧能量并定门槛，第二遍逐帧推断），因此与 `read_wave` + `label_frames` + `inspect_asset` 的整段回放同口径：逐帧类别/拒判原因一致，底噪门槛与置信度绝对误差远小于 1e-9，事件类别、半开样点边界、归并告警来源、覆盖率与工单结论一致。

Python 调用：

```python
from reedcall_acoustics import load_model, inspect_archive, ArchiveRecording, AlarmRule
from datetime import datetime, timezone, timedelta

model = load_model('frozen_model.json')          # 或训练得到的冻结 Model 对象
t0 = datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc)
report = inspect_archive(
    'fan-C7', model,
    [ArchiveRecording('mic-a', 'segment-501', 'fan-C7', t0, '/data/segment-501.wav',
                       frame_checks=(7, 25, 300))],
    window=(t0, t0 + timedelta(hours=4)),
    rules=[AlarmRule('bearing_alarm', 0.20, 2, 0.1)],
)
# report 与 inspect_asset(...) 返回同一个 Inspection 类型
```

逐帧核查（底噪门槛、能量、类别、拒判原因、置信度）：

```python
from reedcall_acoustics import audit_wav
audit = audit_wav('/data/rec.wav', model, frame_indices=[0, 128, 449998])
print(audit.noise_floor, [(f.index, f.label, f.reason, f.confidence) for f in audit.frames])
```

命令行（作业 JSON）：

```bash
python3 -m examples.archive_inspect job job.json --model frozen_model.json --out result.json
# 也支持：python3 -m examples.demo archive job job.json
python3 -m examples.archive_inspect audit --model frozen_model.json --wav rec.wav \
    --frames 0,128,449998 --out audit.json
```

作业 JSON 结构（`frame_checks` 为按该文件分析帧序号指定的抽查帧，从 0 开始，与 `label_frames` 元组位置一致）：

```json
{
  "model": "/path/frozen_model.json",
  "asset_id": "fan-C7",
  "window": ["2026-12-08T00:00:00+00:00", "2026-12-08T04:00:00+00:00"],
  "coverage_floor": 0.8,
  "gap_frames": 1,
  "min_frames": 2,
  "rules": [
    {"label": "bearing_alarm", "confidence_floor": 0.20, "repetitions": 2, "dead_time_seconds": 0.1}
  ],
  "recordings": [
    {"recorder": "mic-a", "file_id": "segment-501", "asset_id": "fan-C7",
     "captured_at": "2026-12-08T00:00:00+00:00", "path": "/data/segment-501.wav",
     "frame_checks": [7, 25, 300]}
  ]
}
```

模型制品可用 `reedcall_acoustics.model_store.save_model_json(model, 'frozen_model.json')`
从训练得到的冻结 `Model` 写出（JSON 浮点最短往返，逐位保留）；`load_model`
也接受可信流程产出的 pickle 模型。

### 自检与性能基准

`tools/` 下提供可复现的对照与基准（生成物默认在 `/workspace/data/generated`）：

```bash
python3 -I tools/audio_factory.py /workspace/data/generated   # 生成全部对照与 4h+1min 负载
python3 -I tools/verify_controls.py /workspace/data/generated # 62 项等价/场景断言
python3 -I tools/bench.py /workspace/data/generated --runs 3 --core 0
```

对照覆盖：门槛两侧弱响、前段相同而后段背景不同（两文件整段门槛分别为
0.025 与 0.05418）、可桥接单安静间隙、尾部不足一帧与不足一窗、两台采集器
4 kHz/8 kHz 重叠录音的双来源归并、异设备排除与重复文件键拒绝。固定负载为
四小时 4 kHz 单声道（57,600,000 样本）与重叠的一分钟 8 kHz 单声道
（480,000 样本）16 位 PCM；在本容器同核条件下，归档入口三次中位耗时约为
原整段入口的 0.4 倍，峰值 RSS 相对已加载模型空闲进程增量约 23 MiB（限值 32 MiB）。
