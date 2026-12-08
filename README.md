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
| 多机房模型验收 | `python3 -m examples.demo acceptance` | 确定性合成多机房数据，输出选中共用门槛、各机房计数、逐录音事件、补录不变性与三类阻断原因。 |
| 多机房验收 CLI | `python3 -m examples.multi_room_demo demo --out out/` | 生成数据包并落盘报告、交付模型、复放核对与不变性核验。 |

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

## 面向多机房的模型验收

冷凝风机异常声模型要在多个机房共用。训练与留验录音都带 `room_id`（机房编号）和 `recording_id`（录音编号），留验机房不得出现在训练材料中。新增模块 `reedcall_acoustics.room_dataset`、`reedcall_acoustics.room_training`、`reedcall_acoustics.acceptance`，检测仍统一走原有 `detect` 入口（同一套声学观测、加权原型距离与成段事件口径）。

### 机房均衡训练语义

- 每个类别原型先在机房内对该机房该类的有声训练帧求均值，再对**有该类训练录音的各个机房等权平均**（`room_balanced_prototypes`）。
- 特征权重沿用 `1/(0.0125+散布)` 后归一化的有界形式；散布相对机房均衡后的本类原型计算，并做两级等权聚合：同一类别内各参与机房贡献相等，各个类别对特征可靠性的贡献相等（`room_balanced_weights`）。
- 因此把一个训练机房的整套原始录音各补录相同份数（采样内容相同、补录有独立录音编号、机房编号不变）时，公开原型坐标与权重逐项偏差为 0（精确分数求和下的位级一致），远小于 `1e-9`；同一留验录音的事件类别、样点边界与发布结论也保持一致。`check_duplication_invariance` 与演示中的全量验收对比负责核验。

### 清单格式（`reedcall-multi-room-manifest/1`）

```json
{
  "dataset": "condenser-fan-multiroom",
  "energy_floor": 0.025,
  "grid": {"window_ms": 64, "hop_ms": 32},
  "requirements": {"H1": {"max_far": 0.25, "min_hit": 0.8}},
  "candidates": [{"distance_limit": 0.15, "margin": 0.05}],
  "training": [
    {"room_id": "T1", "recording_id": "t1-bear-01", "label": "bearing_alarm", "wav": "wav/t1-bear-01.wav"}
  ],
  "holdout": [
    {"room_id": "H1", "recording_id": "h1-normal-01", "review": "normal", "wav": "wav/h1-normal-01.wav"},
    {"room_id": "H1", "recording_id": "h1-anom-01", "review": "anomaly", "label": "bearing_alarm", "wav": "wav/h1-anom-01.wav"}
  ]
}
```

WAV 为无压缩 16 位 PCM，路径相对清单目录解析。每个留验机房必须同时提供完全审阅的正常录音和只含一种已知异常的录音；`requirements` 必须覆盖全部留验机房。

### 计数与共用门槛选择

- 正常录音出现任意已知异常事件即误报；单异常录音出现其真实类别事件算命中，出现其他异常类别事件算误报。每条录音的命中、误报各至多计一次（二者可同时发生）。
- 机房命中率 = 命中异常录音数 / 该机房异常录音数；机房误报率 = 误报录音数 / 该机房**全部**留验录音数。比率以 `Fraction` 精确比较各机房上限/下限。
- 每组候选门槛是 `(distance_limit` 最近原型距离上限, `margin` 最近/次近距离差下限)`，所有机房共用。合格配置须满足每个机房 `误报率 ≤ max_far` 且 `命中率 ≥ min_hit`。
- 合格配置的字典序选择：先最大化各机房命中率的最小值；再最小化各机房误报率的算术平均；仍并列时取较小距离上限；最后取较大距离差下限（`select_candidate` / `CandidateResult.ranking_key`）。

### 交付与复放

`run_manifest_acceptance(manifest)` 产出 `AcceptanceReport`；`report.to_dict()` 含选中门槛、候选逐机房表、各机房计数与逐录音事件。`model_to_dict(report.delivered_model)` 写出 `delivered_model.json`，`model_from_dict` 可重建模型；`verify_replay(manifest, model, report)` 用交付模型在**原有 `reedcall_acoustics.detection.detect` 入口**复放同一批 WAV，并逐录音核对事件（含秒边界与还原样点边界）、裁决与机房计数。

```bash
# 对自有清单验收（写 acceptance_report.json / delivered_model.json，并自动复放核对）
python3 -m examples.multi_room_demo run --manifest path/to/manifest.json --out out/
# 仅复放核对
python3 -m examples.multi_room_demo replay --manifest path/to/manifest.json \
    --model out/delivered_model.json --report out/acceptance_report.json
# 确定性合成全套样例（发布场景 + 补录不变性 + 三类阻断场景）
python3 -m examples.multi_room_demo demo --out multi_room_acceptance_out
python3 -m examples.demo acceptance
```

### 不可发布原因（报告 `status="blocked"`，`block_reason` 区分）

| 原因码 | 含义 |
|---|---|
| `training_holdout_room_overlap` | 训练与留验机房重叠，`details.overlapping_rooms` 列出冲突机房。 |
| `holdout_room_incomplete` | 某留验机房缺少完全审阅的正常录音或异常录音，`details.rooms` 给出每机房缺失的 `normal`/`anomaly`。 |
| `no_common_threshold` | 结构合格但有限候选门槛中没有任何一组同时满足全部机房上下限；报告仍附全部候选的逐机房比率与差距。 |

测试：`python3 -m unittest discover -s tests -v`（25 个用例覆盖机房均衡聚合、补录位级不变性、录音级计数、字典序选择、三类阻断、清单/模型序列化与原入口复放）。
