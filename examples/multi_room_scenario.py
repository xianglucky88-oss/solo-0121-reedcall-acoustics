"""确定性合成的多机房验收样例数据与场景编排。

全部音频由标准库数学函数生成（与 ``examples/demo.py`` 同一套确定性合成
思路），不依赖第三方包或外部素材。模块同时提供：

* :func:`build_release_package` —— 主场景：两个训练机房（其中 T1 的整套
  录音在不变性核验中被同份数补录）、两个留验机房 H1/H2，各含完全审阅的
  正常录音与两种已知异常的单异常录音；
* :func:`build_blocked_package` —— 三类不可发布场景：机房重叠、留验机房
  缺正常/异常录音、有限门槛下无共同达标配置；
* :func:`write_wav` / :func:`write_manifest` —— 落盘为清单 + 16 位 PCM WAV，
  验收与复放都经原有 ``read_wave`` / ``detect`` 入口读取。

运行 ``python3 -m examples.multi_room_demo demo`` 可在内存中跑通全部场景
并输出 JSON 摘要；``... run --manifest ... --out ...`` 用于任意清单。
"""

from dataclasses import dataclass
from pathlib import Path
import json
import random

from reedcall_acoustics import Signal
from reedcall_acoustics.room_dataset import (
    AcceptanceSpec,
    HoldoutRecording,
    RoomLimit,
    RoomTrainingClip,
    ThresholdCandidate,
)

RATE = 4000
BEARING = 'bearing_alarm'
CHIME = 'fan_chime'
LABELS = (BEARING, CHIME)


def stable_seed(text):
    """跨进程稳定的字符串种子（不能用内置 hash，其对字符串随机加盐）。"""
    value = 0
    for char in text:
        value = (value * 131 + ord(char)) & 0xFFFF
    return value


# ---------------------------------------------------------------------------
# 确定性声学合成
# ---------------------------------------------------------------------------

def _tone(freq, seconds, amplitude=0.56, phase=0.0, *, rate=RATE):
    count = round(rate * seconds)
    return tuple(amplitude * __import__('math').sin(
        __import__('math').tau * freq * index / rate + phase)
        for index in range(count))


def _chirp(f0, f1, seconds, amplitude=0.56, *, rate=RATE):
    from math import sin, tau
    count = round(rate * seconds)
    return tuple(amplitude * sin(tau * (f0 + (f1 - f0) * index / count) * index / rate)
                 for index in range(count))


def _noise(seconds, amplitude, seed, *, cutoff=1.0, rate=RATE):
    """确定性白噪声经一阶低通（cutoff<1 时）染色。"""
    rng = random.Random(seed)
    count = round(rate * seconds)
    raw = [rng.uniform(-1.0, 1.0) for _ in range(count)]
    if cutoff >= 1.0:
        return tuple(amplitude * sample for sample in raw)
    alpha = cutoff
    out = []
    prev = 0.0
    for sample in raw:
        prev = prev + alpha * (sample - prev)
        out.append(amplitude * prev)
    return tuple(out)


def _mix(*layers):
    """等长或按最长对齐的逐层叠加，裁到 [-1, 1]。"""
    length = max(len(layer) for layer in layers)
    mixed = []
    for index in range(length):
        value = 0.0
        for layer in layers:
            if index < len(layer):
                value += layer[index]
        mixed.append(max(-1.0, min(1.0, value)))
    return tuple(mixed)


def _place(segment, total_seconds, offset_seconds=0.0, *, rate=RATE):
    """把一段声音放到总长录音的指定偏移，前后补零。"""
    total = round(rate * total_seconds)
    start = round(rate * offset_seconds)
    samples = [0.0] * total
    for index, value in enumerate(segment):
        pos = start + index
        if 0 <= pos < total:
            samples[pos] = value
    return tuple(samples)


def event_recording(*, duration=2.0, events, background=None, seed=0):
    """组装一条录音。

    ``events`` 为 ``(offset_seconds, samples_tuple)`` 列表；
    ``background`` 为背景层样本元组（长度按 duration 生成更佳）。
    """
    layers = []
    if background is not None:
        layers.append(background)
    for offset, segment in events:
        layers.append(_place(segment, duration, offset))
    return Signal(RATE, _mix(*layers) if layers else (0.0,) * round(RATE * duration))


def quiet(duration=2.0):
    return (0.0,) * round(RATE * duration)


def bearing_event(*, seconds=0.34, freq=375.0, amplitude=0.56, seed=0, grit=0.0):
    """轴承异常：低频纯音为主，可加少量确定性摩擦噪声。"""
    tone = _tone(freq, seconds, amplitude)
    if grit:
        tone = _mix(tone, _noise(seconds, grit, seed, cutoff=0.5))
    return tone


def chime_event(*, seconds=0.34, freq=1125.0, amplitude=0.56, seed=0, grit=0.0):
    """风机风铃声：高频纯音为主。"""
    tone = _tone(freq, seconds, amplitude)
    if grit:
        tone = _mix(tone, _noise(seconds, grit, seed, cutoff=0.8))
    return tone


# ---------------------------------------------------------------------------
# WAV / 清单落盘
# ---------------------------------------------------------------------------

def write_wav(path, signal):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = io_bytes_wav(signal)
    path.write_bytes(data)
    return path


def io_bytes_wav(signal):
    import io
    import struct
    import wave
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as stream:
        stream.setparams((1, 2, signal.rate, 0, 'NONE', 'not compressed'))
        samples = [max(-32768, min(32767, round(32767 * value))) for value in signal.samples]
        stream.writeframes(struct.pack('<' + 'h' * len(samples), *samples))
    return buffer.getvalue()


def write_manifest(path, manifest):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return path


# ---------------------------------------------------------------------------
# 主场景数据
# ---------------------------------------------------------------------------

# 候选门槛网格：围绕实测帧距离分层设置，覆盖过松/择优/过紧。
# 同 cap 不同 margin 的一对（0.15,0.02)/(0.15,0.05) 在本数据上裁决一致，
# 用于演示并列时“较大距离差下限”的末位优先规则。
RELEASE_CANDIDATES = (
    ThresholdCandidate(0.26, 0.00),
    ThresholdCandidate(0.22, 0.01),
    ThresholdCandidate(0.18, 0.01),
    ThresholdCandidate(0.16, 0.02),
    ThresholdCandidate(0.15, 0.02),
    ThresholdCandidate(0.15, 0.05),
    ThresholdCandidate(0.14, 0.02),
    ThresholdCandidate(0.12, 0.03),
    ThresholdCandidate(0.10, 0.04),
)

# 每机房 6 条正常 + 6 条异常（3 轴承 + 3 风铃）= 12 条。
# 误报率上限 0.25 允许至多 3/12；命中率下限 0.80 要求至少 5/6。
RELEASE_LIMITS = (
    RoomLimit('H1', max_false_alarm_rate=0.25, min_hit_rate=0.80),
    RoomLimit('H2', max_false_alarm_rate=0.25, min_hit_rate=0.80),
)


def _training_clips():
    """两个训练机房 T1/T2，各含两类试验声（每类 2 条，共 8 条）。

    T1 音色更贴近标准合成；T2 带轻微机房色差（频偏与背景），
    用于体现“机房不同、原型需等权代表”。
    """
    clips = []
    # T1：标准批次（后续被整套补录的机房）
    t1_specs = [
        ('t1-bearing-01', BEARING, bearing_event(seconds=0.45, freq=375.0)),
        ('t1-bearing-02', BEARING, bearing_event(seconds=0.42, freq=374.0, seed=11, grit=0.004)),
        ('t1-chime-01', CHIME, chime_event(seconds=0.45, freq=1125.0)),
        ('t1-chime-02', CHIME, chime_event(seconds=0.42, freq=1124.0, seed=12, grit=0.004)),
    ]
    for rid, label, segment in t1_specs:
        signal = event_recording(duration=1.6, events=[(0.35, segment)],
                                  background=_noise(1.6, 0.004, seed=stable_seed(rid), cutoff=0.4))
        clips.append(RoomTrainingClip('T1', rid, label, signal))
    # T2：另一机房首轮录音，轻微频偏 + 本底
    t2_specs = [
        ('t2-bearing-01', BEARING, bearing_event(seconds=0.45, freq=381.0, grit=0.006)),
        ('t2-bearing-02', BEARING, bearing_event(seconds=0.40, freq=379.0, seed=21, grit=0.008)),
        ('t2-chime-01', CHIME, chime_event(seconds=0.45, freq=1131.0, grit=0.006)),
        ('t2-chime-02', CHIME, chime_event(seconds=0.40, freq=1128.0, seed=22, grit=0.008)),
    ]
    for rid, label, segment in t2_specs:
        signal = event_recording(duration=1.6, events=[(0.35, segment)],
                                  background=_noise(1.6, 0.006, seed=stable_seed(rid), cutoff=0.5))
        clips.append(RoomTrainingClip('T2', rid, label, signal))
    return tuple(clips)


def _h1_normal(index):
    """H1 正常录音：三类会在不同宽松度门槛下触发误报的机房背景 + 普通本底。

    距离分层（相对机房均衡后的轴承原型，实测中位加权距离）：
      index 0  360 Hz 强嗡鸣        d≈0.024 → 所有候选都误报（常驻 FA）
      index 1  375+625 混合嗡鸣     d≈0.155 → 仅 cap≥0.16 的候选误报
      index 2  375+750 混合嗡鸣     d≈0.221 → 仅 cap=0.26 的最松候选误报
      index 3-5 低本底噪声          能量低于自适应门限 → 不报
    """
    rng_seed = 100 + index
    if index == 0:
        hum = _tone(360.0, 2.0, amplitude=0.16)
        bg = _mix(hum, _noise(2.0, 0.012, seed=rng_seed, cutoff=0.35))
        return event_recording(duration=2.0, events=[], background=bg, seed=rng_seed)
    if index == 1:
        bg = _mix(_tone(375.0, 2.0, 0.135), _tone(625.0, 2.0, 0.10))
        return event_recording(duration=2.0, events=[], background=bg, seed=rng_seed)
    if index == 2:
        bg = _mix(_tone(375.0, 2.0, 0.10), _tone(750.0, 2.0, 0.09))
        return event_recording(duration=2.0, events=[], background=bg, seed=rng_seed)
    bg = _noise(2.0, 0.008 + 0.002 * index, seed=rng_seed, cutoff=0.4)
    return event_recording(duration=2.0, events=[], background=bg, seed=rng_seed)


def _h2_normal(index):
    """H2 正常录音：整体安静，所有候选下都不应产生异常事件。"""
    rng_seed = 200 + index
    if index == 0:
        # 较弱的 430 Hz 机房哼声，能量被原有自适应噪声门限判为安静
        bg = _mix(_tone(430.0, 2.0, amplitude=0.07),
                  _noise(2.0, 0.006, seed=rng_seed, cutoff=0.3))
        return event_recording(duration=2.0, events=[], background=bg, seed=rng_seed)
    bg = _noise(2.0, 0.005 + 0.0012 * index, seed=rng_seed, cutoff=0.45)
    return event_recording(duration=2.0, events=[], background=bg, seed=rng_seed)


def _h1_anomaly(kind, index):
    """H1 单异常录音：事件标准、清晰（机房本底较响）。"""
    seed = 300 + index + (0 if kind == BEARING else 10)
    if kind == BEARING:
        segment = bearing_event(seconds=0.34, freq=375.0 + (index - 1) * 1.5,
                                amplitude=0.55, seed=seed, grit=0.006)
    else:
        segment = chime_event(seconds=0.34, freq=1125.0 + (index - 1) * 2.0,
                              amplitude=0.55, seed=seed, grit=0.006)
    bg = _noise(2.0, 0.014, seed=seed + 1, cutoff=0.4)
    # 事件放在 0.5s 附近
    return event_recording(duration=2.0, events=[(0.5, segment)], background=bg, seed=seed)


def _h2_anomaly(kind, index):
    """H2 单异常录音：机房色差使第 3 条事件特征离原型更远，形成门槛分层。

    index 0/1 为轻度色差的清晰事件（所有候选均命中）；
    index 2 为带机房共振染色的事件，核心帧中位距离分别约 0.111（轴承）
    与 0.144（风铃），使紧门槛下出现漏报，而择优门槛仍能命中。
    """
    seed = 400 + index + (0 if kind == BEARING else 10)
    bg = _noise(2.0, 0.008, seed=seed + 1, cutoff=0.5)
    if kind == BEARING:
        if index == 2:
            segment = _mix(_tone(375.0, 0.34, 0.50), _tone(625.0, 0.34, 0.30))
        else:
            segment = bearing_event(seconds=0.30 + 0.02 * (index % 2),
                                    freq=366.0 + index * 3.0, amplitude=0.52,
                                    seed=seed, grit=0.02)
    else:
        if index == 2:
            segment = _mix(_tone(1125.0, 0.34, 0.50), _tone(750.0, 0.34, 0.35))
        else:
            segment = chime_event(seconds=0.30 + 0.02 * (index % 2),
                                  freq=1140.0 - index * 4.0, amplitude=0.52,
                                  seed=seed, grit=0.018)
    return event_recording(duration=2.0, events=[(0.5, segment)], background=bg, seed=seed)


@dataclass(frozen=True)
class Package:
    out_dir: Path
    manifest_path: Path
    spec: AcceptanceSpec
    manifest: dict


def build_release_package(out_dir):
    out = Path(out_dir)
    wav_dir = out / 'wav'
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        'schema': 'reedcall-multi-room-manifest/1',
        'dataset': 'condenser-fan-multiroom-release',
        'energy_floor': 0.025,
        'grid': {'window_ms': 64, 'hop_ms': 32},
        'requirements': {
            'H1': {'max_far': RELEASE_LIMITS[0].max_false_alarm_rate,
                   'min_hit': RELEASE_LIMITS[0].min_hit_rate},
            'H2': {'max_far': RELEASE_LIMITS[1].max_false_alarm_rate,
                   'min_hit': RELEASE_LIMITS[1].min_hit_rate},
        },
        'candidates': [
            {'distance_limit': c.distance_limit, 'margin': c.margin}
            for c in RELEASE_CANDIDATES
        ],
        'training': [],
        'holdout': [],
    }

    def add_wav(rel, signal):
        write_wav(wav_dir / Path(rel).name, signal)
        return f'wav/{Path(rel).name}'

    training_clips = _training_clips()
    for clip in training_clips:
        rel = f'train_{clip.room_id}_{clip.recording_id}.wav'
        manifest['training'].append({
            'room_id': clip.room_id,
            'recording_id': clip.recording_id,
            'label': clip.label,
            'wav': add_wav(rel, clip.signal),
        })

    holdout = []

    def add_holdout(room, rid, review, signal, label=None):
        rel = f'hold_{room}_{rid}.wav'
        entry = {'room_id': room, 'recording_id': rid, 'review': review,
                 'wav': add_wav(rel, signal)}
        if label is not None:
            entry['label'] = label
        manifest['holdout'].append(entry)
        holdout.append(HoldoutRecording(room, rid, review, signal, label))

    for index in range(6):
        add_holdout('H1', f'h1-normal-{index:02d}', NORMAL, _h1_normal(index))
    for index in range(3):
        add_holdout('H1', f'h1-bearing-{index:02d}', ANOMALY,
                    _h1_anomaly(BEARING, index), BEARING)
    for index in range(3):
        add_holdout('H1', f'h1-chime-{index:02d}', ANOMALY,
                    _h1_anomaly(CHIME, index), CHIME)
    for index in range(6):
        add_holdout('H2', f'h2-normal-{index:02d}', NORMAL, _h2_normal(index))
    for index in range(3):
        add_holdout('H2', f'h2-bearing-{index:02d}', ANOMALY,
                    _h2_anomaly(BEARING, index), BEARING)
    for index in range(3):
        add_holdout('H2', f'h2-chime-{index:02d}', ANOMALY,
                    _h2_anomaly(CHIME, index), CHIME)

    manifest_path = write_manifest(out / 'manifest.json', manifest)
    spec = AcceptanceSpec(
        training=training_clips, holdout=tuple(holdout),
        limits=RELEASE_LIMITS, candidates=RELEASE_CANDIDATES,
        name=manifest['dataset'],
    )
    return Package(out, manifest_path, spec, manifest)


# ---------------------------------------------------------------------------
# 阻断场景
# ---------------------------------------------------------------------------

def build_overlap_package(out_dir):
    """训练材料中混入一个留验机房 H1 的录音 → 机房重叠。"""
    package = build_release_package(out_dir)
    manifest = json.loads(package.manifest_path.read_text(encoding='utf-8'))
    # 把一条 H1 留验录音同时作为 H1 训练录音（独立录音编号）
    h1 = next(item for item in manifest['holdout'] if item['recording_id'] == 'h1-bearing-00')
    manifest['training'].append({
        'room_id': 'H1',
        'recording_id': 'train-h1-leak-01',
        'label': BEARING,
        'wav': h1['wav'],
    })
    manifest['dataset'] = 'condenser-fan-multiroom-overlap'
    path = write_manifest(package.out_dir / 'manifest_overlap.json', manifest)
    from reedcall_acoustics.room_dataset import load_manifest
    return Package(package.out_dir, path, load_manifest(path), manifest)


def build_incomplete_package(out_dir, missing='normal'):
    """留验机房 H2 缺少全部正常（或全部异常）录音。"""
    package = build_release_package(out_dir)
    manifest = json.loads(package.manifest_path.read_text(encoding='utf-8'))
    if missing == 'normal':
        manifest['holdout'] = [
            item for item in manifest['holdout']
            if not (item['room_id'] == 'H2' and item['review'] == NORMAL)
        ]
        name = 'incomplete-missing-normal'
    elif missing == 'anomaly':
        manifest['holdout'] = [
            item for item in manifest['holdout']
            if not (item['room_id'] == 'H2' and item['review'] == ANOMALY)
        ]
        name = 'incomplete-missing-anomaly'
    else:
        raise ValueError(missing)
    manifest['dataset'] = f'condenser-fan-multiroom-{name}'
    path = write_manifest(package.out_dir / f'manifest_{name}.json', manifest)
    from reedcall_acoustics.room_dataset import load_manifest
    return Package(package.out_dir, path, load_manifest(path), manifest)


def build_no_threshold_package(out_dir):
    """同一批声学数据，但发布方要求零误报且全命中，候选网格内无共同达标组。"""
    package = build_release_package(out_dir)
    manifest = json.loads(package.manifest_path.read_text(encoding='utf-8'))
    manifest['dataset'] = 'condenser-fan-multiroom-no-threshold'
    manifest['requirements'] = {
        'H1': {'max_far': 0.0, 'min_hit': 1.0},
        'H2': {'max_far': 0.0, 'min_hit': 1.0},
    }
    # 仅保留覆盖松/紧两端的有限网格，确保前沿上不存在完美配置
    manifest['candidates'] = [
        {'distance_limit': 0.22, 'margin': 0.00},
        {'distance_limit': 0.18, 'margin': 0.01},
        {'distance_limit': 0.14, 'margin': 0.02},
        {'distance_limit': 0.10, 'margin': 0.04},
    ]
    path = write_manifest(package.out_dir / 'manifest_no_threshold.json', manifest)
    from reedcall_acoustics.room_dataset import load_manifest
    return Package(package.out_dir, path, load_manifest(path), manifest)


# 便于 demo 引用
NORMAL = 'normal'
ANOMALY = 'anomaly'
