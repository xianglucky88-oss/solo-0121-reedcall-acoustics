"""直接从归档 WAV 完成离线巡检的流式入口。

原有生产入口 :func:`reedcall_acoustics.inspection.inspect_asset` 接收的是
已整段解码的 :class:`~reedcall_acoustics.signal.Signal`，调用方必须先把整份
录音展开成上千万个 Python 浮点样本。本模块提供等价的归档 WAV 入口：

* 逐块解析 16 位 PCM WAV，只在内存中保留一个分析帧和有界的滑动缓冲；
* 底噪门槛仍按“整段录音全部分析帧能量的五分之一分位”口径估计
  （:func:`reedcall_acoustics.noise_floor.estimate`），因此采用两遍扫描：
  第一遍只统计帧能量并确定门槛，第二遍逐帧推断；
* 帧级类别、拒判原因、置信度与 :func:`reedcall_acoustics.observed_labels.label_frames`
  对应；事件折叠、单帧安静间隙桥接、半开样点边界、告警归并、来源保留、
  覆盖率与工单结论与 :func:`~reedcall_acoustics.inspection.inspect_asset`
  完全同构。

热路径使用保持同一运算顺序的紧凑浮点实现（Goertzel 递推保持同一
运算顺序，均值类聚合改用普通浮点求和），相对原 ``statistics.mean`` 的
精确有理求和路径快数倍，而底噪门槛与置信度的偏差远小于 1e-9。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from array import array
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from math import cos, exp, log, sqrt, tau

from .decision import classify
from .events import Event
from .features import Observation
from .filterbank import BANDS, FREQUENCIES
from .inspection import (
    AlarmRule,
    Inspection,
    Recording,
    _coalesce,
    _merge_coverage,
    _utc,
)
from .model_store import load_model
from .window import hann

__all__ = [
    'FrameAudit',
    'ArchiveAudit',
    'ArchiveRecording',
    'WavArchive',
    'audit_wav',
    'detect_archive',
    'inspect_archive',
    'run_archive_job',
    'main',
]

_INV32768 = 1.0 / 32768.0
_READ_SAMPLE_BLOCK = 65536  # 每次读取的交织采样帧数（同时是 256 的倍数）


# ---------------------------------------------------------------------------
# WAV 容器的流式读取
# ---------------------------------------------------------------------------

class WavArchive:
    """只读解析无压缩 16 位 PCM WAV，支持按块顺序读取音频字节。

    校验口径与 :func:`reedcall_acoustics.wave_input.read_wave` 一致：
    只接受 PCM（format tag=1）、16 位采样、单/多声道；声明帧数来自
    data 块大小除以块对齐。
    """

    def __init__(self, source):
        self._opened = False
        if isinstance(source, (str, os.PathLike)):
            self._path = os.fspath(source)
            self._stream = open(self._path, 'rb', buffering=1 << 20)
            self._opened = True
        elif hasattr(source, 'read'):
            self._path = getattr(source, 'name', '<stream>')
            self._stream = source
        else:
            raise TypeError('WAV 来源须为路径或二进制文件对象')
        self.rate = 0
        self.channels = 0
        self.sampwidth = 2
        self.frame_size = 0          # 每个时间帧的字节数 = channels * sampwidth
        self.data_offset = 0
        self.data_size = 0
        self.sample_count = 0        # 声明的时间帧数（多声道时为交织帧）
        self.bytes_read = 0
        self._parse_header()

    def _parse_header(self):
        stream = self._stream
        head = stream.read(12)
        if len(head) < 12 or head[:4] != b'RIFF' or head[8:12] != b'WAVE':
            raise ValueError('需要 RIFF/WAVE 容器')
        fmt_found = False
        while True:
            chunk_header = stream.read(8)
            if len(chunk_header) < 8:
                raise ValueError('WAV 容器块头不完整')
            chunk_id, chunk_size = struct.unpack('<4sI', chunk_header)
            if chunk_id == b'fmt ':
                fmt = stream.read(min(chunk_size, 40))
                if len(fmt) < 16:
                    raise ValueError('WAV fmt 块被截断')
                format_tag, channels, rate, _avg, block_align, bits = struct.unpack(
                    '<HHIIHH', fmt[:16]
                )
                if format_tag != 1:
                    raise ValueError('需要无压缩 16 位 PCM WAV')
                if bits != 16:
                    raise ValueError('需要无压缩 16 位 PCM WAV')
                if channels < 1 or block_align != channels * 2:
                    raise ValueError('PCM 帧宽不匹配')
                self.rate = int(rate)
                self.channels = int(channels)
                self.sampwidth = 2
                self.frame_size = int(block_align)
                fmt_found = True
                if chunk_size & 1:
                    stream.read(1)
            elif chunk_id == b'data':
                if not fmt_found:
                    raise ValueError('WAV data 块之前缺少 fmt 块')
                self.data_offset = stream.tell()
                self.data_size = int(chunk_size)
                self.sample_count = self.data_size // self.frame_size
                return
            else:
                stream.seek(chunk_size + (chunk_size & 1), os.SEEK_CUR)

    def read_audio(self, max_frames):
        """读取至多 ``max_frames`` 个交织时间帧的原始 PCM 字节。"""
        wanted = max(0, int(max_frames)) * self.frame_size
        if wanted == 0:
            return b''
        remaining_data = self.data_size - self.bytes_read
        wanted = min(wanted, remaining_data)
        if wanted <= 0:
            return b''
        raw = self._stream.read(wanted)
        if not raw:
            return b''
        self.bytes_read += len(raw)
        return raw

    def check_complete(self):
        """对照 ``read_wave`` 的截断检查：实际音频字节须等于声明长度。"""
        if self.bytes_read != self.data_size:
            raise ValueError('WAV 数据块被截断')

    def rewind(self):
        """回到 data 块起点，供第二遍扫描复用同一文件对象。"""
        self._stream.seek(self.data_offset)
        self.bytes_read = 0

    def close(self):
        if self._opened:
            self._stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def __repr__(self):
        return f'WavArchive({self._path!r}, rate={self.rate}, ch={self.channels})'


def decode_pcm_block(raw, channels):
    """把一块小端 16 位 PCM 解码为按时间下混的归一化浮点样本。

    单声道走 :class:`array` 快速路径；多声道保持与
    :func:`reedcall_acoustics.pcm.mono16` 完全相同的
    ``sum(声道整数) / (32768 * channels)`` 运算。
    """
    if channels == 1:
        samples = array('h')
        samples.frombytes(raw)
        if sys.byteorder != 'little':
            samples.byteswap()
        return [int(value) * _INV32768 for value in samples]
    layout = '<' + 'h' * channels
    return [sum(frame) / (32768 * channels)
            for frame in struct.iter_unpack(layout, raw)]


# ---------------------------------------------------------------------------
# 快速但保持同一口径的帧特征
# ---------------------------------------------------------------------------

def fast_rms(values):
    """与 ``energy.rms`` 同公式；用普通浮点求和替代 statistics 的精确有理路径。

    对 PCM 派生帧，结果与参考实现的差在 1e-16 量级。
    """
    count = len(values)
    center = sum(values) / count
    return sqrt(sum((value - center) * (value - center) for value in values) / count)


def fast_crossing_rate(values):
    """与 ``crossing.crossing_rate`` 同语义的紧凑单遍实现。

    先按参考口径求均值，丢弃恰等于均值的样本，再在保留的符号序列上
    统计相邻符号翻转比例。
    """
    count = len(values)
    center = sum(values) / count
    previous = None
    kept = 0
    transitions = 0
    for value in values:
        if value == center:
            continue
        sign = 1 if value > center else 0
        if previous is not None and sign != previous:
            transitions += 1
        previous = sign
        kept += 1
    if kept < 2:
        return 0.0
    return transitions / (kept - 1)


def fast_flatness(spectrum):
    """与 ``flatness.flatness`` 同公式（均值聚合改为浮点求和）。"""
    average = sum(spectrum) / len(spectrum)
    if average == 0.0:
        return 0.0
    relative_floor = average * 1e-9
    return (exp(sum(log(max(power, relative_floor)) for power in spectrum) / len(spectrum))
            / average)


def fast_centroid(spectrum):
    """与 ``spectral_centroid.centroid`` 同公式。"""
    total = sum(spectrum)
    if total == 0.0:
        return 0.0
    return (sum(power * freq for power, freq in zip(spectrum, FREQUENCIES))
            / (total * max(FREQUENCIES)))


def spectrum_kernel(raw, window, coeffs, width):
    """十个预设频点的 Hann+Goertzel 融合递推。

    运算顺序与 ``window.apply`` 后逐频调用 ``goertzel.power`` 完全一致：
    先取 ``raw[i] * window[i]``（与参考的逐样本乘法同为一次正确舍入），
    再执行同一 Goertzel 递推和同一功率公式。4 kHz/256 帧上与参考
    频谱逐位相等。
    """
    c0, c1, c2, c3, c4, c5, c6, c7, c8, c9 = coeffs
    p0 = b0 = p1 = b1 = p2 = b2 = p3 = b3 = p4 = b4 = 0.0
    p5 = b5 = p6 = b6 = p7 = b7 = p8 = b8 = p9 = b9 = 0.0
    for value_raw, window_value in zip(raw, window):
        value = value_raw * window_value
        p0, b0 = value + c0 * p0 - b0, p0
        p1, b1 = value + c1 * p1 - b1, p1
        p2, b2 = value + c2 * p2 - b2, p2
        p3, b3 = value + c3 * p3 - b3, p3
        p4, b4 = value + c4 * p4 - b4, p4
        p5, b5 = value + c5 * p5 - b5, p5
        p6, b6 = value + c6 * p6 - b6, p6
        p7, b7 = value + c7 * p7 - b7, p7
        p8, b8 = value + c8 * p8 - b8, p8
        p9, b9 = value + c9 * p9 - b9, p9
    scale = float(width * width)
    return (
        max(0.0, p0 * p0 + b0 * b0 - c0 * p0 * b0) / scale,
        max(0.0, p1 * p1 + b1 * b1 - c1 * p1 * b1) / scale,
        max(0.0, p2 * p2 + b2 * b2 - c2 * p2 * b2) / scale,
        max(0.0, p3 * p3 + b3 * b3 - c3 * p3 * b3) / scale,
        max(0.0, p4 * p4 + b4 * b4 - c4 * p4 * b4) / scale,
        max(0.0, p5 * p5 + b5 * b5 - c5 * p5 * b5) / scale,
        max(0.0, p6 * p6 + b6 * b6 - c6 * p6 * b6) / scale,
        max(0.0, p7 * p7 + b7 * b7 - c7 * p7 * b7) / scale,
        max(0.0, p8 * p8 + b8 * b8 - c8 * p8 * b8) / scale,
        max(0.0, p9 * p9 + b9 * b9 - c9 * p9 * b9) / scale,
    )


class FrameEngine:
    """按模型网格时基构造帧特征（窗/步长与 ``Grid._sample_dimensions`` 相同）。"""

    def __init__(self, rate, window_ms=64, hop_ms=32):
        if rate <= max(FREQUENCIES) * 2:
            raise ValueError('采样率无法覆盖声事件频带')
        self.rate = int(rate)
        self.width = round(self.rate * window_ms / 1000)
        self.hop = round(self.rate * hop_ms / 1000)
        if self.width < 2 or not 1 <= self.hop <= self.width:
            raise ValueError('分析窗或帧步长非法')
        self.window = hann(self.width)
        self.coeffs = tuple(2.0 * cos(tau * freq / self.rate) for freq in FREQUENCIES)

    def observe(self, start, values, energy=None):
        if energy is None:
            energy = fast_rms(values)
        spectrum = spectrum_kernel(values, self.window, self.coeffs, self.width)
        total = sum(spectrum)
        ratios = tuple(
            sum(spectrum[start_band:end_band]) / total if total else 0.0
            for start_band, end_band in BANDS
        )
        vector = (
            *ratios,
            fast_crossing_rate(values),
            fast_centroid(spectrum),
            fast_flatness(spectrum),
        )
        return Observation(start, self.width, energy, vector)


def iter_analysis_frames(archive, engine, hasher=None):
    """顺序产出 ``(frame_index, start_sample, frame_values)``。

    帧起点与 ``framing.starts_for`` 完全一致：第 k 帧起点为 ``k*hop``，
    只产出完整窗帧，末尾不足一窗的样本自然丢弃（与整段路径相同）。
    """
    pending = []
    head = 0
    frame_index = 0
    block_frames = max(1, _READ_SAMPLE_BLOCK // max(1, archive.channels))
    while True:
        raw = archive.read_audio(block_frames)
        if not raw:
            break
        if hasher is not None:
            hasher.update(raw)
        block = decode_pcm_block(raw, archive.channels)
        pending.extend(block)
        # 周期性压缩，避免前缀删除造成的反复搬移。
        if head >= engine.hop * 64 and head * 2 >= len(pending):
            pending = pending[head:]
            head = 0
        while len(pending) - head >= engine.width:
            start = frame_index * engine.hop
            values = tuple(pending[head:head + engine.width])
            yield frame_index, start, values
            frame_index += 1
            head += engine.hop
        if head > engine.hop * 256:
            pending = pending[head:]
            head = 0
    return


def frame_count(sample_count, engine):
    """与 ``framing.starts_for`` 的帧数一致。"""
    if sample_count < engine.width:
        return 0
    return (sample_count - engine.width) // engine.hop + 1


# ---------------------------------------------------------------------------
# 两遍扫描：整段底噪口径 + 逐帧推断
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameAudit:
    """指定录音帧的核查结果（对应 ``label_frames`` 的一帧）。"""

    index: int
    start: int
    width: int
    energy: float
    label: str
    reason: str
    confidence: float


@dataclass(frozen=True)
class ArchiveAudit:
    """单个归档 WAV 的底噪门槛与指定帧核查结果。"""

    recorder: str
    file_id: str
    path: str
    rate: int
    channels: int
    frame_width: int
    frame_hop: int
    sample_count: int
    frame_count: int
    noise_floor: float
    baseline_floor: float
    frames: tuple[FrameAudit, ...] = field(default_factory=tuple)


def _energy_pass(archive, engine, hasher=None):
    energies = array('d')
    for _index, _start, values in iter_analysis_frames(archive, engine, hasher):
        energies.append(fast_rms(values))
    return energies


def _noise_floor(energies, baseline):
    # 与 noise_floor.estimate 相同：排序后取 len//5 位置，再做基线钳制。
    if len(energies) == 0:
        return float(baseline)
    ordered = sorted(energies)
    low = ordered[len(ordered) // 5]
    return max(float(baseline), min(float(baseline) * 3.0, low * 1.8))


def _analyze_archive(source, model, wanted_indices=None, *, collect_events=True,
                     gap_frames=1, min_frames=2, hasher=None):
    """跑完整两遍分析，返回内部紧凑结果。

    返回 dict：engine、frame_count、floor、label 表/数组、置信度数组、
    命中的 FrameAudit 元组、事件元组、内容摘要用哈希。
    """
    grid = model.grid
    with WavArchive(source) as archive:
        engine = FrameEngine(archive.rate, grid.window_ms, grid.hop_ms)

        energies = _energy_pass(archive, engine, hasher)
        floor = _noise_floor(energies, model.energy_floor)
        # 第一遍已按同一帧序列算过能量，第二遍直接复用，避免重复 RMS。

        wanted = None
        if wanted_indices is not None:
            wanted = {int(i) for i in wanted_indices}
            if any(i < 0 for i in wanted):
                raise ValueError('帧序号须为非负整数')

        label_table = []
        label_index = {}
        labels = array('H')
        confidences = array('d')
        audits = []
        # 第二遍需要从头读取：路径来源重新打开；文件对象回到 data 起点。
        if isinstance(source, (str, os.PathLike)):
            archive.close()
            archive = WavArchive(source)
        else:
            archive.rewind()

        for index, start, values in iter_analysis_frames(archive, engine):
            observation = engine.observe(start, values, energy=energies[index])
            decision = classify(
                observation, model.prototypes, model.weights,
                floor, model.distance_limit, model.margin,
            )
            if decision.label not in label_index:
                label_index[decision.label] = len(label_table)
                label_table.append(decision.label)
            labels.append(label_index[decision.label])
            confidences.append(decision.confidence)
            if wanted is not None and index in wanted:
                audits.append(FrameAudit(
                    index=index, start=start, width=engine.width,
                    energy=observation.energy, label=decision.label,
                    reason=decision.reason, confidence=decision.confidence,
                ))

        actual_frames = len(labels)
        if wanted is not None:
            missing = sorted(i for i in wanted if i >= actual_frames)
            if missing:
                raise IndexError(f'录音只有 {actual_frames} 个分析帧，缺少帧 {missing[:5]}')
            audits.sort(key=lambda item: item.index)

        events = ()
        if collect_events:
            events = _compact_detect(
                labels, confidences, label_table, engine, archive.rate,
                gap_frames=gap_frames, min_frames=min_frames,
            )

        digest = None
        if hasher is not None:
            archive.check_complete()
            digest = hasher.hexdigest()
        rate = archive.rate
        channels = archive.channels
        sample_count = archive.sample_count
        data_size = archive.data_size
        archive.close()

    return {
        'rate': rate,
        'channels': channels,
        'sample_count': sample_count,
        'frame_width': engine.width,
        'frame_hop': engine.hop,
        'frame_count': actual_frames,
        'floor': floor,
        'labels': labels,
        'confidences': confidences,
        'label_table': tuple(label_table),
        'audits': tuple(audits),
        'events': events,
        'digest': digest,
        'data_size': data_size,
    }


def _compact_detect(labels, confidences, label_table, engine, rate,
                    gap_frames=1, min_frames=2):
    """在紧凑帧数组上复现 ``bridge.bridge`` + ``events.assemble``。"""
    total = len(labels)
    width = engine.width
    hop = engine.hop

    runs = []
    i = 0
    while i < total:
        j = i + 1
        current = labels[i]
        while j < total and labels[j] == current:
            j += 1
        runs.append((current, i, j))
        i = j

    stitched = array('H', labels)  # 副本：桥接会改写安静段标签
    # 与 bridge() 相同：只检查“中间”的 quiet 段（排除首尾组），
    # 且仅当桥接段长度 <= gap_frames、左右同类且为真实类别。
    for run_pos in range(1, len(runs) - 1):
        quiet_idx, start, end = runs[run_pos]
        if label_table[quiet_idx] != 'quiet' or end - start > gap_frames:
            continue
        left_idx = runs[run_pos - 1][0]
        right_idx = runs[run_pos + 1][0]
        if left_idx == right_idx and label_table[left_idx] not in {'quiet', 'unknown'}:
            for k in range(start, end):
                stitched[k] = left_idx

    events = []
    i = 0
    while i < total:
        j = i + 1
        label_idx = stitched[i]
        while j < total and stitched[j] == label_idx:
            j += 1
        label = label_table[label_idx]
        if label in {'quiet', 'unknown'} or j - i < min_frames:
            i = j
            continue

        def center(frame_index):
            return frame_index * hop + width // 2

        if i == 0:
            first = i * hop
        else:
            first = (center(i - 1) + center(i)) // 2
        if j == total:
            last = (j - 1) * hop + width
        else:
            last = (center(j - 1) + center(j)) // 2

        # 事件置信度沿用 statistics.mean 的精确口径；事件数量稀疏，
        # 直接复用标准库以保证与整段路径一致到末位。
        from statistics import mean
        confidence = mean(confidences[k] for k in range(i, j))
        events.append(Event(label, first / rate, last / rate, confidence))
        i = j
    return tuple(events)


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

def audit_wav(path, model, frame_indices=None, *, recorder='', file_id='',
              gap_frames=1, min_frames=2):
    """核查单个归档 WAV：返回整段口径底噪门槛与指定帧结果。

    ``frame_indices`` 为分析帧序号（从 0 开始，与 ``label_frames`` 的
    元组位置一致）；为 ``None`` 时不保留逐帧明细，只返回门槛与帧计数。
    也接受单个整数帧号。
    """
    if isinstance(frame_indices, int):
        frame_indices = (frame_indices,)
    result = _analyze_archive(
        path, model, frame_indices, collect_events=False,
        gap_frames=gap_frames, min_frames=min_frames,
    )
    return ArchiveAudit(
        recorder=recorder,
        file_id=file_id,
        path=os.fspath(path) if isinstance(path, (str, os.PathLike)) else getattr(path, 'name', '<stream>'),
        rate=result['rate'],
        channels=result['channels'],
        frame_width=result['frame_width'],
        frame_hop=result['frame_hop'],
        sample_count=result['sample_count'],
        frame_count=result['frame_count'],
        noise_floor=result['floor'],
        baseline_floor=model.energy_floor,
        frames=result['audits'],
    )


def detect_archive(path, model, *, gap_frames=1, min_frames=2):
    """流式版 ``detect(read_wave(path), model)``，返回相同的事件元组。"""
    result = _analyze_archive(
        path, model, None, collect_events=True,
        gap_frames=gap_frames, min_frames=min_frames,
    )
    return result['events']


@dataclass(frozen=True)
class ArchiveRecording:
    """归档 WAV 版巡检录音切片（对应 :class:`Recording` 的文件入口）。"""

    recorder: str
    file_id: str
    asset_id: str
    captured_at: datetime
    path: str
    frame_checks: tuple[int, ...] = field(default_factory=tuple)

    def __post_init__(self):
        if any(not str(value).strip() for value in (self.recorder, self.file_id, self.asset_id)):
            raise ValueError('录音需要采集器编号、文件编号和资产编号')
        _utc(self.captured_at)
        if not self.path:
            raise ValueError('归档录音需要 WAV 路径')


def _coerce_datetime(value):
    if isinstance(value, datetime):
        stamp = value
    else:
        text = str(value)
        if text.endswith('Z'):
            text = text[:-1] + '+00:00'
        stamp = datetime.fromisoformat(text)
    if stamp.utcoffset() is None:
        raise ValueError('巡检时间须包含时区')
    return stamp


def archive_signature(path):
    """流式计算归档内容签名（头信息 + 全部 PCM 字节 SHA-256）。

    用于重复文件键的同一性判定，等价于原入口对两个
    :class:`Recording`（含整段信号）的相等比较。
    """
    digest = hashlib.sha256()
    with WavArchive(path) as archive:
        while True:
            raw = archive.read_audio(_READ_SAMPLE_BLOCK)
            if not raw:
                break
            digest.update(raw)
        archive.check_complete()
        return (
            archive.rate, archive.channels, archive.sample_count,
            archive.data_size, digest.hexdigest(),
        )


def inspect_archive(asset_id, model, recordings, *, window, rules,
                    coverage_floor=0.8, gap_frames=1, min_frames=2,
                    audits_out=None):
    """直接对归档 WAV 集合执行与 ``inspect_asset`` 同构的巡检判定。

    ``recordings`` 元素可为 :class:`ArchiveRecording`、库的
    :class:`Recording`（已整段解码，走原始路径）或等价字典。
    若提供 ``audits_out`` 列表，每个带 ``frame_checks`` 的归档录音会
    追加一个 :class:`ArchiveAudit`。返回 :class:`Inspection`。
    """
    start, stop = _utc(window[0]), _utc(window[1])
    if stop <= start or not str(asset_id).strip() or not 0 < coverage_floor <= 1:
        raise ValueError('巡检资产、窗口或覆盖率无效')

    rules_by_label = {}
    trained_labels = {proto.label for proto in model.prototypes}
    for rule in rules:
        if not isinstance(rule, AlarmRule):
            rule = AlarmRule(
                str(rule['label']), float(rule['confidence_floor']),
                int(rule['repetitions']), float(rule['dead_time_seconds']),
            )
        if rule.label not in trained_labels:
            raise ValueError(f'模型不支持配置的告警类别 {rule.label}')
        if rule.label in rules_by_label:
            raise ValueError('同一告警类别只能配置一条规则')
        rules_by_label[rule.label] = rule
    if not rules_by_label:
        raise ValueError('巡检至少需要一个告警类别')

    coverage_ranges = []
    candidates = {label: [] for label in rules_by_label}
    seen_recordings = {}

    for raw_recording in recordings:
        recording = _as_recording(raw_recording)
        if recording.asset_id != asset_id:
            continue
        key = (recording.recorder, recording.file_id)
        captured_utc = _utc(recording.captured_at)
        time_signature = captured_utc.isoformat()

        if isinstance(recording, ArchiveRecording):
            if key in seen_recordings:
                previous = seen_recordings[key]
                signature = (time_signature, *archive_signature(recording.path))
                if previous != signature:
                    raise ValueError('同一录音标识对应多个时间或内容')
                continue

            hasher = hashlib.sha256()
            analysis = _analyze_archive(
                recording.path, model, recording.frame_checks or None,
                collect_events=True, gap_frames=gap_frames, min_frames=min_frames,
                hasher=hasher,
            )
            seen_recordings[key] = (
                time_signature, analysis['rate'], analysis['channels'],
                analysis['sample_count'], analysis['data_size'], analysis['digest'],
            )

            if audits_out is not None and recording.frame_checks:
                audits_out.append(ArchiveAudit(
                    recorder=recording.recorder, file_id=recording.file_id,
                    path=recording.path, rate=analysis['rate'],
                    channels=analysis['channels'], frame_width=analysis['frame_width'],
                    frame_hop=analysis['frame_hop'], sample_count=analysis['sample_count'],
                    frame_count=analysis['frame_count'], noise_floor=analysis['floor'],
                    baseline_floor=model.energy_floor, frames=analysis['audits'],
                ))

            rate = analysis['rate']
            frame_count = analysis['frame_count']
            if frame_count == 0:
                covered_samples = 0
            else:
                covered_samples = ((frame_count - 1) * analysis['frame_hop']
                                   + analysis['frame_width'])
            events = analysis['events']
        else:
            # 已整段解码的 Recording：严格走原有生产路径，保证混合输入一致。
            signal = recording.signal
            if key in seen_recordings:
                if seen_recordings[key] != recording:
                    raise ValueError('同一录音标识对应多个时间或内容')
                continue
            seen_recordings[key] = recording
            rate = signal.rate
            covered_samples = model.grid.covered_samples(signal)
            events = _detect_in_memory(signal, model, gap_frames, min_frames)

        offset = captured_utc
        end = offset + timedelta(seconds=covered_samples / rate)
        if covered_samples == 0 or end <= start or offset >= stop:
            continue
        coverage_ranges.append((max(start, offset), min(stop, end)))

        for event in events:
            rule = rules_by_label.get(event.label)
            if rule is None or event.confidence < rule.confidence_floor:
                continue
            onset = max(start, offset + timedelta(seconds=event.start))
            cutoff = min(stop, offset + timedelta(seconds=event.end))
            if onset < cutoff:
                candidates[event.label].append((onset, cutoff, event.confidence, key))

    observed = _merge_coverage(coverage_ranges)
    coverage = observed / (stop - start).total_seconds()
    incidents = {
        label: _coalesce(candidates[label], rule.dead_time_seconds)
        for label, rule in rules_by_label.items()
    }
    if any(len(incidents[label]) >= rule.repetitions
           for label, rule in rules_by_label.items()):
        decision = 'inspect'
    elif coverage < coverage_floor:
        decision = 'record_again'
    else:
        decision = 'monitor'
    return Inspection(asset_id, decision, observed, coverage, incidents)


def _detect_in_memory(signal, model, gap_frames, min_frames):
    from .detection import detect
    return detect(signal, model, gap_frames=gap_frames, min_frames=min_frames)


def _as_recording(item):
    if isinstance(item, (ArchiveRecording, Recording)):
        return item
    if isinstance(item, dict):
        if 'path' in item and item['path'] is not None and 'signal' not in item:
            return ArchiveRecording(
                recorder=str(item['recorder']), file_id=str(item['file_id']),
                asset_id=str(item['asset_id']),
                captured_at=_coerce_datetime(item['captured_at']),
                path=str(item['path']),
                frame_checks=tuple(int(i) for i in item.get('frame_checks', ())),
            )
        signal = item['signal']
        return Recording(
            recorder=str(item['recorder']), file_id=str(item['file_id']),
            asset_id=str(item['asset_id']),
            captured_at=_coerce_datetime(item['captured_at']), signal=signal,
        )
    raise TypeError(f'不支持的录音描述: {type(item)!r}')


# ---------------------------------------------------------------------------
# 作业 JSON 与 CLI
# ---------------------------------------------------------------------------

def _incident_payload(report):
    payload = {
        'asset_id': report.asset_id,
        'decision': report.decision,
        'observed_seconds': report.observed_seconds,
        'coverage': report.coverage,
        'incidents': {},
    }
    for label, incidents in report.incidents.items():
        payload['incidents'][label] = [
            {
                'started': incident.started.isoformat(),
                'ended': incident.ended.isoformat(),
                'strongest_confidence': incident.strongest_confidence,
                'sources': [list(source) for source in incident.sources],
            }
            for incident in incidents
        ]
    return payload


def _audit_payload(audit):
    return {
        'recorder': audit.recorder,
        'file_id': audit.file_id,
        'path': audit.path,
        'sample_rate': audit.rate,
        'channels': audit.channels,
        'frame_width_samples': audit.frame_width,
        'frame_hop_samples': audit.frame_hop,
        'sample_count': audit.sample_count,
        'frame_count': audit.frame_count,
        'noise_floor': audit.noise_floor,
        'baseline_floor': audit.baseline_floor,
        'frames': [
            {
                'index': frame.index,
                'start_sample': frame.start,
                'width_samples': frame.width,
                'energy': frame.energy,
                'label': frame.label,
                'reason': frame.reason,
                'confidence': frame.confidence,
            }
            for frame in audit.frames
        ],
    }


def run_archive_job(job, model=None):
    """执行一个归档巡检作业字典，返回可 JSON 序列化的结果字典。"""
    if model is None:
        model_spec = job.get('model')
        if model_spec is None:
            raise ValueError('作业缺少 model 指定')
        if isinstance(model_spec, str):
            model = load_model(model_spec)
        else:
            model = load_model(model_spec['path'])
    window = (_coerce_datetime(job['window'][0]), _coerce_datetime(job['window'][1]))
    rules = [
        AlarmRule(
            label=str(rule['label']),
            confidence_floor=float(rule.get('confidence_floor', 0.0)),
            repetitions=int(rule['repetitions']),
            dead_time_seconds=float(rule.get('dead_time_seconds', 0.0)),
        )
        for rule in job.get('rules', ())
    ]
    global_checks = tuple(int(i) for i in job.get('frame_checks', ()))
    recordings = []
    for item in job['recordings']:
        checks = tuple(int(i) for i in item.get('frame_checks', ())) + global_checks
        item = dict(item)
        item['frame_checks'] = tuple(sorted(set(checks)))
        recordings.append(_as_recording(item))

    audits_out = []
    report = inspect_archive(
        str(job['asset_id']), model, recordings, window=window, rules=rules,
        coverage_floor=float(job.get('coverage_floor', 0.8)),
        gap_frames=int(job.get('gap_frames', 1)),
        min_frames=int(job.get('min_frames', 2)),
        audits_out=audits_out,
    )
    payload = _incident_payload(report)
    payload['audits'] = [_audit_payload(audit) for audit in audits_out]
    return payload


def _audit_cli(argv):
    parser = argparse.ArgumentParser(
        prog='archive audit', description='核查单个归档 WAV 的指定录音帧。')
    parser.add_argument('--model', required=True)
    parser.add_argument('--wav', required=True)
    parser.add_argument('--frames', default='',
                        help='逗号分隔的帧序号，如 0,1,2,128；留空则只输出门槛')
    parser.add_argument('--recorder', default='')
    parser.add_argument('--file-id', default='')
    parser.add_argument('--out')
    args = parser.parse_args(argv)

    indices = [int(part) for part in args.frames.split(',') if part.strip()]
    model = load_model(args.model)
    audit = audit_wav(args.wav, model, indices or None,
                      recorder=args.recorder, file_id=args.file_id)
    text = json.dumps(_audit_payload(audit), ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as stream:
            stream.write(text + '\n')
    else:
        print(text)
    return 0


def _job_cli(argv):
    parser = argparse.ArgumentParser(
        prog='archive job', description='按作业 JSON 执行归档 WAV 完整巡检。')
    parser.add_argument('job_file')
    parser.add_argument('--model', help='覆盖作业中的模型制品路径')
    parser.add_argument('--out', help='结果 JSON 输出路径（默认标准输出）')
    args = parser.parse_args(argv)

    with open(args.job_file, 'r', encoding='utf-8') as stream:
        job = json.load(stream)
    model = load_model(args.model) if args.model else None
    payload = run_archive_job(job, model=model)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as stream:
            stream.write(text + '\n')
    else:
        print(text)
    return 0


def main(argv=None):
    """命令行入口：

    * ``archive job <job.json> [--model M] [--out F]``
    * ``archive audit --model M --wav W [--frames 0,1] [--out F]``
    * ``archive <job.json>``（直接给作业文件，等价于 job 子命令）
    """
    if argv is None:
        argv = sys.argv[1:]
    if not argv or argv[0] in {'-h', '--help'}:
        print(__doc__)
        print('用法: python3 -m examples.archive_inspect job <job.json> [...]')
        print('      python3 -m examples.archive_inspect audit --model M --wav W '
              '[--frames 0,1,2]')
        return 2 if not argv else 0
    command, rest = argv[0], argv[1:]
    if command == 'audit':
        return _audit_cli(rest)
    if command == 'job':
        return _job_cli(rest)
    # 兼容省略子命令的写法：带 --wav 的帧核查，或直接给出作业 JSON 路径。
    if '--wav' in argv:
        return _audit_cli(argv)
    if os.path.exists(command):
        return _job_cli(argv)
    print(f'无法识别的参数: {argv!r}；请使用 job <job.json> 或 audit --model ... --wav ...')
    return 2


# 便于按领域措辞导入的别名（均在全部公共函数定义之后）。
stream_detect = detect_archive
check_frames = audit_wav
stream_inspect_asset = inspect_archive


if __name__ == '__main__':
    raise SystemExit(main())
