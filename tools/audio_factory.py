"""生成任务规格中的全部对照与性能负载 WAV（确定性、纯标准库）。

目录约定：所有生成物放在传入的数据目录下（默认 /workspace/data/generated），
脚本本身位于 /workspace/tools，不在数据目录内运行任何解释器。
"""

from __future__ import annotations

import json
import math
import os
import struct
import wave
from array import array
from datetime import datetime, timezone, timedelta

WORKSPACE = '/workspace'
RATE_MAIN = 4000
RATE_SHORT = 8000
T0 = datetime(2026, 12, 8, 0, 0, 0, tzinfo=timezone.utc)

BEARING_FREQ = 375      # 对应冻结模型类别 bearing_alarm
CHIME_FREQ = 1125       # 对应冻结模型类别 fan_chime


# ---------------------------------------------------------------------------
# 基础合成
# ---------------------------------------------------------------------------

def sine_samples(rate, freq, seconds, amplitude=0.56, phase=0.0):
    count = round(rate * seconds)
    return [amplitude * math.sin(2.0 * math.pi * freq * n / rate + phase)
            for n in range(count)]


def silence_samples(count):
    return [0.0] * count


def background_bed(rate, seconds, tone_freq=125.0, tone_amp=0.03, noise_amp=0.004, seed=12345):
    """确定性低频哼声 + 轻噪声；哼声频率按分析窗整数周期选取以稳定帧 RMS。"""
    count = round(rate * seconds)
    out = []
    state = seed & 0xffffffff
    for n in range(count):
        state = (1103515245 * state + 12345) & 0x7fffffff
        noise = ((state >> 16) / 32768.0) * 2.0 - 1.0
        hum = tone_amp * math.sin(2.0 * math.pi * tone_freq * n / rate)
        out.append(hum + noise_amp * noise)
    return out


def write_wav_floats(path, rate, values):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, 'wb') as stream:
        stream.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        # 分块打包，避免超大参数列表
        chunk = 8192
        for begin in range(0, len(values), chunk):
            part = values[begin:begin + chunk]
            stream.writeframes(struct.pack('<' + 'h' * len(part),
                                           *[max(-32768, min(32767, round(32767 * v)))
                                             for v in part]))
    return path


def write_wav_int16(path, rate, pcm):
    """pcm 为 array('h')；分块写盘。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, 'wb') as stream:
        stream.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        chunk = 1 << 20
        for begin in range(0, len(pcm), chunk):
            stream.writeframes(pcm[begin:begin + chunk].tobytes())
    return path


def overlay_tone(pcm_int, rate, start_seconds, freq, seconds, amplitude=0.56):
    """在 int16 数组的指定时间位置叠加正弦（原地）。"""
    start = round(start_seconds * rate)
    count = round(rate * seconds)
    for n in range(count):
        idx = start + n
        if 0 <= idx < len(pcm_int):
            pcm_int[idx] = max(-32768, min(32767,
                               pcm_int[idx] + round(32767 * amplitude *
                                                     math.sin(2 * math.pi * freq * n / rate))))


def float_to_int16(values):
    return array('h', (max(-32768, min(32767, round(32767 * v))) for v in values))


# ---------------------------------------------------------------------------
# 对照夹具
# ---------------------------------------------------------------------------

def build_threshold_straddle(data_dir):
    """门槛两侧的弱响声：整段以静音为主 -> 估计底噪 = 基线 0.025。"""
    rate = RATE_MAIN
    total_seconds = 20.0
    values = [0.0] * round(rate * total_seconds)

    def place_tone(at_second, freq, seconds, amplitude):
        tone = sine_samples(rate, freq, seconds, amplitude)
        start = round(at_second * rate)
        for i, value in enumerate(tone):
            values[start + i] = value

    # 弱响位于 375 Hz 机械声类别；A=0.028 -> 帧 RMS 约 0.0198（门槛下）
    place_tone(3.0, BEARING_FREQ, 1.0, 0.028)
    # A=0.040 -> 帧 RMS 约 0.0283（门槛上，仍远弱于训练样本 0.56）
    place_tone(8.0, BEARING_FREQ, 1.0, 0.040)
    # 再放一个明确的强机械声作为锚点
    place_tone(14.0, BEARING_FREQ, 0.5, 0.56)

    path = os.path.join(data_dir, 'control', 'weak_threshold_4k.wav')
    write_wav_floats(path, rate, values)
    return path


def build_same_prefix_pair(data_dir):
    """前段完全相同、后段背景不同的两份录音。"""
    rate = RATE_MAIN
    prefix_seconds = 6.0
    tail_seconds = 10.0

    prefix_bg = background_bed(rate, prefix_seconds, tone_freq=125.0, tone_amp=0.0424,
                              noise_amp=0.004, seed=7)
    # 共享前缀中放一个强机械声
    anchor = sine_samples(rate, BEARING_FREQ, 0.5, 0.56)
    at = round(2.0 * rate)
    for i, value in enumerate(anchor):
        prefix_bg[at + i] += value

    tail_quiet = [0.0] * round(rate * tail_seconds)
    tail_other = background_bed(rate, tail_seconds, tone_freq=250.0, tone_amp=0.113,
                                noise_amp=0.01, seed=99)

    values_a = prefix_bg + tail_quiet
    values_b = prefix_bg + tail_other

    path_a = os.path.join(data_dir, 'control', 'same_prefix_quiet_tail_4k.wav')
    path_b = os.path.join(data_dir, 'control', 'same_prefix_noisy_tail_4k.wav')
    write_wav_floats(path_a, rate, values_a)
    write_wav_floats(path_b, rate, values_b)
    return path_a, path_b


def build_tail_variants(data_dir):
    """尾部不足一帧的若干长度（尾样点数 < hop=128），外加不足一窗的文件。"""
    paths = []
    base = sine_samples(RATE_MAIN, BEARING_FREQ, 0.5, 0.56)
    lead = [0.0] * 4096
    body = lead + base + [0.0] * 4096
    for tag, tail in (('tail1', 1), ('tail37', 37), ('tail127', 127)):
        values = body + [0.0] * tail
        path = os.path.join(data_dir, 'control', f'{tag}_4k.wav')
        write_wav_floats(path, RATE_MAIN, values)
        paths.append(path)
    # 整份录音只有 100 个样本（< 分析窗 256）：不产生任何分析帧
    tiny_path = os.path.join(data_dir, 'control', 'tiny_4k.wav')
    write_wav_floats(tiny_path, RATE_MAIN, [0.0] * 100)
    paths.append(tiny_path)
    return paths


def build_collector_overlap(data_dir):
    """两台采集器重叠录音（4 kHz 与 8 kHz），含同一事件的双来源证据。"""
    # mic-a：4 kHz，30 s，起点 T0；绝对 15 s 与 26 s 各一次 bearing
    rate_a = RATE_MAIN
    a = [0.0] * round(rate_a * 30.0)
    for at, freq, secs, amp in ((15.0, BEARING_FREQ, 0.5, 0.56),
                                (26.0, BEARING_FREQ, 0.5, 0.56),
                                (21.0, CHIME_FREQ, 0.4, 0.5)):
        tone = sine_samples(rate_a, freq, secs, amp)
        start = round(at * rate_a)
        for i, value in enumerate(tone):
            a[start + i] = value
    path_a = os.path.join(data_dir, 'control', 'collector_mic_a_4k.wav')
    write_wav_floats(path_a, rate_a, a)

    # mic-b：8 kHz，60 s，起点 T0+10s -> 与 mic-a 在 [T0+10,T0+30] 重叠；
    # 绝对 15 s（本地 5 s）的同一 bearing 事件；绝对 27 s（本地 17 s）一个 chime
    rate_b = RATE_SHORT
    b = background_bed(rate_b, 60.0, tone_freq=125.0, tone_amp=0.004, noise_amp=0.002, seed=31)
    for at_absolute, freq, secs, amp in ((15.0, BEARING_FREQ, 0.5, 0.5),
                                         (27.0, CHIME_FREQ, 0.4, 0.5)):
        local = at_absolute - 10.0
        tone = sine_samples(rate_b, freq, secs, amp)
        start = round(local * rate_b)
        for i, value in enumerate(tone):
            b[start + i] += value
    path_b = os.path.join(data_dir, 'control', 'collector_mic_b_8k.wav')
    write_wav_floats(path_b, rate_b, b)

    # 同键不同内容（用于重复文件键拒绝）
    other = sine_samples(RATE_MAIN, CHIME_FREQ, 0.5, 0.56) + [0.0] * 8000
    path_dup = os.path.join(data_dir, 'control', 'duplicate_key_other_content.wav')
    write_wav_floats(path_dup, RATE_MAIN, other)
    return path_a, path_b, path_dup


def build_bridge_fixture(data_dir, model):
    """用参考管线调参，生成确实包含“可桥接单安静间隙”的 WAV。

    返回路径与调参元信息。搜索信号排布使参考逐帧标签出现
    ``同类运行 - 单个 quiet 帧 - 同类运行``。
    """
    import sys
    sys.path.insert(0, WORKSPACE)
    from reedcall_acoustics import label_frames
    from reedcall_acoustics.label_runs import runs

    rate = RATE_MAIN
    width, hop = 256, 128
    out_path = os.path.join(data_dir, 'control', 'bridge_gap_4k.wav')
    best = None

    # 搜索：两段 375 短声，扫描段长、间隔、幅度与整体偏移。
    for burst_len in (192, 256, 320, 384, 512, 640):
        for gap in (128, 192, 256, 320, 384, 512, 640, 768):
            for amp in (0.35, 0.56, 0.8):
                total = 8192 + burst_len * 2 + gap + 8192
                values = [0.0] * total
                pos1 = 4096
                pos2 = pos1 + burst_len + gap
                t1 = sine_samples(rate, BEARING_FREQ, burst_len / rate, amp)
                t2 = sine_samples(rate, BEARING_FREQ, burst_len / rate, amp)
                for i, v in enumerate(t1):
                    values[pos1 + i] = v
                for i, v in enumerate(t2):
                    values[pos2 + i] = v
                path = os.path.join(data_dir, 'control', '_bridge_candidate.wav')
                write_wav_floats(path, rate, values)
                from reedcall_acoustics import read_wave
                frames = label_frames(read_wave(open(path, 'rb')), model)
                groups = runs(frames)
                for gi in range(1, len(groups) - 1):
                    label, s, e = groups[gi]
                    left = groups[gi - 1][0]
                    right = groups[gi + 1][0]
                    if (label == 'quiet' and e - s == 1 and left == right == 'bearing_alarm'
                            and left not in {'quiet', 'unknown'}):
                        best = (path, burst_len, gap, amp, (s, e), len(frames))
                        break
                if best:
                    break
            if best:
                break
        if best:
            break

    if best is None:
        # 兜底：直接复制一个规则合成文件，验证脚本会报告桥接结构缺失
        values = [0.0] * 12000
        write_wav_floats(out_path, rate, values)
        return out_path, {'found': False}

    chosen_path, burst_len, gap, amp, gap_span, nframes = best
    os.replace(chosen_path, out_path)
    meta = {'found': True, 'burst_len': burst_len, 'gap_samples': gap,
            'amplitude': amp, 'gap_frame_span': list(gap_span), 'frame_count': nframes}
    with open(os.path.join(data_dir, 'control', 'bridge_meta.json'), 'w', encoding='utf-8') as stream:
        json.dump(meta, stream, ensure_ascii=False, indent=2)
    return out_path, meta


# ---------------------------------------------------------------------------
# 性能固定负载
# ---------------------------------------------------------------------------

def build_perf_load(data_dir):
    perf_dir = os.path.join(data_dir, 'perf')
    os.makedirs(perf_dir, exist_ok=True)

    long_path = os.path.join(perf_dir, 'long_4khz_4h_mono_s16.wav')
    long_samples = 4 * 3600 * RATE_MAIN  # 57,600,000
    pcm = array('h', [0]) * long_samples
    # 极轻的周期性背景（每小时开头 4 秒），不改变整段底噪口径（仍由基线钳制）
    hum = sine_samples(RATE_MAIN, 125.0, 4.0, amplitude=0.002)
    for hour in range(4):
        base = hour * 3600 * RATE_MAIN
        for n in range(round(RATE_MAIN * 4.0)):
            pcm[base + n] = max(-32768, min(32767, pcm[base + n] + round(32767 * hum[n])))
    # 稀疏保留两类机械声
    bearing_times = (600.0, 3600.0, 7200.0, 10800.0, 13200.0)
    chime_times = (1800.0, 5400.0, 9000.0, 12600.0)
    for t in bearing_times:
        overlay_tone(pcm, RATE_MAIN, t, BEARING_FREQ, 0.5, 0.56)
    for t in chime_times:
        overlay_tone(pcm, RATE_MAIN, t, CHIME_FREQ, 0.5, 0.56)
    write_wav_int16(long_path, RATE_MAIN, pcm)
    del pcm

    short_path = os.path.join(perf_dir, 'overlap_1min_8khz_mono_s16.wav')
    short_samples = 60 * RATE_SHORT
    spcm = array('h', [0]) * short_samples
    overlay_tone(spcm, RATE_SHORT, 0.2, BEARING_FREQ, 0.5, 0.5)   # 绝对 7200.2，与长录音 2h 事件同次告警
    overlay_tone(spcm, RATE_SHORT, 30.0, CHIME_FREQ, 0.4, 0.5)
    write_wav_int16(short_path, RATE_SHORT, spcm)

    job = {
        'asset_id': 'fan-C7',
        'window': [T0.isoformat(), (T0 + timedelta(hours=4)).isoformat()],
        'coverage_floor': 0.8,
        'gap_frames': 1,
        'min_frames': 2,
        'rules': [
            {'label': 'bearing_alarm', 'confidence_floor': 0.2,
             'repetitions': 2, 'dead_time_seconds': 1.0},
            {'label': 'fan_chime', 'confidence_floor': 0.2,
             'repetitions': 2, 'dead_time_seconds': 1.0},
        ],
        'recordings': [
            {'recorder': 'collector-long', 'file_id': 'shift-4h-4k', 'asset_id': 'fan-C7',
             'captured_at': T0.isoformat(), 'path': long_path,
             'frame_checks': [0, 1000, 224999, 449998]},
            {'recorder': 'collector-short', 'file_id': 'overlap-1m-8k', 'asset_id': 'fan-C7',
             'captured_at': (T0 + timedelta(hours=2)).isoformat(), 'path': short_path,
             'frame_checks': [0, 900, 1873]},
        ],
    }
    job_path = os.path.join(perf_dir, 'perf_job.json')
    with open(job_path, 'w', encoding='utf-8') as stream:
        json.dump(job, stream, ensure_ascii=False, indent=2)
    return long_path, short_path, job_path


def build_control_jobs(data_dir, paths):
    """为对照场景写出巡检作业 JSON（含双采集器重叠与异设备排除）。"""
    control_dir = os.path.join(data_dir, 'control')
    t0 = T0
    overlap_job = {
        'asset_id': 'fan-C7',
        'window': [t0.isoformat(), (t0 + timedelta(seconds=30)).isoformat()],
        'coverage_floor': 0.8,
        'rules': [
            {'label': 'bearing_alarm', 'confidence_floor': 0.2,
             'repetitions': 2, 'dead_time_seconds': 0.1},
            {'label': 'fan_chime', 'confidence_floor': 0.2,
             'repetitions': 2, 'dead_time_seconds': 0.1},
        ],
        'recordings': [
            {'recorder': 'mic-a', 'file_id': 'collector-mic-a-4k', 'asset_id': 'fan-C7',
             'captured_at': t0.isoformat(),
             'path': os.path.join(control_dir, 'collector_mic_a_4k.wav'),
             'frame_checks': [0, 300, 600]},
            {'recorder': 'mic-b', 'file_id': 'collector-mic-b-8k', 'asset_id': 'fan-C7',
             'captured_at': (t0 + timedelta(seconds=10)).isoformat(),
             'path': os.path.join(control_dir, 'collector_mic_b_8k.wav'),
             'frame_checks': [0, 100, 400]},
            # 异设备录音必须被排除
            {'recorder': 'mic-x', 'file_id': 'other-asset', 'asset_id': 'fan-C9',
             'captured_at': t0.isoformat(),
             'path': os.path.join(control_dir, 'collector_mic_a_4k.wav')},
        ],
    }
    path = os.path.join(control_dir, 'overlap_job.json')
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(overlap_job, stream, ensure_ascii=False, indent=2)

    dup_job = {
        'asset_id': 'fan-C7',
        'window': [t0.isoformat(), (t0 + timedelta(seconds=30)).isoformat()],
        'rules': [{'label': 'bearing_alarm', 'confidence_floor': 0.2,
                   'repetitions': 2, 'dead_time_seconds': 0.1}],
        'recordings': [
            {'recorder': 'mic-a', 'file_id': 'same-key', 'asset_id': 'fan-C7',
             'captured_at': t0.isoformat(),
             'path': os.path.join(control_dir, 'collector_mic_a_4k.wav')},
            {'recorder': 'mic-a', 'file_id': 'same-key', 'asset_id': 'fan-C7',
             'captured_at': t0.isoformat(),
             'path': os.path.join(control_dir, 'duplicate_key_other_content.wav')},
        ],
    }
    dup_path = os.path.join(control_dir, 'duplicate_key_job.json')
    with open(dup_path, 'w', encoding='utf-8') as stream:
        json.dump(dup_job, stream, ensure_ascii=False, indent=2)
    return path, dup_path


def main(data_dir):
    os.makedirs(data_dir, exist_ok=True)
    # 先训练与示例一致的冻结模型（control 调桥接夹具需要）
    import sys
    sys.path.insert(0, WORKSPACE)
    from reedcall_acoustics import Signal, train, AnnotatedClip
    from reedcall_acoustics.model_store import save_model_json

    def chirp(freq, seconds):
        return sine_samples(RATE_MAIN, freq, seconds, 0.56)

    model = train((
        AnnotatedClip('bearing_alarm', Signal(RATE_MAIN, tuple(chirp(BEARING_FREQ, 0.45)))),
        AnnotatedClip('fan_chime', Signal(RATE_MAIN, tuple(chirp(CHIME_FREQ, 0.45)))),
    ))
    model_path = os.path.join(data_dir, 'frozen_model.json')
    save_model_json(model, model_path)

    paths = {}
    paths['threshold'] = build_threshold_straddle(data_dir)
    paths['prefix_pair'] = build_same_prefix_pair(data_dir)
    paths['tails'] = build_tail_variants(data_dir)
    paths['collectors'] = build_collector_overlap(data_dir)
    paths['bridge'], bridge_meta = build_bridge_fixture(data_dir, model)
    paths['bridge_meta'] = bridge_meta
    paths['perf'] = build_perf_load(data_dir)
    paths['jobs'] = build_control_jobs(data_dir, paths)

    manifest = {'data_dir': data_dir, 'model': model_path, 'files': {
        'threshold': paths['threshold'],
        'prefix_a': paths['prefix_pair'][0],
        'prefix_b': paths['prefix_pair'][1],
        'tails': paths['tails'],
        'collector_a': paths['collectors'][0],
        'collector_b': paths['collectors'][1],
        'dup_other': paths['collectors'][2],
        'bridge': paths['bridge'],
        'bridge_meta': bridge_meta,
        'perf_long': paths['perf'][0],
        'perf_short': paths['perf'][1],
        'perf_job': paths['perf'][2],
        'overlap_job': paths['jobs'][0],
        'dup_job': paths['jobs'][1],
    }}
    with open(os.path.join(data_dir, 'fixture_manifest.json'), 'w', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else '/workspace/data/generated'
    main(data_dir)
