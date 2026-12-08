"""校准后的训练、逐帧分类与巡检覆盖的离线对照工作流。

用同一批固定输入分别作用于参考物理录音和经半增益、双增益并加入不会
削波的固定零位的采集录音：

- 训练剪辑与巡检录音都可附带线性增益、零位校正和不可用采样区间；
- 检测与巡检入口共用校准后的物理响度口径；
- 显式不可用的样本不训练、不估计底噪、不桥接告警，并从巡检覆盖扣除，
  但仍按实测有效覆盖决定是否补录；
- 没有校准信息的旧录音按原物理口径处理。

运行时以 JSON 输出对照结果，并断言校准前后事件落在同一采样点、逐帧
分类理由一致、置信度绝对误差不超过 1e-6。
"""

import json
import sys
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from math import sin, tau

from reedcall_acoustics import (AlarmRule, AnnotatedClip, Recording, Signal, detect,
                                inspect_asset, label_frames, train)
from reedcall_acoustics.calibration import Calibration, overlaps
from reedcall_acoustics.noise_floor import estimate

RATE = 4000
QUIET = (0.0,) * 1024
# 半增益、双增益，并加入不会削波的固定零位。
RECORDED = ((0.5, 0.2), (2.0, -0.15))
TOLERANCE = 1e-6


def tone(freq, seconds, amplitude=0.3):
    return tuple(amplitude * sin(tau * freq * n / RATE) for n in range(round(RATE * seconds)))


def recorded(value, gain, offset):
    """以设备记录口径包装物理样本（元组或 Signal），并附带校准元数据。"""
    samples = value.samples if isinstance(value, Signal) else value
    return Signal(RATE, tuple(gain * sample + offset for sample in samples),
                  Calibration(gain=gain, offset=offset))


def reference_model():
    return train((AnnotatedClip('low_call', Signal(RATE, QUIET + tone(375, 0.45) + QUIET)),
                  AnnotatedClip('high_call', Signal(RATE, QUIET + tone(1125, 0.45) + QUIET))),
                 energy_floor=0.025)


def mixed_model():
    """两类采集器混用训练：分别用半增益与双增益采集器。"""
    return train((AnnotatedClip('low_call', recorded(QUIET + tone(375, 0.45) + QUIET, *RECORDED[0])),
                  AnnotatedClip('high_call', recorded(QUIET + tone(1125, 0.45) + QUIET, *RECORDED[1]))),
                 energy_floor=0.025)


def uncalibrated(values, gain, offset):
    """只有设备增益与零位、没有校准信息时按原物理口径处理。"""
    return Signal(RATE, tuple(gain * sample + offset for sample in values))


# 同一批固定输入：安静段、两类可区分异常声、一段临近拒判门槛的声音。
FIXED = {
    'quiet': QUIET * 4,
    'low_call': QUIET + tone(375, 0.32) + QUIET,
    'high_call': QUIET + tone(1125, 0.32) + QUIET,
    'near_limit': (0.0,) * 896 + tone(557, 0.32) + QUIET,
}


def dicts(events):
    return [asdict(event) for event in events]


def frame_records(frames):
    return [dict(asdict(frame), seconds=frame.start / RATE) for frame in frames]


def comparable(left, right):
    """检查事件是否对应到同一采样点且标签与置信度一致。"""
    if len(left) != len(right):
        return False
    return all(a['label'] == b['label']
               and round(a['start'] * RATE) == round(b['start'] * RATE)
               and round(a['end'] * RATE) == round(b['end'] * RATE)
               and abs(a['confidence'] - b['confidence']) <= TOLERANCE
               for a, b in zip(left, right, strict=True))


def compare():
    model, mixed = reference_model(), mixed_model()
    reference, calibrated, frames = {}, {}, {}
    for name, values in FIXED.items():
        reference[name] = dicts(detect(Signal(RATE, values), model))
        frames[name] = frame_records(label_frames(Signal(RATE, values), model))
        for gain, offset in RECORDED:
            key = f'{name}@{gain:g}x{offset:+g}'
            calibrated[key] = dicts(detect(recorded(values, gain, offset), model))
            frames[key] = frame_records(label_frames(recorded(values, gain, offset), model))
    body = FIXED['low_call'] + QUIET + FIXED['high_call']
    training = {'reference': dicts(detect(Signal(RATE, body), model)),
                'mixed': dicts(detect(recorded(body, *RECORDED[0]), mixed))}
    checks = []
    for name in FIXED:
        for gain, offset in RECORDED:
            key = f'{name}@{gain:g}x{offset:+g}'
            events_match = comparable(calibrated[key], reference[name])
            frame_identity = [(f['start'], f['label'], f['reason'], f['usable'])
                              for f in frames[key]]
            frame_reference = [(f['start'], f['label'], f['reason'], f['usable'])
                               for f in frames[name]]
            errors = [abs(f['confidence'] - b['confidence'])
                      for f, b in zip(frames[key], frames[name], strict=True)]
            checks.append({'case': key, 'events_match': events_match,
                           'frames_match': frame_identity == frame_reference,
                           'confidence_error': max(errors, default=0.0),
                           'within_tolerance': max(errors, default=0.0) <= TOLERANCE
                           and events_match and frame_identity == frame_reference})
    # 没有校准信息的旧录音按原物理口径处理：设备零位被当作真实声压。
    legacy = uncalibrated(FIXED['low_call'], *RECORDED[0])
    legacy_events = dicts(detect(legacy, model))
    return {'reference': reference, 'calibrated': calibrated, 'frames': frames,
            'training': training, 'checks': checks,
            'training_boundaries_match': comparable(training['reference'], training['mixed']),
            'all_within_tolerance': all(check['within_tolerance'] for check in checks),
            'legacy_uncalibrated': {'calibration': legacy.calibration, 'events': legacy_events,
                                    'matches_reference': comparable(legacy_events,
                                                                    reference['low_call'])},
            'remaining_divergence': '没有校准信息的旧录音不做增益/零位还原，' +
                                    '因此与参考录音的置信度差异体现原物理口径。'}


def unavailable_case():
    """不可用时段即使看似安静，也不能训练、估底噪或桥接告警。"""
    model = reference_model()
    values = (QUIET + tone(375, 0.32) + (0.0,) * 128 + tone(375, 0.32)
              + (0.0,) * 256 + tone(375, 0.32) + QUIET)
    quiet_hole = (3712, 3968)          # 一段看似安静的 64 ms 缺口
    tone_hole = (1024, 2824)           # 完整覆盖第一段异常声的时段
    guarded = Signal(RATE, values, Calibration(unavailable=[quiet_hole]))
    plain = detect(Signal(RATE, values), model)
    guarded_events = detect(guarded, model)

    training = {}
    scenarios = {
        # 缺口只落在安静尾部：有声音段仍可训练，缺口样本不参与。
        'quiet_hole_clip': (AnnotatedClip('low_call', Signal(RATE, QUIET + tone(375, 0.45) + QUIET),
                                          Calibration(unavailable=[quiet_hole])),
                            AnnotatedClip('high_call', Signal(RATE, QUIET + tone(1125, 0.45) + QUIET),
                                          Calibration()),
                            AnnotatedClip('low_call', Signal(RATE, QUIET + tone(375, 0.45) + QUIET),
                                          Calibration())),
        # 缺口完整覆盖该类的有声段：不可用样本不能训练，必须拒绝。
        'tone_hole_clip': (AnnotatedClip('low_call', Signal(RATE, QUIET + tone(375, 0.45) + QUIET),
                                         Calibration(unavailable=[tone_hole])),
                           AnnotatedClip('high_call', Signal(RATE, QUIET + tone(1125, 0.45) + QUIET),
                                         Calibration()),
                           AnnotatedClip('low_call', Signal(RATE, QUIET + tone(375, 0.45) + QUIET),
                                         Calibration())),
    }
    for name, cases in scenarios.items():
        try:
            train(cases)
        except ValueError as error:
            training[name] = str(error)
        else:
            training[name] = 'accepted'

    # 不可用样本即使看似安静或恰好很响，也不能进入底噪估计。
    noisy = (0.0,) * 128 + tone(375, 0.6) + (0.0,) * 384 + tone(375, 0.32, 0.055) + (0.0,) * 512
    loud_hole = (128, 128 + round(RATE * 0.6))
    noisy_signal = Signal(RATE, noisy, Calibration(unavailable=[loud_hole]))
    observations = model.grid.observations(noisy_signal)
    _, _, occupied = model.grid.physical(noisy_signal)
    floor_naive = estimate(observations, model.energy_floor)
    floor_guarded = estimate([obs for obs in observations
                              if not overlaps(obs.start, obs.width, occupied)],
                             model.energy_floor)
    naive_calls = sum(f.label == 'low_call' for f in label_frames(Signal(RATE, noisy), model))
    guarded_calls = sum(f.label == 'low_call' for f in label_frames(noisy_signal, model))

    base = datetime(2026, 6, 18, 9, tzinfo=timezone.utc)
    rules = (AlarmRule('low_call', 0.1, 2, 0.0),)
    window = (base, base + timedelta(seconds=len(values) / RATE))
    quiet_report = inspect_asset('fan-C7', model,
                                 (Recording('mic-a', 'hole', 'fan-C7', base, Signal(RATE, values)),),
                                 window=window, rules=rules, coverage_floor=0.99)
    guarded_report = inspect_asset('fan-C7', model,
                                   (Recording('mic-a', 'hole', 'fan-C7', base, guarded),),
                                   window=window, rules=rules, coverage_floor=0.99)
    tone_guarded = Signal(RATE, values, Calibration(unavailable=[tone_hole]))
    tone_report = inspect_asset('fan-C7', model,
                                (Recording('mic-a', 'hole-tone', 'fan-C7', base, tone_guarded),),
                                window=window, rules=rules, coverage_floor=0.8)
    return {
        'plain_events': dicts(plain),
        'guarded_events': dicts(guarded_events),
        'guarded_frames': frame_records(label_frames(guarded, model)),
        'training': training,
        'plain_coverage': quiet_report.coverage,
        'plain_decision': quiet_report.decision,
        'guarded_coverage': guarded_report.coverage,
        'guarded_decision': guarded_report.decision,
        'plain_incidents': len(quiet_report.incidents['low_call']),
        'guarded_incidents': len(guarded_report.incidents['low_call']),
        'tone_hole_coverage': tone_report.coverage,
        'tone_hole_decision': tone_report.decision,
        'tone_hole_incidents': len(tone_report.incidents['low_call']),
        'quiet_hole': quiet_hole,
        'tone_hole': tone_hole,
        'loud_hole': loud_hole,
        'floor_naive': floor_naive,
        'floor_guarded': floor_guarded,
        'naive_call_frames': naive_calls,
        'guarded_call_frames': guarded_calls,
        'total_samples': len(values),
        'sample_rate': RATE,
    }


def run(case=None):
    if case == 'compare':
        return compare()
    if case == 'unavailable':
        return unavailable_case()
    if case is not None:
        raise ValueError(f'未知校准工作流 {case}')
    return {'compare': compare(), 'unavailable': unavailable_case()}


if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1] if len(sys.argv) > 1 else None),
                     ensure_ascii=False, indent=2))
