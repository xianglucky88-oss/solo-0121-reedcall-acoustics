import io
import json
import struct
import sys
import wave
from dataclasses import asdict
from math import sin, tau
from reedcall_acoustics import AnnotatedClip, Event, Signal, detect, evaluate, evaluate_reviewed, label_frames, read_wave, train

RATE = 4000
from datetime import datetime, timedelta, timezone
from reedcall_acoustics import AlarmRule, Recording, inspect_asset


def chirp(freq, seconds):
    return tuple(0.56 * sin(tau * freq * n / RATE) for n in range(round(RATE * seconds)))


def wav_source(values):
    data = io.BytesIO()
    with wave.open(data, 'wb') as stream:
        stream.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        samples = [round(32767 * sample) for sample in values]
        stream.writeframes(struct.pack('<' + 'h' * len(samples), *samples))
    data.seek(0)
    return data


def case_data():
    quiet = (0.0,) * 1024
    clips = [AnnotatedClip('low_call', Signal(RATE, chirp(375, 0.45))),
             AnnotatedClip('high_call', Signal(RATE, chirp(1125, 0.45)))]
    values = quiet + chirp(375, 0.32) + quiet + chirp(1125, 0.32) + quiet
    return train(clips), read_wave(wav_source(values))


def inspection_demo():
    started = datetime(2026, 6, 18, 9, tzinfo=timezone.utc)
    quiet = (0.0,) * 1024
    model = train((AnnotatedClip('bearing_alarm', Signal(RATE, chirp(375, 0.45))),
                   AnnotatedClip('fan_chime', Signal(RATE, chirp(1125, 0.45)))))
    one_call = quiet + chirp(375, 0.32) + quiet
    pcm = read_wave(wav_source(one_call))
    recordings = (Recording('mic-a', 'segment-501', 'fan-C7', started, pcm),
                  Recording('mic-b', 'segment-311', 'fan-C7', started, pcm),
                  Recording('mic-a', 'segment-502', 'fan-C7', started + timedelta(seconds=2), pcm))
    report = inspect_asset('fan-C7', model, recordings, window=(started, started + timedelta(seconds=3)),
                           rules=(AlarmRule('bearing_alarm', 0.20, 2, 0.1),))
    payload = asdict(report)
    for incident in payload['incidents']['bearing_alarm']:
        for key in ('started', 'ended'):
            incident[key] = incident[key].isoformat()
    return payload


def review_demo():
    # 规格中的四分之一门限样例：贪心先选最高重叠会只配成一条，
    # 全局最优（配对数优先）得到两条命中且无漏报。
    canonical_pred = [
        Event('condenser_fan', 1, 13, recording='clip-001', id='P1'),
        Event('condenser_fan', 0, 5, recording='clip-001', id='P2'),
    ]
    canonical_ref = [
        Event('condenser_fan', 0, 10, recording='clip-001', id='A1'),
        Event('condenser_fan', 8, 18, recording='clip-001', id='A2'),
    ]
    canonical = evaluate_reviewed(
        canonical_pred, canonical_ref, {'clip-001': [(0.0, 18.0)]}, threshold=0.25)

    # 事件跨越审听空档时仍保留一个身份，重叠只按已审听时长计算。
    spanning = evaluate_reviewed(
        [Event('condenser_fan', 0, 10, recording='clip-002', id='P3')],
        [Event('condenser_fan', 0, 10, recording='clip-002', id='A3')],
        {'clip-002': [(0.0, 4.0), (6.0, 10.0)]}, threshold=0.25)

    # 完全未审听的新录音不改变既有分数。
    untouched = evaluate_reviewed(
        canonical_pred + [Event('condenser_fan', 0, 10, recording='clip-003', id='P4')],
        canonical_ref + [Event('condenser_fan', 0, 10, recording='clip-003', id='A4')],
        {'clip-001': [(0.0, 18.0)], 'clip-003': ()}, threshold=0.25)

    return {
        'canonical_threshold_quarter': {
            'threshold': canonical['threshold'],
            'overall': canonical['overall'],
            'by_label': canonical['by_label'],
            'mean_iou': canonical['mean_iou'],
            'pairs': canonical['pair_dicts'],
        },
        'spanning_review_gap': {
            'overall': spanning['overall'],
            'mean_iou': spanning['mean_iou'],
            'pairs': spanning['pair_dicts'],
        },
        'adding_unreviewed_recording': {
            'overall': untouched['overall'],
            'pairs': untouched['pair_dicts'],
            'excluded_predictions': list(untouched['excluded_predictions']),
            'excluded_references': list(untouched['excluded_references']),
        },
    }


def run(case):
    if case == 'inspection':
        return inspection_demo()
    if case in ('review', 'reviewed', 'audit', 'audition', 'review-evaluate', 'review_evaluate'):
        return review_demo()
    model, signal = case_data()
    if case == 'reject':
        values = (0.0,) * 1024 + chirp(750, 0.33) + (0.0,) * 1024
        frames = label_frames(Signal(RATE, values), model)
        return sorted({(frame.label, frame.reason) for frame in frames})
    events = detect(signal, model)
    if case == 'detect':
        return [asdict(event) for event in events]
    if case == 'evaluate':
        return evaluate(events, (Event('low_call', 0.256, 0.576), Event('high_call', 0.832, 1.152)))
    raise ValueError(f'未知工作流 {case}')


if __name__ == '__main__':
    print(json.dumps(run(sys.argv[1]), ensure_ascii=False, indent=2))
