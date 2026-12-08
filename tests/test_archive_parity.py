"""归档流式入口与整段回放的等价性测试（快速、自包含合成 WAV）。

运行: python3 -m pytest tests/test_archive_parity.py -q
（无 pytest 时也可直接: python3 -I tests/test_archive_parity.py）
"""

import os
import struct
import sys
import wave
from datetime import datetime, timedelta, timezone
from math import sin, tau

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reedcall_acoustics import (  # noqa: E402
    AlarmRule,
    AnnotatedClip,
    ArchiveRecording,
    Recording,
    Signal,
    detect,
    inspect_asset,
    label_frames,
    read_wave,
    train,
)
from reedcall_acoustics.archive import (  # noqa: E402
    _analyze_archive,
    audit_wav,
    detect_archive,
    inspect_archive,
)
from reedcall_acoustics.noise_floor import estimate as estimate_floor  # noqa: E402

RATE = 4000
T0 = datetime(2026, 6, 18, 9, 0, 0, tzinfo=timezone.utc)


def chirp(freq, seconds, amplitude=0.56):
    return tuple(amplitude * sin(tau * freq * n / RATE)
                 for n in range(round(RATE * seconds)))


@pytest.fixture(scope='module')
def model():
    return train((
        AnnotatedClip('bearing_alarm', Signal(RATE, chirp(375, 0.45))),
        AnnotatedClip('fan_chime', Signal(RATE, chirp(1125, 0.45))),
    ))


def write_wav(path, values, rate=RATE):
    with wave.open(str(path), 'wb') as stream:
        stream.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        samples = [max(-32768, min(32767, round(32767 * v))) for v in values]
        stream.writeframes(struct.pack('<' + 'h' * len(samples), *samples))


@pytest.fixture()
def recording_wav(tmp_path):
    quiet = [0.0] * 1024
    values = quiet + list(chirp(375, 0.32)) + quiet + list(chirp(1125, 0.32)) + quiet
    path = tmp_path / 'rec.wav'
    write_wav(path, values)
    return path, values


def test_floor_and_all_frames_match_reference(recording_wav, model):
    path, _ = recording_wav
    sig = read_wave(open(path, 'rb'))
    ref_frames = label_frames(sig, model)
    ref_floor = estimate_floor(model.grid.extract(sig), model.energy_floor)

    audit = audit_wav(path, model, frame_indices=list(range(len(ref_frames))))
    assert abs(audit.noise_floor - ref_floor) <= 1e-9
    assert len(audit.frames) == len(ref_frames)
    for got, ref in zip(audit.frames, ref_frames):
        assert (got.label, got.reason) == (ref.label, ref.reason)
        assert abs(got.confidence - ref.confidence) <= 1e-9


def test_events_have_same_labels_and_half_open_boundaries(recording_wav, model):
    path, _values = recording_wav
    # 对照必须解码同一份 WAV（16 位 PCM 量化后的样本），与归档入口同输入。
    sig = read_wave(open(path, 'rb'))
    ref_events = detect(sig, model)
    arc_events = detect_archive(path, model)
    assert [(e.label, e.start, e.end) for e in arc_events] == \
           [(e.label, e.start, e.end) for e in ref_events]
    for a, b in zip(arc_events, ref_events):
        assert abs(a.confidence - b.confidence) <= 1e-9


def test_inspection_parity_with_overlap_sources(tmp_path, model):
    quiet = [0.0] * 2048
    a_values = quiet + list(chirp(375, 0.5)) + [0.0] * 4096 + list(chirp(375, 0.5))
    path_a = tmp_path / 'mic_a.wav'
    write_wav(path_a, a_values)

    # 8 kHz 第二采集器，事件绝对时间与 mic-a 第一次响声重叠
    rate_b = 8000
    b_values = [0.0] * round(rate_b * 2.0)
    tone = [0.5 * sin(tau * 375 * n / rate_b) for n in range(round(rate_b * 0.5))]
    start = round(0.5 * rate_b)
    for i, v in enumerate(tone):
        b_values[start + i] += v
    path_b = tmp_path / 'mic_b_8k.wav'
    write_wav(path_b, b_values, rate=rate_b)

    window = (T0, T0 + timedelta(seconds=12))
    rules = [AlarmRule('bearing_alarm', 0.20, 2, 0.1)]

    ref = inspect_asset('fan-C7', model, [
        Recording('mic-a', 'seg-a', 'fan-C7', T0, read_wave(open(path_a, 'rb'))),
        Recording('mic-b', 'seg-b', 'fan-C7', T0, read_wave(open(path_b, 'rb'))),
    ], window=window, rules=rules)

    audits = []
    arc = inspect_archive('fan-C7', model, [
        ArchiveRecording('mic-a', 'seg-a', 'fan-C7', T0, str(path_a), frame_checks=(0, 5)),
        # 与 mic-a 同一绝对时基起点：8 kHz 文件中的同一 375 Hz 响声落在同一事件窗
        ArchiveRecording('mic-b', 'seg-b', 'fan-C7', T0, str(path_b), frame_checks=(0, 10)),
    ], window=window, rules=rules, audits_out=audits)

    assert arc.decision == ref.decision == 'inspect'
    assert arc.coverage == ref.coverage
    assert set(arc.incidents) == set(ref.incidents)
    ref_inc = ref.incidents['bearing_alarm']
    arc_inc = arc.incidents['bearing_alarm']
    assert len(arc_inc) == len(ref_inc) == 2
    merged = arc_inc[0]
    assert {tuple(s) for s in merged.sources} == {('mic-a', 'seg-a'), ('mic-b', 'seg-b')}
    assert merged.started == ref_inc[0].started
    assert merged.ended == ref_inc[0].ended
    assert abs(merged.strongest_confidence - ref_inc[0].strongest_confidence) <= 1e-9
    assert len(audits) == 2 and all(a.noise_floor >= model.energy_floor for a in audits)


def test_duplicate_key_different_content_rejected(tmp_path, model):
    path1 = tmp_path / 'one.wav'
    path2 = tmp_path / 'two.wav'
    write_wav(path1, [0.0] * 4096 + list(chirp(375, 0.4)) + [0.0] * 4096)
    write_wav(path2, [0.0] * 4096 + list(chirp(1125, 0.4)) + [0.0] * 4096)
    window = (T0, T0 + timedelta(seconds=5))
    rules = [AlarmRule('bearing_alarm', 0.2, 2, 0.1)]
    with pytest.raises(ValueError, match='同一录音标识'):
        inspect_archive('fan-C7', model, [
            ArchiveRecording('mic-a', 'key', 'fan-C7', T0, str(path1)),
            ArchiveRecording('mic-a', 'key', 'fan-C7', T0, str(path2)),
        ], window=window, rules=rules)


def test_tail_short_and_empty_file(tmp_path, model):
    path = tmp_path / 'tail.wav'
    write_wav(path, [0.0] * 300 + list(chirp(375, 0.2)) + [0.0] * 100 + [0.0] * 37)
    res = _analyze_archive(path, model, None, collect_events=True)
    ref_sig = read_wave(open(path, 'rb'))
    assert res['frame_count'] == len(label_frames(ref_sig, model))

    tiny = tmp_path / 'tiny.wav'
    write_wav(tiny, [0.0] * 100)
    audit = audit_wav(tiny, model)
    assert audit.frame_count == 0
    assert audit.noise_floor == model.energy_floor
    assert detect_archive(tiny, model) == ()


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
