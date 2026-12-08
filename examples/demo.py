import io
import json
import struct
import sys
import wave
from dataclasses import asdict
from math import sin, tau
from reedcall_acoustics import AnnotatedClip, Event, Signal, detect, evaluate, label_frames, read_wave, train

RATE = 4000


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


def run(case):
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
