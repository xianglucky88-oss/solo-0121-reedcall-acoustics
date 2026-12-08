"""读取 WAV 容器并验证帧数与编码。"""

import wave
from .calibration import Calibration, merge
from .pcm import mono16
from .signal import Signal

def read_wave(source, *, calibration=None, gain=None, offset=None, zero=None,
              unavailable=None, unavailable_samples=None):
    """读取 WAV；可选校准元数据随信号一起返回。

    没有校准信息时与原行为一致：返回裸物理口径的 ``Signal``。
    """
    with wave.open(source, 'rb') as stream:
        if stream.getsampwidth() != 2 or stream.getcomptype() != 'NONE':
            raise ValueError('需要无压缩 16 位 PCM WAV')
        count = stream.getnframes()
        raw = stream.readframes(count)
        if len(raw) != count * stream.getnchannels() * 2:
            raise ValueError('WAV 数据块被截断')
        signal = Signal(stream.getframerate(), mono16(raw, stream.getnchannels()))
    metadata = merge(calibration, gain=gain, offset=offset, zero=zero,
                     unavailable=unavailable, unavailable_samples=unavailable_samples)
    if metadata is None:
        return signal
    if metadata == Calibration():
        return signal
    return Signal(signal.rate, signal.samples, metadata)
