"""读取 WAV 容器并验证帧数与编码。"""

import wave
from .pcm import mono16
from .signal import Signal

def read_wave(source):
    with wave.open(source, 'rb') as stream:
        if stream.getsampwidth() != 2 or stream.getcomptype() != 'NONE':
            raise ValueError('需要无压缩 16 位 PCM WAV')
        count = stream.getnframes()
        raw = stream.readframes(count)
        if len(raw) != count * stream.getnchannels() * 2:
            raise ValueError('WAV 数据块被截断')
        return Signal(stream.getframerate(), mono16(raw, stream.getnchannels()))
