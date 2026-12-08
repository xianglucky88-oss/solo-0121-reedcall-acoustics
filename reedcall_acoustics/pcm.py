"""将有符号 16 位 PCM 解码并聚合多声道。"""

import struct

def mono16(raw, channels):
    if channels < 1 or len(raw) % (channels * 2):
        raise ValueError('PCM 帧宽不匹配')
    layout = '<' + 'h' * channels
    return tuple(sum(frame) / (32768 * channels) for frame in struct.iter_unpack(layout, raw))
