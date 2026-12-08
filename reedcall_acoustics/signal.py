"""验证单声道离散信号及采样时基。

``Signal.calibration`` 可携带设备线性增益、零位校正值和明确不可用的
采样区间；构造时也接受 ``Calibration``、映射或数值增益，以及零散字段。
无论是否带校准，样本索引始终对应原始录音。
"""

from dataclasses import dataclass
from math import isfinite

from .calibration import Calibration, merge

@dataclass(frozen=True, init=False)
class Signal:
    rate: int
    samples: tuple[float, ...]
    calibration: object

    def __init__(self, rate, samples, calibration=None, *, gain=None, offset=None,
                 zero=None, unavailable=None, unavailable_samples=None, **aliases):
        if type(rate) is not int or rate < 2000:
            raise ValueError('采样率须为至少 2000 Hz 的整数')
        samples = tuple(samples)
        if not samples or any(not isfinite(x) or abs(x) > 1 for x in samples):
            raise ValueError('PCM 需包含有限的归一化样本')
        value = merge(calibration, gain=gain, offset=offset, zero=zero,
                      unavailable=unavailable, unavailable_samples=unavailable_samples,
                      **aliases)
        object.__setattr__(self, 'rate', rate)
        object.__setattr__(self, 'samples', samples)
        object.__setattr__(self, 'calibration', value)

    def with_calibration(self, calibration=None, **fields):
        """返回附带校准的同一录音；校准与原有信息冲突时拒绝。"""
        value = merge(calibration, self.calibration, **fields)
        if value is None or value == self.calibration:
            return self
        return Signal(self.rate, self.samples, value)
