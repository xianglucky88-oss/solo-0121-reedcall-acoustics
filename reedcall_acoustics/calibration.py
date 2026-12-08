"""把设备元数据还原为统一的物理采样与有效采样区间。

采集器给出的线性 ``gain`` 和零位 ``offset`` 描述记录样本与物理样本的
关系：

    记录值 = 物理值 * gain + offset

因此校准后的物理样本为 ``(记录值 - offset) / gain``。没有校准信息的旧
录音使用 ``Calibration()``（增益 1、零位 0、无不可用区间），保持原有
物理口径。``unavailable`` 为半开采样索引区间 ``(start, stop)``，这些
样本明确不可用，不参与训练、底噪估计、告警桥接或巡检覆盖。
"""

from dataclasses import dataclass
from math import isfinite

ALIASES = {
    'linear_gain': 'gain',
    'zero': 'offset',
    'zero_offset': 'offset',
    'zero_correction': 'offset',
    'zero_point': 'offset',
    'unavailable_samples': 'unavailable',
    'unavailable_intervals': 'unavailable',
}

BASE = {'gain': 1.0, 'offset': 0.0, 'unavailable': ()}


def _index(value):
    if isinstance(value, bool):
        raise ValueError('不可用采样区间须为整数索引')
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError('不可用采样区间须为整数索引')


def _intervals(value):
    if value is None:
        return ()
    items = tuple(value)
    if not items:
        return ()
    if isinstance(items[0], (int, float)) and not isinstance(items[0], bool):
        items = (items,)
    normalized = []
    for item in items:
        try:
            first, last = item
        except (TypeError, ValueError):
            raise ValueError('不可用采样区间须为 (start, stop) 对') from None
        first, last = _index(first), _index(last)
        if first < 0 or last <= first:
            raise ValueError('不可用采样区间须为非空半开索引区间')
        normalized.append((first, last))
    merged = []
    for first, last in sorted(normalized):
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return tuple(merged)


@dataclass(frozen=True, init=False)
class Calibration:
    """设备线性增益、零位校正值和明确不可用的采样区间。"""

    gain: float
    offset: float
    unavailable: tuple[tuple[int, int], ...]

    def __init__(self, gain=1.0, offset=0.0, unavailable=(), **aliases):
        values = {'gain': gain, 'offset': offset, 'unavailable': unavailable}
        for name, value in aliases.items():
            target = ALIASES.get(name)
            if target is None:
                raise TypeError(f'未知校准字段: {name}')
            current = values[target]
            if current not in (BASE[target], None) and current != value:
                raise ValueError(f'{target} 取值冲突')
            values[target] = value
        gain, offset = values['gain'], values['offset']
        if gain is None:
            gain = 1.0
        if offset is None:
            offset = 0.0
        if not isfinite(gain) or gain <= 0 or not isfinite(offset):
            raise ValueError('线性增益须为正有限数，零位校正须为有限数')
        object.__setattr__(self, 'gain', float(gain))
        object.__setattr__(self, 'offset', float(offset))
        object.__setattr__(self, 'unavailable', _intervals(values['unavailable']))

    @property
    def zero(self):
        """零位校正值的别名。"""
        return self.offset

    zero_offset = zero
    zero_correction = zero

    @property
    def unavailable_samples(self):
        """不可用采样区间的别名。"""
        return self.unavailable

    def apply(self, samples):
        """返回去除零位并按增益缩放的物理样本。"""
        if self.gain == 1.0 and self.offset == 0.0:
            return tuple(samples)
        return tuple((sample - self.offset) / self.gain for sample in samples)


IDENTITY = Calibration()


def _same(name, left, right):
    if name == 'unavailable':
        return _intervals(left) == _intervals(right)
    return left == right


def merge(calibration=None, override=None, *, gain=None, offset=None, zero=None,
          unavailable=None, unavailable_samples=None, **aliases):
    """合并两套校准信息与零散字段；冲突报错，无信息返回 ``None``。

    单位 ``Calibration()`` 代表“没有校准信息”，不覆盖也不冲突。显式给出
    的字段与任一来源对同一字段给出不同值时拒绝合并。
    """
    supplied = {}
    if gain is not None:
        supplied['gain'] = gain
    if zero is not None:
        supplied['offset'] = zero
    elif offset:
        supplied['offset'] = offset
    if unavailable_samples is not None:
        supplied['unavailable'] = unavailable_samples
    elif unavailable:
        supplied['unavailable'] = unavailable
    for name, value in aliases.items():
        target = ALIASES.get(name)
        if target is None:
            raise TypeError(f'未知校准字段: {name}')
        supplied[target] = value
    values = {}

    def add(source, strict):
        if source is None:
            return
        if isinstance(source, Calibration):
            incoming = {'gain': source.gain, 'offset': source.offset,
                        'unavailable': source.unavailable}
            incoming = {name: value for name, value in incoming.items()
                        if value != BASE[name]}
        elif isinstance(source, dict):
            incoming = dict(source)
        elif isinstance(source, (int, float)) and not isinstance(source, bool):
            incoming = {'gain': source}
        else:
            raise TypeError('校准须为 Calibration、映射或线性增益')
        for name, value in incoming.items():
            target = ALIASES.get(name, name)
            if target not in BASE:
                raise TypeError(f'未知校准字段: {name}')
            if strict and target in values and not _same(target, values[target], value):
                raise ValueError(f'{target} 取值冲突')
            values[target] = value

    add(calibration, False)
    add(override, True)
    add(supplied, True)
    return Calibration(**values) if values else None


def resolve(signal):
    """读取信号自带的校准；没有校准信息时按原物理口径。"""
    attached = getattr(signal, 'calibration', None)
    return attached if isinstance(attached, Calibration) else IDENTITY


def occupied_spans(calibration, sample_count):
    """把不可用区间裁剪到样本范围并合并。"""
    merged = []
    for first, last in calibration.unavailable:
        first, last = max(0, first), min(sample_count, last)
        if first >= last:
            continue
        if merged and first <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], last))
        else:
            merged.append((first, last))
    return tuple(merged)


def available_spans(calibration, sample_count):
    """返回 ``[0, sample_count)`` 内不含有不可用样本的半开区间。"""
    result = []
    cursor = 0
    for first, last in occupied_spans(calibration, sample_count):
        if first > cursor:
            result.append((cursor, first))
        cursor = last
    if cursor < sample_count:
        result.append((cursor, sample_count))
    return tuple(result)


def overlaps(start, width, spans):
    """判断半开帧区间是否与任一不可用区间相交。"""
    stop = start + width
    return any(start < last and first < stop for first, last in spans)
