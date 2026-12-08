"""贯通帧推断、安静桥接和事件输出。"""

from .bridge import bridge
from .events import assemble
from .observed_labels import label_frames

def detect(signal, model, *, gap_frames=1, min_frames=2, start=0, stop=None):
    """在可选采样窗口 ``[start, stop)`` 内推断并输出声事件。

    默认分析整段录音；巡检可指定有效覆盖内的窗口。不可用样本不会参与
    底噪估计、分类或桥接。
    """
    if gap_frames < 0 or min_frames < 1:
        raise ValueError('事件处理窗口非法')
    if start < 0 or (stop is not None and stop <= start):
        raise ValueError('分析窗口非法')
    observations = label_frames(signal, model, start=start, stop=stop)
    stitched = bridge(observations, gap_frames)
    return assemble(stitched, signal.rate, min_frames)
