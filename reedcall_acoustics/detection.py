"""贯通帧推断、安静桥接和事件输出。"""

from .bridge import bridge
from .events import assemble
from .observed_labels import label_frames

def detect(signal, model, *, gap_frames=1, min_frames=2):
    if gap_frames < 0 or min_frames < 1:
        raise ValueError('事件处理窗口非法')
    observations = label_frames(signal, model)
    stitched = bridge(observations, gap_frames)
    return assemble(stitched, signal.rate, min_frames)
