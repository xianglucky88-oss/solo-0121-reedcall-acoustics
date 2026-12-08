"""将帧中心位置映射为半开声音事件区间。"""

def samples_for(frames, start, end):
    def center(i):
        return frames[i].start + frames[i].width // 2
    first = frames[start].start if start == 0 else (center(start - 1) + center(start)) // 2
    last = (frames[end - 1].start + frames[end - 1].width if end == len(frames)
            else (center(end - 1) + center(end)) // 2)
    return first, last
