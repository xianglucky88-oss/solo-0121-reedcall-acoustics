"""按录音、类别和审听覆盖做确定性一对一事件匹配。

匹配目标按固定优先级求解：

1. 合格配对（重叠分数达到门限）的数量最多；
2. 在数量最多的一组中，整组重叠分数之和最大；
3. 仍有并列解时，把配对按预测编号、标注编号排列，取编号顺序最靠前的一组。

求解使用最小费用最大流保证前两级最优，再按编号顺序逐边强制提交，
得到字典序最靠前的并列解。整个过程只使用标准库。
"""

from fractions import Fraction
from collections import deque

from .iou import overlap, reviewed_iou, normalize_reviewed_map, reviewed_duration


def _validate_threshold(threshold):
    if not 0 < threshold <= 1:
        raise ValueError('交并比门限须在 (0, 1]')


_ID_ATTRIBUTES = ('id', 'event_id', 'event_number', 'number', 'uid')
_RECORDING_ATTRIBUTES = (
    'recording', 'recording_id', 'clip_id', 'file_id', 'source_id', 'source')


def event_id_of(event, index):
    """稳定编号：依次识别常见编号属性，都没有时退回输入位置序号。"""
    for attribute in _ID_ATTRIBUTES:
        value = getattr(event, attribute, None)
        if value is not None:
            return value
    return index


def recording_of(event):
    """事件所属录音的稳定键，识别常见录音标识属性。"""
    for attribute in _RECORDING_ATTRIBUTES:
        value = getattr(event, attribute, None)
        if value is not None:
            return value
    return None


def _tie_key(event, index):
    """稳定编号优先；事件未携带编号时退回输入位置序号。"""
    return event_id_of(event, index)


def _recording_key(event):
    return recording_of(event)


def _min_cost_assignment(edges):
    """在二分图上求“配对数最多、分数和最大”的匹配。

    ``edges`` 为 ``(pred_index, ref_index, score_float)`` 序列，
    索引只需在本次调用内一致。返回选中的同样三元组列表。
    """
    edges = list(edges)
    if not edges:
        return []
    pred_indices = sorted({i for i, _, _ in edges})
    ref_indices = sorted({j for _, j, _ in edges})
    p_local = {global_index: local for local, global_index in enumerate(pred_indices)}
    r_local = {global_index: local for local, global_index in enumerate(ref_indices)}
    np_, nr_ = len(pred_indices), len(ref_indices)

    source = 0
    pred_base = 1
    ref_base = pred_base + np_
    sink = ref_base + nr_
    node_count = sink + 1
    graph = [[] for _ in range(node_count)]

    def add_edge(u, v, capacity, cost, payload=None):
        forward = [v, len(graph[v]), capacity, cost, payload]
        backward = [u, len(graph[u]), 0, -cost, None]
        graph[u].append(forward)
        graph[v].append(backward)
        return forward

    for local_p in range(np_):
        add_edge(source, pred_base + local_p, 1, 0)
    for local_r in range(nr_):
        add_edge(ref_base + local_r, sink, 1, 0)

    # 每条配对边的费用编码“数量优先”：每个配对额外加 C，
    # C 大于任意可能的分数总和，保证多一条配对永远优于分数差异。
    cardinality_weight = np_ + nr_ + 1
    edge_refs = []
    for i, j, score in edges:
        weight = Fraction(cardinality_weight) + Fraction(float(score))
        ref = add_edge(pred_base + p_local[i], ref_base + r_local[j],
                       1, -weight, payload=(i, j, float(score)))
        edge_refs.append((ref, i, j, float(score)))

    #  successive shortest augmenting path（SPFA 处理残量网络中的负费用边）。
    while True:
        dist = [None] * node_count
        previous = [None] * node_count
        in_queue = [False] * node_count
        dist[source] = Fraction(0)
        queue = deque([source])
        in_queue[source] = True
        while queue:
            u = queue.popleft()
            in_queue[u] = False
            for edge_index, edge in enumerate(graph[u]):
                v, _reverse, capacity, cost, _payload = edge
                if capacity <= 0:
                    continue
                candidate = dist[u] + cost
                if dist[v] is None or candidate < dist[v]:
                    dist[v] = candidate
                    previous[v] = (u, edge_index)
                    if not in_queue[v]:
                        queue.append(v)
                        in_queue[v] = True
        if dist[sink] is None:
            break
        v = sink
        while previous[v] is not None:
            u, edge_index = previous[v]
            edge = graph[u][edge_index]
            edge[2] -= 1
            reverse_index = edge[1]
            graph[v][reverse_index][2] += 1
            v = u

    selected = []
    for ref, i, j, score in edge_refs:
        # 正向配对边初始容量 1，仍为 1 表示没有流量经过。
        if ref[2] == 0:
            selected.append((i, j, score))
    return selected


def optimize_group(edges, pred_key=None, ref_key=None):
    """对一个 ``(录音, 类别)`` 组做三级目标的确定性匹配。

    返回按 ``(预测编号, 标注编号)`` 排列的 ``(i, j, score)`` 元组。
    """
    edges = tuple(edges)
    if not edges:
        return ()
    pred_key = pred_key or (lambda i: i)
    ref_key = ref_key or (lambda j: j)

    chosen = _min_cost_assignment(edges)
    if not chosen:
        return ()
    target_count = len(chosen)
    target_quality = sum(Fraction(score) for _, _, score in chosen)

    ordered = sorted(edges, key=lambda edge: (pred_key(edge[0]), ref_key(edge[1])))
    committed = []
    used_pred, used_ref = set(), set()
    committed_quality = Fraction(0)

    for i, j, score in ordered:
        if len(committed) == target_count:
            break
        if i in used_pred or j in used_ref:
            continue
        remaining = [edge for edge in edges
                     if edge[0] not in used_pred | {i}
                     and edge[1] not in used_ref | {j}]
        completion = _min_cost_assignment(remaining)
        completion_quality = sum(Fraction(s) for _, _, s in completion)
        if (len(committed) + 1 + len(completion) == target_count
                and committed_quality + Fraction(score) + completion_quality == target_quality):
            committed.append((i, j, score))
            used_pred.add(i)
            used_ref.add(j)
            committed_quality += Fraction(score)

    return tuple(sorted(committed, key=lambda edge: (pred_key(edge[0]), ref_key(edge[1]))))


def _score_pair(found, expected, review):
    if review is None:
        return overlap(found, expected)
    return reviewed_iou(found, expected, review)


def match(predicted, reference, threshold, reviewed=None):
    """按录音与类别做全局最优的一对一事件匹配。

    ``reviewed`` 为 ``None`` 时按完整时间轴计算标准 IoU（向后兼容）；
    否则接受 :func:`reedcall_acoustics.iou.normalize_reviewed_map` 的任意
    归一化写法，只在已审听区间内计算重叠，完全位于审听空档的事件不进计数。

    返回 ``((预测位置, 标注位置, 分数), ...)``，位置对应输入序列下标，
    结果按预测位置、标注位置排序。
    """
    _validate_threshold(threshold)
    predicted, reference = tuple(predicted), tuple(reference)
    coverage = normalize_reviewed_map(reviewed)

    in_scope_pred = [True] * len(predicted)
    in_scope_ref = [True] * len(reference)
    if coverage is not None:
        for i, event in enumerate(predicted):
            review = coverage.get(_recording_key(event), ())
            start, end = event.start, event.end
            if reviewed_duration(float(start), float(end), review) <= 0.0:
                in_scope_pred[i] = False
        for j, event in enumerate(reference):
            review = coverage.get(_recording_key(event), ())
            if reviewed_duration(float(event.start), float(event.end), review) <= 0.0:
                in_scope_ref[j] = False

    groups = {}
    for i, found in enumerate(predicted):
        if not in_scope_pred[i]:
            continue
        for j, expected in enumerate(reference):
            if not in_scope_ref[j]:
                continue
            if found.label != expected.label or _recording_key(found) != _recording_key(expected):
                continue
            review = None if coverage is None else coverage.get(_recording_key(found), ())
            score = _score_pair(found, expected, review)
            if score >= threshold:
                groups.setdefault((_recording_key(found), found.label), []).append((i, j, score))

    pairs = []
    for (recording, label), edges in groups.items():
        group_pairs = optimize_group(
            edges,
            pred_key=lambda i, events=predicted: _tie_key(events[i], i),
            ref_key=lambda j, events=reference: _tie_key(events[j], j),
        )
        pairs.extend(group_pairs)
    pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return tuple(pairs)


# 审听版匹配的语义别名：``match`` 本身已支持 ``reviewed`` 参数。
match_reviewed = match
