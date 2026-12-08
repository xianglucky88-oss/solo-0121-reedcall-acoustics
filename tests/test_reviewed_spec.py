"""按任务规格编写的本地核验脚本（pytest 风格，也可直接运行）。

运行：python3 tests/test_reviewed_spec.py
"""

import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reedcall_acoustics import Event, evaluate, evaluate_reviewed, ReviewInterval
from reedcall_acoustics.matching import match
from reedcall_acoustics.iou import reviewed_iou, normalize_reviewed_map

EPS = 1e-9
FAILURES = []


def check(name, condition, detail=""):
    if condition:
        print(f"  PASS  {name}")
    else:
        FAILURES.append((name, detail))
        print(f"  FAIL  {name}  {detail}")


def approx(a, b, tol=EPS):
    return abs(a - b) <= tol


# ---------------------------------------------------------------------------
# 1. 规格中的四分之一门限经典样例：完整审听必须得到两条命中、无漏报
# ---------------------------------------------------------------------------
def test_canonical_example():
    print("\n[1] 经典样例：标注 [0,10],[8,18]；预测 [1,13],[0,5]；门限 1/4")
    preds = [Event('fan', 1, 13, id='p1'), Event('fan', 0, 5, id='p2')]
    refs = [Event('fan', 0, 10, id='a1'), Event('fan', 8, 18, id='a2')]

    # 1a. 不传审听区间 = 完整时间轴（向后兼容的新最优匹配）
    pairs = match(preds, refs, 0.25)
    check("match 得到两条配对", len(pairs) == 2, pairs)
    by_pred = {i: (j, s) for i, j, s in pairs}
    check("p1[1,13] -> a2[8,18]，分数 5/17",
          by_pred[0][0] == 1 and approx(by_pred[0][1], 5 / 17), by_pred)
    check("p2[0,5] -> a1[0,10]，分数 0.5",
          by_pred[1][0] == 0 and approx(by_pred[1][1], 0.5), by_pred)

    result = evaluate(preds, refs, threshold=0.25)
    check("evaluate overall tp=2", result['overall']['tp'] == 2, result['overall'])
    check("evaluate overall fp=0", result['overall']['fp'] == 0, result['overall'])
    check("evaluate overall fn=0", result['overall']['fn'] == 0, result['overall'])
    check("evaluate f1=1", approx(result['overall']['f1'], 1.0), result['overall'])
    check("逐类统计 fan tp=2", result['by_label']['fan']['tp'] == 2)

    # 1b. 显式完整审听区间
    rev = {'rec': [(0.0, 18.0)]}
    full_preds = [Event('fan', 1, 13, recording='rec', id=1),
                  Event('fan', 0, 5, recording='rec', id=2)]
    full_refs = [Event('fan', 0, 10, recording='rec', id=1),
                 Event('fan', 8, 18, recording='rec', id=2)]
    rich = evaluate_reviewed(full_preds, full_refs, rev, threshold=0.25)
    ids = sorted((p.prediction_id, p.reference_id) for p in rich['pairs'])
    check("rich 稳定编号配对为 (1,2),(2,1)", ids == [(1, 2), (2, 1)], ids)
    scores = {(p.prediction_id, p.reference_id): p.score for p in rich['pairs']}
    check("配对 (1,2) 分数 ≈ 5/17（容差 1e-9）",
          approx(scores[(1, 2)], 5 / 17), scores)
    check("配对 (2,1) 分数 ≈ 0.5（容差 1e-9）",
          approx(scores[(2, 1)], 0.5), scores)
    check("rich overall 2/0/0",
          (rich['overall']['tp'], rich['overall']['fp'], rich['overall']['fn']) == (2, 0, 0),
          rich['overall'])
    # 原录音时间可核对
    rec_pair = next(p for p in rich['pairs'] if (p.prediction_id, p.reference_id) == (1, 2))
    check("入选配对保留原始时间 1-13 与 8-18",
          (rec_pair.prediction_start, rec_pair.prediction_end,
           rec_pair.reference_start, rec_pair.reference_end) == (1, 13, 8, 18),
          rec_pair)
    # JSON 可序列化
    json.dumps(rich['pair_dicts'])
    json.dumps(rich['overall'])
    check("结果可 JSON 序列化", True)


# ---------------------------------------------------------------------------
# 2. 审听几何：跨越空档保留一个身份，重叠只按审听时长
# ---------------------------------------------------------------------------
def test_reviewed_geometry():
    print("\n[2] 审听几何与跨空档身份")
    # P=[0,10], A=[2,8], 审听 [0,3) 与 [7,10)
    score = reviewed_iou(Event('x', 0, 10), Event('x', 2, 8), [(0, 3), (7, 10)])
    check("跨空档 reviewed IoU = 1/3", approx(score, 1 / 3), score)

    # 完全相同的跨空档事件，审听两块 -> 限制几何下 IoU=1
    score2 = reviewed_iou(Event('x', 0, 10), Event('x', 0, 10), [(0, 4), (6, 10)])
    check("相同跨空档事件 reviewed IoU = 1", approx(score2, 1.0), score2)

    # 区间归一化：重叠/相接合并
    norm = normalize_reviewed_map([(0, 5), (5, 10), (8, 12), ReviewInterval(20, 22, 'r')])
    check("相接与重叠区间合并", norm[None] == ((0.0, 12.0),), norm)
    check("ReviewInterval 带录音键", norm['r'] == ((20.0, 22.0),), norm)

    # 一个事件跨越审听空档：仍只有一条配对（身份不拆分）
    preds = [Event('fan', 0, 10, recording='r', id='p')]
    refs = [Event('fan', 0, 10, recording='r', id='a')]
    rev = {'r': [(0, 4), (6, 10)]}
    rich = evaluate_reviewed(preds, refs, rev, threshold=0.5)
    check("跨空档事件保持单条配对", len(rich['pairs']) == 1, rich['pairs'])
    check("该配对分数为 1", approx(rich['pairs'][0].score, 1.0), rich['pairs'][0].score)
    check("tp=1 且无 fp/fn",
          (rich['overall']['tp'], rich['overall']['fp'], rich['overall']['fn']) == (1, 0, 0))


# ---------------------------------------------------------------------------
# 3. 完全位于空档中的预测和标注不进计数
# ---------------------------------------------------------------------------
def test_out_of_scope_excluded():
    print("\n[3] 完全位于审听空档的事件排除")
    preds = [
        Event('fan', 0, 1, recording='r', id='good-p'),
        Event('fan', 5, 6, recording='r', id='gap-p'),
    ]
    refs = [
        Event('fan', 0, 1, recording='r', id='good-a'),
        Event('fan', 5, 6, recording='r', id='gap-a'),
    ]
    rev = {'r': [(0, 2)]}  # 5-6 完全未审听
    rich = evaluate_reviewed(preds, refs, rev, threshold=0.5)
    check("仅一条合格配对", rich['overall']['tp'] == 1, rich['overall'])
    check("空档预测不计误报", rich['overall']['fp'] == 0, rich['overall'])
    check("空档标注不计漏报", rich['overall']['fn'] == 0, rich['overall'])
    check("被排除预测编号", rich['excluded_predictions'] == ('gap-p',),
          rich['excluded_predictions'])
    check("被排除标注编号", rich['excluded_references'] == ('gap-a',),
          rich['excluded_references'])

    classic = evaluate(preds, refs, threshold=0.5, reviewed=rev)
    check("evaluate 经典结构同样 1/0/0",
          (classic['overall']['tp'], classic['overall']['fp'], classic['overall']['fn'])
          == (1, 0, 0), classic['overall'])


# ---------------------------------------------------------------------------
# 4. 加入无标注的已审听片段可产生误报；加入纯未审听片段不改变分数
# ---------------------------------------------------------------------------
def test_added_segments():
    print("\n[4] 增补审听片段的影响")
    preds = [Event('fan', 0, 10, recording='r1', id=1),
             Event('fan', 20, 25, recording='r1', id=2)]
    refs = [Event('fan', 0, 10, recording='r1', id=1)]

    base_rev = {'r1': [(0, 10)]}
    base = evaluate_reviewed(preds, refs, base_rev, threshold=0.5)
    check("基线：p1 命中，p2 位于未审听区域被排除 -> 1/0/0",
          (base['overall']['tp'], base['overall']['fp'], base['overall']['fn']) == (1, 0, 0),
          base['overall'])
    check("基线排除 p2", base['excluded_predictions'] == (2,), base['excluded_predictions'])

    # 新增一个已审听片段，其中有预测但无标注 -> 产生误报
    audited_rev = {'r1': [(0, 10), (20, 30)]}
    audited = evaluate_reviewed(preds, refs, audited_rev, threshold=0.5)
    check("加入含预测的已审听片段后 fp=1", audited['overall']['fp'] == 1, audited['overall'])
    check("tp 仍为 1", audited['overall']['tp'] == 1)
    check("p2 成为误报且无配对",
          all(p.prediction_id != 2 for p in audited['pairs']))

    # 加入一个没有任何事件的已审听片段 -> 分数不变
    empty_growth_rev = {'r1': [(0, 10), (40, 50)]}
    grown = evaluate_reviewed(preds, refs, empty_growth_rev, threshold=0.5)
    check("加入无事件的已审听片段分数不变",
          (grown['overall']['tp'], grown['overall']['fp'], grown['overall']['fn'])
          == (1, 0, 0))

    # 加入完全未审听的新录音（空覆盖 / 映射缺失）及其事件 -> 既有分数不变
    multi_preds = preds + [Event('fan', 0, 10, recording='r2', id=3),
                           Event('fan', 0, 10, recording='r3', id=4)]
    multi_refs = refs + [Event('fan', 0, 10, recording='r2', id=2),
                         Event('fan', 0, 10, recording='r3', id=3)]
    unreviewed_rev = {'r1': [(0, 10)], 'r2': ()}  # r3 键缺失
    baseline_unreviewed = evaluate_reviewed(preds, refs, unreviewed_rev, threshold=0.5)
    untouched = evaluate_reviewed(multi_preds, multi_refs, unreviewed_rev, threshold=0.5)
    check("加入完全未审听录音后既有配对不变",
          sorted((p.prediction_id, p.reference_id) for p in untouched['pairs'])
          == sorted((p.prediction_id, p.reference_id) for p in baseline_unreviewed['pairs'])
          == [(1, 1)],
          untouched['pairs'])
    check("既有统计保持 1/0/0",
          (untouched['overall']['tp'], untouched['overall']['fp'], untouched['overall']['fn'])
          == (1, 0, 0), untouched['overall'])
    check("新增 r2/r3 预测均被排除",
          {3, 4}.issubset(set(untouched['excluded_predictions'])),
          untouched['excluded_predictions'])
    check("新增 r2/r3 标注均被排除",
          {2, 3}.issubset(set(untouched['excluded_references'])),
          untouched['excluded_references'])


# ---------------------------------------------------------------------------
# 5. 重排录音与事件后，稳定编号配对与逐类统计一致
# ---------------------------------------------------------------------------
def test_shuffle_invariance():
    print("\n[5] 重排不变性")
    preds = [
        Event('bearing', 1, 13, recording='mic-a', id='P1'),
        Event('bearing', 0, 5, recording='mic-a', id='P2'),
        Event('chime', 0, 10, recording='mic-b', id='P3'),
        Event('chime', 8, 18, recording='mic-b', id='P4'),
        Event('bearing', 2, 9, recording='mic-c', id='P5'),
    ]
    refs = [
        Event('bearing', 0, 10, recording='mic-a', id='A1'),
        Event('bearing', 8, 18, recording='mic-a', id='A2'),
        Event('chime', 0, 10, recording='mic-b', id='A3'),
        Event('chime', 8, 18, recording='mic-b', id='A4'),
        Event('bearing', 2, 9, recording='mic-c', id='A5'),
    ]
    reviewed = {
        'mic-a': [(0, 18)],
        'mic-b': [(0, 18)],
        'mic-c': [(0, 12)],
    }
    first = evaluate_reviewed(preds, refs, reviewed, threshold=0.25)

    rng = random.Random(20261208)
    shuffled_preds = preds[:]
    shuffled_refs = refs[:]
    rng.shuffle(shuffled_preds)
    rng.shuffle(shuffled_refs)
    # 审听区间也以乱序的扁平三元组形式给出
    flat = [(rec, s, e) for rec, ivs in reviewed.items() for s, e in ivs]
    rng.shuffle(flat)
    second = evaluate_reviewed(shuffled_preds, shuffled_refs, flat, threshold=0.25)

    key1 = sorted((p.prediction_id, p.reference_id, round(p.score, 12)) for p in first['pairs'])
    key2 = sorted((p.prediction_id, p.reference_id, round(p.score, 12)) for p in second['pairs'])
    check("乱序后稳定编号配对（含分数）一致", key1 == key2, (key1, key2))
    check("配对数为 5（mic-a 经典陷阱仍得 2 条）", len(first['pairs']) == 5,
          [(p.prediction_id, p.reference_id) for p in first['pairs']])
    check("mic-a 经典配对 P1->A2 / P2->A1",
          {(p.prediction_id, p.reference_id) for p in first['pairs']
           if p.recording == 'mic-a'} == {('P1', 'A2'), ('P2', 'A1')})
    check("逐类统计一致",
          json.dumps(first['by_label'], sort_keys=True) ==
          json.dumps(second['by_label'], sort_keys=True),
          (first['by_label'], second['by_label']))
    check("总体统计一致", first['overall'] == second['overall'])
    check("平均交并比一致", approx(first['mean_iou'], second['mean_iou'], 1e-12))

    # 录音之间绝不跨录音配对，即使时间完全重合
    cross_preds = [Event('fan', 0, 10, recording='r1', id=1),
                   Event('fan', 0, 10, recording='r2', id=2)]
    cross_refs = [Event('fan', 0, 10, recording='r1', id=10),
                  Event('fan', 0, 10, recording='r2', id=20)]
    cross = evaluate_reviewed(cross_preds, cross_refs, {'r1': [(0, 10)], 'r2': [(0, 10)]}, 0.5)
    check("按录音隔离配对",
          sorted((p.prediction_id, p.reference_id, p.recording) for p in cross['pairs'])
          == [(1, 10, 'r1'), (2, 20, 'r2')], cross['pairs'])


# ---------------------------------------------------------------------------
# 6. 并列解的编号字典序
# ---------------------------------------------------------------------------
def test_tie_break_order():
    print("\n[6] 并列解按编号顺序取最靠前")
    # 两条完全相同的标注与预测：两种双射质量相同 -> (0,0)+(1,1)
    preds = [Event('fan', 0, 10, id=0), Event('fan', 0, 10, id=1)]
    refs = [Event('fan', 0, 10, id=0), Event('fan', 0, 10, id=1)]
    res = evaluate_reviewed(preds, refs, None, threshold=0.9)
    check("对称并列取恒等编号配对",
          [(p.prediction_id, p.reference_id) for p in res['pairs']] == [(0, 0), (1, 1)],
          res['pairs'])

    # 三个相同预测抢两条相同标注：最大配对数 2、质量并列，
    # 字典序最靠前的一组使用预测 0、1 且标注 0、1 顺序配对。
    preds3 = [Event('fan', 0, 10, id=0), Event('fan', 0, 10, id=1), Event('fan', 0, 10, id=2)]
    refs2 = [Event('fan', 0, 10, id=0), Event('fan', 0, 10, id=1)]
    res3 = evaluate_reviewed(preds3, refs2, None, threshold=0.9)
    check(" surplus 预测下字典序选 (0,0),(1,1)",
          [(p.prediction_id, p.reference_id) for p in res3['pairs']] == [(0, 0), (1, 1)],
          res3['pairs'])
    check("未入选的 2 号预测计 FP", res3['overall']['fp'] == 1, res3['overall'])
    check("两条标注均命中 fn=0", res3['overall']['fn'] == 0)

    # 直接验证 match 在无 id 时以位置编号做同样的确定性选择
    raw = match([Event('fan', 0, 10), Event('fan', 0, 10)],
                [Event('fan', 0, 10), Event('fan', 0, 10)], 0.9)
    check("match 位置编号 tie-break 为 (0,0),(1,1)", raw == ((0, 0, 1.0), (1, 1, 1.0)), raw)


# ---------------------------------------------------------------------------
# 7. 门限校验与向后兼容
# ---------------------------------------------------------------------------
def test_validation_and_compat():
    print("\n[7] 门限校验与向后兼容")
    for bad in (0.0, -0.1, 1.01, float('nan')):
        try:
            match([Event('a', 0, 1)], [Event('a', 0, 1)], bad)
            check(f"非法门限 {bad} 抛 ValueError", False, "未抛出")
        except ValueError:
            check(f"非法门限 {bad} 抛 ValueError", True)

    old = evaluate([Event('low_call', 0.256, 0.576)],
                  (Event('low_call', 0.256, 0.576),), )
    check("旧 evaluate 返回四键结构",
          set(old) == {'overall', 'by_label', 'pairs', 'mean_iou'}, set(old))
    check("旧路径完美配对", old['overall']['tp'] == 1 and approx(old['mean_iou'], 1.0))

    # ReviewInterval 非法区间
    try:
        ReviewInterval(5, 2)
        check("非法 ReviewInterval 拒绝", False)
    except ValueError:
        check("非法 ReviewInterval 拒绝", True)


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_') and callable(v)]
    for test in tests:
        test()
    print("\n" + "=" * 60)
    if FAILURES:
        print(f"{len(FAILURES)} 项失败：")
        for name, detail in FAILURES:
            print(f" - {name}: {detail}")
        sys.exit(1)
    print(f"全部 {len(tests)} 组核验通过")


if __name__ == '__main__':
    main()
