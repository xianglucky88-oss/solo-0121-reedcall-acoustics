"""多机房模型验收命令行。

用法（在仓库根目录）::

    python3 -m examples.multi_room_demo demo [--out DIR]
        生成确定性合成多机房数据包，跑通发布验收、交付模型复放、
        补录不变性核验与三类阻断场景，输出 JSON 摘要并落盘全部产物。

    python3 -m examples.multi_room_demo build --out DIR
        仅生成合成数据包（manifest.json + wav/）。

    python3 -m examples.multi_room_demo run --manifest MANIFEST.json --out DIR
        对任意符合 reedcall-multi-room-manifest/1 的清单执行验收，
        写 acceptance_report.json 与 delivered_model.json，并做原入口复放核对。

    python3 -m examples.multi_room_demo replay --manifest M.json \
        --model delivered_model.json --report acceptance_report.json [--out replay.json]
        用交付模型在原有 detect 入口复放同一批录音并核对报告。

运行 ``python3 -m examples.demo acceptance`` 等价于不带 ``--out`` 的
``demo``（产物写入临时目录，仅打印摘要）。
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from reedcall_acoustics import (
    AcceptanceSpec,
    duplicate_training_room,
    load_manifest,
    model_to_dict,
    run_acceptance,
    run_manifest_acceptance,
    verify_replay,
    write_json,
)
from reedcall_acoustics.room_dataset import (
    BLOCK_INCOMPLETE_HOLDOUT,
    BLOCK_NO_COMMON_THRESHOLD,
    BLOCK_ROOM_OVERLAP,
)
from reedcall_acoustics.room_training import check_duplication_invariance

from examples import multi_room_scenario as scenario


def _compact_room_counts(result):
    if result is None:
        return None
    return {
        score.room_id: {
            'normal_recordings': score.normal_recordings,
            'anomaly_recordings': score.anomaly_recordings,
            'total_recordings': score.total_recordings,
            'hits': score.hits,
            'false_alarms': score.false_alarms,
            'hit_rate': score.hit_rate,
            'false_alarm_rate': score.false_alarm_rate,
            'hit_rate_exact': str(score.hit_rate_fraction),
            'false_alarm_rate_exact': str(score.false_alarm_rate_fraction),
        }
        for score in result.rooms
    }


def run_acceptance_to_disk(manifest_path, out_dir):
    """运行清单验收，写报告/模型，发布时再做一次原入口复放核对。"""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = run_manifest_acceptance(manifest_path)
    report_dict = report.to_dict()
    report_path = write_json(out / 'acceptance_report.json', report_dict)

    model_path = None
    replay = None
    if report.delivered_model is not None:
        model_path = write_json(
            out / 'delivered_model.json',
            model_to_dict(report.delivered_model, report.training_info),
        )
        replay = verify_replay(manifest_path, model_path, report_path)
        write_json(out / 'replay_verification.json', replay)
    return report, report_dict, report_path, model_path, replay


def run_invariance_checks(manifest_path, selected_candidate):
    """同一训练机房整套录音补录 1/3 份后的公开输出与事件不变性。"""
    spec = load_manifest(manifest_path)
    threshold = selected_candidate.distance_limit
    margin = selected_candidate.margin
    copies_report = {}
    all_passed = True
    for extra_copies in (1, 3):
        augmented = duplicate_training_room(spec.training, 'T1', extra_copies)
        check = check_duplication_invariance(
            spec.training, augmented, holdout=spec.holdout,
            threshold=threshold, margin=margin, tolerance=1e-9,
        )
        payload = check.to_dict()
        copies_report[f'extra_copies_{extra_copies}'] = payload
        all_passed = all_passed and check.within_tolerance

    # 再跑一次完整验收：补录前后的发布结论（状态、选中门槛、逐录音事件）一致。
    augmented_one = duplicate_training_room(spec.training, 'T1', 1)
    augmented_spec = AcceptanceSpec(
        training=augmented_one, holdout=spec.holdout, limits=spec.limits,
        candidates=spec.candidates, grid=spec.grid,
        energy_floor=spec.energy_floor, name=f'{spec.name}-duplicated',
    )
    before = run_manifest_acceptance(manifest_path)
    after = run_acceptance(augmented_spec)

    def conclusion(report):
        if report.selected is None:
            return {'status': report.status, 'block_reason': report.block_reason,
                    'threshold': None,
                    'recordings': [(v.room_id, v.recording_id, v.event_signature())
                                    for v in ()]}
        return {
            'status': report.status,
            'block_reason': report.block_reason,
            'threshold': [report.selected.candidate.distance_limit,
                          report.selected.candidate.margin],
            'recordings': [
                {'room_id': v.room_id, 'recording_id': v.recording_id,
                 'hit': v.hit, 'false_alarm': v.false_alarm,
                 'events': [list(e.signature()) for e in v.events]}
                for v in report.selected.verdicts
            ],
        }

    conclusion_before = conclusion(before)
    conclusion_after = conclusion(after)
    conclusion_identical = conclusion_before == conclusion_after
    all_passed = all_passed and conclusion_identical

    return {
        'tolerance': 1e-9,
        'room_duplicated': 'T1',
        'copies': copies_report,
        'full_acceptance_conclusion_identical': conclusion_identical,
        'conclusion_before': conclusion_before,
        'conclusion_after': conclusion_after,
        'passed': all_passed,
    }


def run_blocked_scenarios(out_dir):
    """生成并验收三类阻断场景，返回每个场景的原因码。"""
    out = Path(out_dir)
    scenario.build_overlap_package(out)
    scenario.build_incomplete_package(out, missing='normal')
    scenario.build_incomplete_package(out, missing='anomaly')
    scenario.build_no_threshold_package(out)

    variants = (
        ('overlap', out / 'manifest_overlap.json', BLOCK_ROOM_OVERLAP),
        ('missing_normal', out / 'manifest_incomplete-missing-normal.json',
         BLOCK_INCOMPLETE_HOLDOUT),
        ('missing_anomaly', out / 'manifest_incomplete-missing-anomaly.json',
         BLOCK_INCOMPLETE_HOLDOUT),
        ('no_common_threshold', out / 'manifest_no_threshold.json',
         BLOCK_NO_COMMON_THRESHOLD),
    )
    results = []
    distinguished = True
    for name, manifest, expected_code in variants:
        report = run_manifest_acceptance(manifest)
        report_path = write_json(out / f'{manifest.stem}_report.json', report.to_dict())
        codes = [blocker.code for blocker in report.blockers]
        ok = report.status == 'blocked' and expected_code in codes
        distinguished = distinguished and ok
        results.append({
            'scenario': name,
            'manifest': str(manifest),
            'report': str(report_path),
            'status': report.status,
            'block_reason': report.block_reason,
            'block_reasons': codes,
            'expected_reason': expected_code,
            'correctly_distinguished': ok,
            'block_details': [b.details for b in report.blockers],
        })
    return results, distinguished


def run_demo_summary(out_dir=None):
    """生成全套确定性场景并执行全部核验，返回可 JSON 序列化的摘要。"""
    temporary = out_dir is None
    out = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix='reedcall-mr-'))
    out.mkdir(parents=True, exist_ok=True)

    package = scenario.build_release_package(out)
    report, report_dict, report_path, model_path, replay = run_acceptance_to_disk(
        package.manifest_path, out)

    selected_summary = None
    invariance = None
    if report.status == 'released':
        selected = report.selected
        selected_summary = {
            'distance_limit': selected.candidate.distance_limit,
            'margin': selected.candidate.margin,
            'ranking': {
                'min_room_hit_rate_exact': str(selected.min_hit_rate),
                'mean_room_far_rate_exact': str(selected.mean_false_alarm_rate),
            },
            'rooms': _compact_room_counts(selected),
            'recordings': [v.to_dict() for v in selected.verdicts],
        }
        invariance = run_invariance_checks(package.manifest_path, selected.candidate)

    blocked, blocked_ok = run_blocked_scenarios(out)

    replay_reproduced = bool(replay and replay['reproduced'])
    invariance_ok = bool(invariance and invariance['passed'])
    release_ok = report.status == 'released' and selected_summary is not None
    checks = {
        'release_delivered': release_ok,
        'replay_reproduces_report': replay_reproduced,
        'duplication_invariance_within_1e-9': invariance_ok,
        'blocked_reasons_distinguished': blocked_ok,
    }
    summary = {
        'schema': 'multi-room-acceptance-demo/1',
        'out_dir': str(out),
        'temporary': temporary,
        'release': {
            'manifest': str(package.manifest_path),
            'report': str(report_path),
            'model': str(model_path) if model_path else None,
            'status': report.status,
            'block_reason': report.block_reason,
            'selected': selected_summary,
            'replay': {
                'reproduced': replay_reproduced,
                'differences': replay['differences'] if replay else None,
                'verification_file': str(out / 'replay_verification.json') if replay else None,
            },
            'candidate_table': [
                {
                    'distance_limit': cr.candidate.distance_limit,
                    'margin': cr.candidate.margin,
                    'feasible': cr.feasible,
                    'min_hit_rate_exact': str(cr.min_hit_rate),
                    'mean_far_rate_exact': str(cr.mean_false_alarm_rate),
                    'rooms': _compact_room_counts(cr),
                }
                for cr in report.candidate_results
            ],
        },
        'invariance': invariance,
        'blocked_scenarios': blocked,
        'checks': checks,
        'all_checks_pass': all(checks.values()),
    }
    write_json(out / 'demo_summary.json', summary)
    return summary


def compact_summary(summary):
    """给 ``examples.demo acceptance`` 用的精简可打印摘要（完整结果在产物目录）。"""
    release = summary['release']
    selected = release['selected']
    invariance = summary.get('invariance') or {}
    return {
        'schema': 'multi-room-acceptance-demo-compact/1',
        'all_checks_pass': summary['all_checks_pass'],
        'checks': summary['checks'],
        'release_status': release['status'],
        'block_reason': release['block_reason'],
        'selected_threshold': (
            {'distance_limit': selected['distance_limit'], 'margin': selected['margin']}
            if selected else None
        ),
        'per_room_counts': (
            {room: {k: v[k] for k in ('hits', 'false_alarms', 'anomaly_recordings',
                                      'normal_recordings', 'hit_rate_exact',
                                      'false_alarm_rate_exact')}
             for room, v in selected['rooms'].items()}
            if selected else None
        ),
        'replay_reproduced': release['replay']['reproduced'],
        'invariance': {
            'passed': invariance.get('passed'),
            'max_absolute_deviation': max(
                copy['max_absolute_deviation']
                for copy in invariance.get('copies', {}).values()
            ) if invariance else None,
            'event_signatures_identical': all(
                copy['event_signatures_identical']
                for copy in invariance.get('copies', {}).values()
            ) if invariance else None,
            'full_acceptance_conclusion_identical': invariance.get(
                'full_acceptance_conclusion_identical'),
        } if invariance else None,
        'blocked_scenarios': [
            {'scenario': b['scenario'], 'status': b['status'],
             'block_reason': b['block_reason'],
             'correctly_distinguished': b['correctly_distinguished']}
            for b in summary['blocked_scenarios']
        ],
        'artifact_dir': summary['out_dir'],
    }


def _print(payload):
    print(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description='多机房模型验收与复放')
    sub = parser.add_subparsers(dest='command', required=True)

    p_demo = sub.add_parser('demo', help='生成确定性样例并跑通全部核验')
    p_demo.add_argument('--out', default=None, help='产物目录（默认临时目录）')

    p_build = sub.add_parser('build', help='仅生成合成数据包')
    p_build.add_argument('--out', required=True)

    p_run = sub.add_parser('run', help='对清单执行验收')
    p_run.add_argument('--manifest', required=True)
    p_run.add_argument('--out', default='multi_room_acceptance_out')

    p_replay = sub.add_parser('replay', help='交付模型原入口复放核对')
    p_replay.add_argument('--manifest', required=True)
    p_replay.add_argument('--model', required=True)
    p_replay.add_argument('--report', required=True)
    p_replay.add_argument('--out', default=None)

    args = parser.parse_args(argv)

    if args.command == 'demo':
        summary = run_demo_summary(args.out)
        _print(summary)
        if not summary['all_checks_pass']:
            return 1
        return 0

    if args.command == 'build':
        package = scenario.build_release_package(args.out)
        _print({'manifest': str(package.manifest_path), 'wav_dir': str(Path(args.out) / 'wav')})
        return 0

    if args.command == 'run':
        report, report_dict, report_path, model_path, replay = run_acceptance_to_disk(
            args.manifest, args.out)
        summary = {
            'status': report.status,
            'block_reason': report.block_reason,
            'report': str(report_path),
            'model': str(model_path) if model_path else None,
            'selected': (
                {
                    'distance_limit': report.selected.candidate.distance_limit,
                    'margin': report.selected.candidate.margin,
                    'rooms': _compact_room_counts(report.selected),
                }
                if report.selected else None
            ),
            'replay_reproduced': bool(replay and replay['reproduced']),
            'replay_differences': replay['differences'] if replay else None,
        }
        _print(summary)
        if replay is not None and not replay['reproduced']:
            return 1
        return 0

    if args.command == 'replay':
        result = verify_replay(args.manifest, args.model, args.report)
        if args.out:
            write_json(args.out, result)
        _print(result)
        return 0 if result['reproduced'] else 1

    return 2


if __name__ == '__main__':
    sys.exit(main())
