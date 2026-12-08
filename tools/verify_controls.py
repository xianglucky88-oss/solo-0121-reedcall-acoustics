"""对照验证：归档流式入口 vs 原有整段回放（冻结模型）。

对生成的全部对照夹具逐文件比较：
  * 整段口径底噪门槛（绝对误差 <= 1e-9）
  * 每一帧的类别与拒判原因（必须完全一致）
  * 帧置信度（绝对误差 <= 1e-9）
  * 完整事件的类别与半开样点边界（起止秒逐位一致，置信度 <= 1e-9）
并在作业层比较双采集器重叠、来源归并、覆盖率、工单结论与重复键拒绝。

用法: python3 -I tools/verify_controls.py [data_dir]
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from datetime import datetime, timezone

WORKSPACE = '/workspace'
sys.path.insert(0, WORKSPACE)

from reedcall_acoustics import (  # noqa: E402
    AlarmRule,
    Recording,
    read_wave,
    label_frames,
    detect,
    inspect_asset,
)
from reedcall_acoustics.archive import (  # noqa: E402
    ArchiveRecording,
    _analyze_archive,
    inspect_archive,
    run_archive_job,
)
from reedcall_acoustics.model_store import load_model  # noqa: E402
from reedcall_acoustics.noise_floor import estimate as estimate_floor  # noqa: E402

FLOOR_TOL = 1e-9
CONF_TOL = 1e-9

report = {'checks': [], 'files': {}}
failures = []


def record(name, ok, detail=''):
    report['checks'].append({'name': name, 'ok': bool(ok), 'detail': detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def compare_wav(path, model, tag):
    print(f'\n=== {tag}: {path} ===')
    sig = read_wave(open(path, 'rb'))
    ref_frames = label_frames(sig, model)
    ref_obs = model.grid.extract(sig)
    ref_floor = estimate_floor(ref_obs, model.energy_floor)
    ref_events = detect(sig, model)

    all_indices = list(range(len(ref_frames)))
    res = _analyze_archive(path, model, all_indices, collect_events=True)

    floor_diff = abs(res['floor'] - ref_floor)
    record(f'{tag}/noise_floor', floor_diff <= FLOOR_TOL,
           f'ref={ref_floor!r} arc={res["floor"]!r} diff={floor_diff:.3e}')

    label_mismatch = []
    conf_max = 0.0
    energy_max = 0.0
    for audit_frame in res['audits']:
        ref_frame = ref_frames[audit_frame.index]
        ref_observation = ref_obs[audit_frame.index]
        if (audit_frame.label, audit_frame.reason) != (ref_frame.label, ref_frame.reason):
            label_mismatch.append({
                'index': audit_frame.index,
                'arc': (audit_frame.label, audit_frame.reason),
                'ref': (ref_frame.label, ref_frame.reason),
                'energy_arc': audit_frame.energy,
                'energy_ref': ref_observation.energy,
                'floor': res['floor'],
            })
        conf_max = max(conf_max, abs(audit_frame.confidence - ref_frame.confidence))
        energy_max = max(energy_max, abs(audit_frame.energy - ref_observation.energy))

    record(f'{tag}/all_frame_label_reason_exact', not label_mismatch,
           f'frames={len(ref_frames)} mismatches={len(label_mismatch)} '
           f'conf_max_diff={conf_max:.3e} energy_max_diff={energy_max:.3e}')
    if label_mismatch:
        print('   mismatch examples:', json.dumps(label_mismatch[:3], ensure_ascii=False))
    record(f'{tag}/frame_confidence_tol', conf_max <= CONF_TOL, f'max_diff={conf_max:.3e}')

    arc_events = res['events']
    event_ok = len(arc_events) == len(ref_events)
    event_details = []
    if event_ok:
        for ref_event, arc_event in zip(ref_events, arc_events):
            same_label = ref_event.label == arc_event.label
            same_start = ref_event.start == arc_event.start
            same_end = ref_event.end == arc_event.end
            conf_diff = abs(ref_event.confidence - arc_event.confidence)
            ok = same_label and same_start and same_end and conf_diff <= CONF_TOL
            event_ok = event_ok and ok
            event_details.append({
                'label': ref_event.label,
                'ref': [ref_event.start, ref_event.end, ref_event.confidence],
                'arc': [arc_event.start, arc_event.end, arc_event.confidence],
                'boundary_exact': same_start and same_end,
                'conf_diff': conf_diff,
            })
    record(f'{tag}/events_label_halfopen_boundaries', event_ok,
           f'ref_count={len(ref_events)} arc_count={len(arc_events)} '
           f'details={json.dumps(event_details, ensure_ascii=False)}')

    report['files'][tag] = {
        'path': path, 'frame_count': len(ref_frames),
        'ref_floor': ref_floor, 'arc_floor': res['floor'], 'floor_diff': floor_diff,
        'label_mismatches': label_mismatch, 'conf_max_diff': conf_max,
        'energy_max_diff': energy_max,
        'ref_events': [vars(e) for e in ref_events],
        'arc_events': [vars(e) for e in arc_events],
    }
    return ref_frames, ref_events, res


def normalize_incidents(incidents):
    out = {}
    for label, items in incidents.items():
        out[label] = [
            {
                'started': item.started.isoformat(),
                'ended': item.ended.isoformat(),
                'strongest_confidence': item.strongest_confidence,
                'sources': [list(source) for source in item.sources],
            }
            for item in items
        ]
    return out


def compare_inspection_jobs(data_dir, model, manifest):
    print('\n=== 作业级：双采集器重叠 / 覆盖率 / 工单结论 ===')
    files = manifest['files']
    job_path = files['overlap_job']
    job = json.load(open(job_path, encoding='utf-8'))

    # 参考入口：全部录音整段解码后交给原 inspect_asset
    window = (datetime.fromisoformat(job['window'][0]),
              datetime.fromisoformat(job['window'][1]))
    rules = [AlarmRule(r['label'], r['confidence_floor'], r['repetitions'],
                       r['dead_time_seconds']) for r in job['rules']]
    ref_recordings = []
    for item in job['recordings']:
        sig = read_wave(open(item['path'], 'rb'))
        ref_recordings.append(Recording(
            item['recorder'], item['file_id'], item['asset_id'],
            datetime.fromisoformat(item['captured_at']), sig))
    ref_report = inspect_asset(job['asset_id'], model, ref_recordings,
                               window=window, rules=rules,
                               coverage_floor=job.get('coverage_floor', 0.8))

    # 归档入口（直接 API，保留 audits）
    arc_recordings = [ArchiveRecording(
        item['recorder'], item['file_id'], item['asset_id'],
        datetime.fromisoformat(item['captured_at']), item['path'],
        tuple(item.get('frame_checks', ()))) for item in job['recordings']]
    audits_out = []
    arc_report = inspect_archive(job['asset_id'], model, arc_recordings,
                                 window=window, rules=rules,
                                 coverage_floor=job.get('coverage_floor', 0.8),
                                 audits_out=audits_out)

    record('overlap/decision', ref_report.decision == arc_report.decision,
           f'ref={ref_report.decision} arc={arc_report.decision}')
    record('overlap/observed_seconds',
           ref_report.observed_seconds == arc_report.observed_seconds,
           f'ref={ref_report.observed_seconds} arc={arc_report.observed_seconds}')
    record('overlap/coverage', ref_report.coverage == arc_report.coverage,
           f'ref={ref_report.coverage!r} arc={arc_report.coverage!r}')

    ref_inc = normalize_incidents(ref_report.incidents)
    arc_inc = normalize_incidents(arc_report.incidents)
    incidents_ok = set(ref_inc) == set(arc_inc)
    conf_max = 0.0
    source_ok = True
    boundary_ok = True
    for label in ref_inc:
        ri, ai = ref_inc[label], arc_inc.get(label, [])
        if len(ri) != len(ai):
            incidents_ok = False
            continue
        for r, a in zip(ri, ai):
            if r['started'] != a['started'] or r['ended'] != a['ended']:
                boundary_ok = False
            if r['sources'] != a['sources']:
                source_ok = False
            conf_max = max(conf_max, abs(r['strongest_confidence'] - a['strongest_confidence']))
    record('overlap/incident_boundaries', boundary_ok, json.dumps(arc_inc, ensure_ascii=False))
    record('overlap/merged_sources', source_ok,
           f'ref={json.dumps(ref_inc, ensure_ascii=False)}')
    record('overlap/incident_confidence_tol', conf_max <= CONF_TOL, f'max_diff={conf_max:.3e}')
    record('overlap/incident_structure', incidents_ok,
           f'ref_labels={ {k: len(v) for k,v in ref_inc.items()} } '
           f'arc_labels={ {k: len(v) for k,v in arc_inc.items()} }')
    record('overlap/audits_emitted', len(audits_out) == 2,
           f'audits={[(a.recorder, a.file_id, a.frame_count, a.noise_floor) for a in audits_out]}')

    # run_archive_job 的 JSON 载荷与直接 API 一致且可序列化
    payload = run_archive_job(job, model=model)
    record('overlap/job_payload_decision', payload['decision'] == arc_report.decision,
           payload['decision'])
    record('overlap/job_payload_audits', len(payload['audits']) == 2
           and all(len(a['frames']) == len(next(
               r.get('frame_checks', ()) for r in job['recordings']
               if r['recorder'] == a['recorder'] and r['file_id'] == a['file_id']))
               for a in payload['audits']),
           f'audit_frame_counts={[len(a["frames"]) for a in payload["audits"]]}')

    # 重复文件键对应不同内容 -> 两个入口都必须拒绝
    dup_job = json.load(open(files['dup_job'], encoding='utf-8'))
    dup_window = (datetime.fromisoformat(dup_job['window'][0]),
                  datetime.fromisoformat(dup_job['window'][1]))
    dup_rules = [AlarmRule(r['label'], r['confidence_floor'], r['repetitions'],
                           r['dead_time_seconds']) for r in dup_job['rules']]
    ref_dup_raised = False
    try:
        dup_ref_recordings = [
            Recording(r['recorder'], r['file_id'], r['asset_id'],
                      datetime.fromisoformat(r['captured_at']),
                      read_wave(open(r['path'], 'rb')))
            for r in dup_job['recordings']]
        inspect_asset(dup_job['asset_id'], model, dup_ref_recordings,
                      window=dup_window, rules=dup_rules)
    except ValueError as exc:
        ref_dup_raised = '同一录音标识' in str(exc)
    arc_dup_raised = False
    try:
        run_archive_job(dup_job, model=model)
    except ValueError as exc:
        arc_dup_raised = '同一录音标识' in str(exc)
    record('duplicate_key/both_reject', ref_dup_raised and arc_dup_raised,
           f'ref_raised={ref_dup_raised} arc_raised={arc_dup_raised}')

    report['overlap'] = {'ref': ref_inc, 'arc': arc_inc,
                         'decision_ref': ref_report.decision,
                         'decision_arc': arc_report.decision,
                         'coverage_ref': ref_report.coverage,
                         'coverage_arc': arc_report.coverage}


def scenario_specific_checks(manifest, model):
    print('\n=== 场景特征断言 ===')
    # 门槛两侧弱响：参考管线自身应呈现 下/上 两种判定
    thr = report['files']['weak_threshold_4k']
    labels = [(m['index']) for m in thr['label_mismatches']]
    ref_events_or_frames = None
    sig = read_wave(open(manifest['files']['threshold'], 'rb'))
    frames = label_frames(sig, model)
    # 弱响区间约在 3s 与 8s（4k, hop128 -> 帧号约 90-105 / 240-255）
    below_frames = [f for i, f in enumerate(frames)
                    if 80 <= i <= 110 and f.label == 'quiet' and f.reason == 'below_energy']
    above_frames = [f for i, f in enumerate(frames)
                    if 235 <= i <= 270 and f.label == 'bearing_alarm']
    record('threshold/weak_below_side_is_quiet', len(below_frames) > 0,
           f'below-side quiet frames={len(below_frames)}')
    record('threshold/weak_above_side_is_bearing', len(above_frames) > 0,
           f'above-side bearing frames={len(above_frames)}')

    # 前段相同后段背景不同：两份文件的整段门槛应当不同，且各自与参考一致
    fa = report['files']['same_prefix_quiet_tail_4k']
    fb = report['files']['same_prefix_noisy_tail_4k']
    record('prefix_pair/floors_follow_whole_recording',
           abs(fa['ref_floor'] - fb['ref_floor']) > 1e-6
           and fa['floor_diff'] <= FLOOR_TOL and fb['floor_diff'] <= FLOOR_TOL,
           f'floor_a={fa["ref_floor"]!r} floor_b={fb["ref_floor"]!r}')
    # 共享锚点（2s 处强 bearing）在两份文件中都应被识别
    for tag, info in (('same_prefix_quiet_tail_4k', fa),
                      ('same_prefix_noisy_tail_4k', fb)):
        anchor_ok = any(e['label'] == 'bearing_alarm'
                        and e['start'] < 3.0 < e['end'] or
                        (e['label'] == 'bearing_alarm' and 1.5 < e['start'] < 2.5)
                        for e in info['ref_events'])
        record(f'prefix_pair/{tag}/shared_anchor_event', anchor_ok,
               json.dumps(info['ref_events'], ensure_ascii=False))

    # 桥接夹具：元信息找到桥接结构，且归档事件与参考 detect（含桥接）一致
    meta = manifest['files']['bridge_meta']
    record('bridge/fixture_has_single_quiet_gap', bool(meta.get('found')),
           json.dumps(meta, ensure_ascii=False))
    br = report['files']['bridge_gap_4k']
    bridge_event_ok = (
        len(br['label_mismatches']) == 0
        and len(br['ref_events']) == len(br['arc_events'])
        and all(a['label'] == b['label'] and a['start'] == b['start']
                and a['end'] == b['end']
                and abs(a['confidence'] - b['confidence']) <= CONF_TOL
                for a, b in zip(br['ref_events'], br['arc_events']))
    )
    record('bridge/events_match_after_bridge', bridge_event_ok,
           f'ref_events={json.dumps(br["ref_events"], ensure_ascii=False)}')

    # 尾部不足一帧：帧数与事件边界逐文件一致（compare_wav 已做），
    # tiny 文件不足一窗 -> 0 帧且门槛回退基线
    tiny = report['files'].get('tiny_4k')
    record('tail/tiny_under_one_window_zero_frames',
           tiny is not None and tiny['frame_count'] == 0
           and tiny['arc_floor'] == model.energy_floor,
           json.dumps({k: tiny[k] for k in ('frame_count', 'ref_floor', 'arc_floor')}
                      if tiny else {}))
    for tag in ('tail1_4k', 'tail37_4k', 'tail127_4k'):
        info = report['files'][tag]
        record(f'tail/{tag}/exact_parity',
               not info['label_mismatches'] and info['floor_diff'] <= FLOOR_TOL
               and len(info['ref_events']) == len(info['arc_events']),
               f'frames={info["frame_count"]} floor_diff={info["floor_diff"]:.2e}')


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else '/workspace/data/generated'
    manifest = json.load(open(os.path.join(data_dir, 'fixture_manifest.json'), encoding='utf-8'))
    model = load_model(manifest['model'])
    print(f'模型类别: {[p.label for p in model.prototypes]} '
          f'grid={model.grid} floor={model.energy_floor} limit={model.distance_limit} margin={model.margin}')

    tags_paths = [
        ('weak_threshold_4k', manifest['files']['threshold']),
        ('same_prefix_quiet_tail_4k', manifest['files']['prefix_a']),
        ('same_prefix_noisy_tail_4k', manifest['files']['prefix_b']),
        ('bridge_gap_4k', manifest['files']['bridge']),
        ('collector_mic_a_4k', manifest['files']['collector_a']),
        ('collector_mic_b_8k', manifest['files']['collector_b']),
    ]
    for tag, path in tags_paths:
        try:
            compare_wav(path, model, tag)
        except Exception:
            traceback.print_exc()
            failures.append(tag)
            record(f'{tag}/exception', False, traceback.format_exc()[-500:])

    for path in manifest['files']['tails']:
        tag = os.path.splitext(os.path.basename(path))[0]
        try:
            compare_wav(path, model, tag)
        except Exception:
            traceback.print_exc()
            failures.append(tag)

    try:
        scenario_specific_checks(manifest, model)
        compare_inspection_jobs(data_dir, model, manifest)
    except Exception:
        traceback.print_exc()
        failures.append('job-level')

    out = os.path.join(data_dir, 'control_verify_report.json')
    with open(out, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(f'\n报告已写入 {out}')
    print(f'合计检查 {len(report["checks"])} 项，失败 {len(failures)} 项: {failures}')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
