"""性能/内存基准的单版本运行器（由 tools/bench.py 以独立进程启动并绑核）。

用法:
  python3 -I tools/run_version.py archive  --model M.json --job J.json [--out R.json]
  python3 -I tools/run_version.py baseline --model M.json --job J.json [--out R.json]
  python3 -I tools/run_version.py idle     --model M.json [--hold 2]

计时区间严格为“打开文件 -> 交付巡检结果”：模型在计时前加载（两版相同）。
stdout 末尾打印一行 ``BENCH_RESULT {...}`` 供驱动采集耗时与峰值 RSS。
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from datetime import datetime

WORKSPACE = '/workspace'
sys.path.insert(0, WORKSPACE)

from reedcall_acoustics import AlarmRule, Recording, inspect_asset, read_wave  # noqa: E402
from reedcall_acoustics.archive import run_archive_job  # noqa: E402
from reedcall_acoustics.model_store import load_model  # noqa: E402


def parse_dt(value):
    if value.endswith('Z'):
        value = value[:-1] + '+00:00'
    return datetime.fromisoformat(value)


def read_vmrss_kb():
    try:
        for line in open('/proc/self/status', encoding='utf-8'):
            if line.startswith('VmRSS:'):
                return int(line.split()[1])
    except OSError:
        return -1
    return -1


def peak_rss_kb():
    # Linux 上 ru_maxrss 单位为 KiB
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def build_rules(job):
    return [AlarmRule(
        label=str(r['label']),
        confidence_floor=float(r.get('confidence_floor', 0.0)),
        repetitions=int(r['repetitions']),
        dead_time_seconds=float(r.get('dead_time_seconds', 0.0)),
    ) for r in job.get('rules', ())]


def run_baseline(job, model):
    """原入口：先整段解码每个 WAV，再调用 inspect_asset（计时含打开/解码）。"""
    window = (parse_dt(job['window'][0]), parse_dt(job['window'][1]))
    rules = build_rules(job)
    recordings = []
    for item in job['recordings']:
        with open(item['path'], 'rb') as stream:
            signal = read_wave(stream)
        recordings.append(Recording(
            recorder=str(item['recorder']), file_id=str(item['file_id']),
            asset_id=str(item['asset_id']), captured_at=parse_dt(item['captured_at']),
            signal=signal,
        ))
    return inspect_asset(
        str(job['asset_id']), model, recordings, window=window, rules=rules,
        coverage_floor=float(job.get('coverage_floor', 0.8)),
    )


def result_digest(payload):
    if isinstance(payload, dict):
        inc = payload.get('incidents', {})
        return {
            'decision': payload.get('decision'),
            'coverage': payload.get('coverage'),
            'observed_seconds': payload.get('observed_seconds'),
            'incident_counts': {k: len(v) for k, v in inc.items()},
            'sources': sorted(
                src for items in inc.values() for inc_item in items
                for src in inc_item.get('sources', [])
            ),
        }
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('version', choices=('archive', 'baseline', 'idle', 'warm'))
    parser.add_argument('--model')
    parser.add_argument('--job')
    parser.add_argument('--out')
    parser.add_argument('--hold', type=float, default=2.0)
    args = parser.parse_args()

    model = load_model(args.model) if args.model else None

    if args.version == 'idle':
        # 与被测进程导入同样的归档模块并加载同一模型后空闲，供 RSS 基线采样。
        import reedcall_acoustics.archive  # noqa: F401
        status = {'mode': 'idle', 'vmrss_kb': read_vmrss_kb(), 'peak_rss_kb': peak_rss_kb()}
        print('BENCH_RESULT ' + json.dumps(status), flush=True)
        time.sleep(args.hold)
        return 0

    if args.version == 'warm':
        job = json.load(open(args.job, encoding='utf-8'))
        total = 0
        for item in job['recordings']:
            with open(item['path'], 'rb') as stream:
                while True:
                    chunk = stream.read(1 << 20)
                    if not chunk:
                        break
                    total += len(chunk)
        print('BENCH_RESULT ' + json.dumps({'mode': 'warm', 'bytes': total}), flush=True)
        return 0

    job = json.load(open(args.job, encoding='utf-8'))
    if model is None:
        model_spec = job.get('model')
        model = load_model(model_spec if isinstance(model_spec, str) else model_spec['path'])

    # 计时从打开文件开始：baseline 在 run_baseline 内打开；archive 在 run_archive_job 内打开。
    t0 = time.perf_counter()
    if args.version == 'baseline':
        report = run_baseline(job, model)
        payload = {
            'asset_id': report.asset_id,
            'decision': report.decision,
            'observed_seconds': report.observed_seconds,
            'coverage': report.coverage,
            'incidents': {
                label: [
                    {
                        'started': inc.started.isoformat(),
                        'ended': inc.ended.isoformat(),
                        'strongest_confidence': inc.strongest_confidence,
                        'sources': [list(s) for s in inc.sources],
                    }
                    for inc in items
                ]
                for label, items in report.incidents.items()
            },
        }
    else:
        payload = run_archive_job(job, model=model)
    elapsed = time.perf_counter() - t0

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

    status = {
        'mode': args.version,
        'elapsed_seconds': elapsed,
        'vmrss_kb': read_vmrss_kb(),
        'peak_rss_kb': peak_rss_kb(),
        'digest': result_digest(payload),
    }
    print('BENCH_RESULT ' + json.dumps(status, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
