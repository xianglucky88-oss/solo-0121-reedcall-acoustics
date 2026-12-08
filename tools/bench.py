"""固定负载性能与内存对照驱动。

在同一台主机上把 baseline（原整段入口）与 archive（归档流式入口）的
独立子进程都绑定到同一个 CPU 核，加载同一份冻结模型、使用相同的预热后
文件缓存条件；每个版本独立回放 3 次，比较“打开文件 -> 交付结果”的
中位耗时，并采集每次 archive 运行的峰值 RSS 相对“已加载模型的空闲
进程”的增量。

用法: python3 -I tools/bench.py [data_dir] [--runs 3] [--core 0]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time

WORKSPACE = '/workspace'
RUNNER = os.path.join(WORKSPACE, 'tools', 'run_version.py')
MEM_LIMIT_KB = 32 * 1024  # 32 MiB


def sample_rss(pid, stop_event, sink):
    max_rss = 0
    while not stop_event.is_set():
        try:
            with open(f'/proc/{pid}/status', encoding='utf-8') as stream:
                for line in stream:
                    if line.startswith('VmRSS:'):
                        value = int(line.split()[1])
                        if value > max_rss:
                            max_rss = value
                        break
        except FileNotFoundError:
            return
        time.sleep(0.01)
    sink['max_vmrss_kb'] = max_rss


def launch(args, version, model, job, out_path, core, hold=None):
    cmd = ['taskset', '-c', str(core), sys.executable, '-I', RUNNER, version,
           '--model', model]
    if job:
        cmd += ['--job', job]
    if out_path:
        cmd += ['--out', out_path]
    if hold is not None:
        cmd += ['--hold', str(hold)]

    sink = {}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True)
    stop = threading.Event()
    sampler = threading.Thread(target=sample_rss, args=(proc.pid, stop, sink), daemon=True)
    sampler.start()
    stdout, stderr = proc.communicate()
    stop.set()
    sampler.join(timeout=1)

    result_line = None
    for line in stdout.splitlines():
        if line.startswith('BENCH_RESULT '):
            result_line = json.loads(line[len('BENCH_RESULT '):])
    if proc.returncode != 0 or result_line is None:
        print('子进程失败:', ' '.join(cmd))
        print('STDOUT:', stdout[-2000:])
        print('STDERR:', stderr[-4000:])
        raise SystemExit(2)
    result_line['sampled_max_vmrss_kb'] = sink.get('max_vmrss_kb', -1)
    result_line['stderr_tail'] = stderr[-500:]
    return result_line


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', nargs='?', default='/workspace/data/generated')
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--core', default='0')
    args = parser.parse_args()

    data_dir = args.data_dir
    manifest = json.load(open(os.path.join(data_dir, 'fixture_manifest.json'), encoding='utf-8'))
    model = manifest['model']
    job = manifest['files']['perf_job']
    perf_dir = os.path.dirname(job)

    print(f'模型: {model}')
    print(f'作业: {job}')
    print(f'绑核: core {args.core}; 每版 {args.runs} 次独立回放')

    # 相同文件缓存条件：先顺序读一遍两个负载文件预热页缓存。
    print('\n[warm] 预热文件缓存 ...')
    warm = launch(None, 'warm', model, job, None, args.core)
    print('  warm bytes:', warm.get('bytes'))

    # 已加载模型的空闲进程 RSS 基线。
    print('\n[idle] 测量已加载模型的空闲进程 RSS ...')
    idle = launch(None, 'idle', model, None, None, args.core, hold=1.2)
    idle_rss_kb = int(idle['vmrss_kb'])
    idle_peak_kb = int(idle['peak_rss_kb'])
    print(f'  idle VmRSS={idle_rss_kb} KiB ({idle_rss_kb/1024:.1f} MiB), '
          f'ru_maxrss={idle_peak_kb} KiB ({idle_peak_kb/1024:.1f} MiB)')

    archive_runs = []
    baseline_runs = []
    # 交替回放，平衡缓存/调度与热状态；每次都是全新进程。
    for i in range(args.runs):
        for version, bucket in (('archive', archive_runs), ('baseline', baseline_runs)):
            out_path = os.path.join(perf_dir, f'bench_{version}_{i}.json')
            print(f'\n[run {i}] {version} ...', flush=True)
            started = time.perf_counter()
            result = launch(None, version, model, job, out_path, args.core)
            wall = time.perf_counter() - started
            result['wall_seconds'] = wall
            bucket.append(result)
            print(f"  elapsed(open->result)={result['elapsed_seconds']:.3f}s "
                  f"wall={wall:.3f}s peak_rss={result['peak_rss_kb']}KiB "
                  f"sampled_vm_peak={result['sampled_max_vmrss_kb']}KiB "
                  f"decision={result['digest']['decision']} "
                  f"counts={result['digest']['incident_counts']}")

    arc_times = [r['elapsed_seconds'] for r in archive_runs]
    base_times = [r['elapsed_seconds'] for r in baseline_runs]
    arc_median = statistics.median(arc_times)
    base_median = statistics.median(base_times)
    ratio = arc_median / base_median

    mem_rows = []
    mem_ok = True
    for i, r in enumerate(archive_runs):
        delta_peak = int(r['peak_rss_kb']) - idle_rss_kb
        delta_sampled = int(r['sampled_max_vmrss_kb']) - idle_rss_kb
        ok = delta_peak <= MEM_LIMIT_KB and delta_sampled <= MEM_LIMIT_KB
        mem_ok = mem_ok and ok
        mem_rows.append({'run': i, 'peak_rss_kb': r['peak_rss_kb'],
                         'sampled_max_vmrss_kb': r['sampled_max_vmrss_kb'],
                         'delta_peak_vs_idle_vmrss_kb': delta_peak,
                         'delta_sampled_vs_idle_vmrss_kb': delta_sampled,
                         'within_32mib': ok})

    # 功能一致性：两种版本在固定负载上的结论/事件计数/来源必须一致。
    digests = [r['digest'] for r in archive_runs + baseline_runs]
    digest_ok = all(d == digests[0] for d in digests)

    time_ok = ratio <= 0.5
    report = {
        'core': args.core, 'runs': args.runs,
        'idle_rss_kb': idle_rss_kb, 'idle_peak_rss_kb': idle_peak_kb,
        'archive_times_seconds': arc_times,
        'baseline_times_seconds': base_times,
        'archive_median_seconds': arc_median,
        'baseline_median_seconds': base_median,
        'median_ratio': ratio,
        'time_requirement_archive_le_half_baseline': time_ok,
        'memory': mem_rows,
        'memory_requirement_delta_le_32MiB': mem_ok,
        'digest_consistent_across_runs_and_versions': digest_ok,
        'digest': digests[0],
        'passed': time_ok and mem_ok and digest_ok,
    }
    out_report = os.path.join(data_dir, 'bench_report.json')
    with open(out_report, 'w', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)

    print('\n================ 基准结论 ================')
    print(f'archive 三次耗时: {[round(t,3) for t in arc_times]} 中位 {arc_median:.3f}s')
    print(f'baseline 三次耗时: {[round(t,3) for t in base_times]} 中位 {base_median:.3f}s')
    print(f'中位比值 archive/baseline = {ratio:.4f}  (要求 <= 0.5) -> {"PASS" if time_ok else "FAIL"}')
    for row in mem_rows:
        print(f"archive run {row['run']}: peak={row['peak_rss_kb']}KiB "
              f"delta_peak={row['delta_peak_vs_idle_vmrss_kb']}KiB "
              f"({row['delta_peak_vs_idle_vmrss_kb']/1024:.1f}MiB) "
              f"sampled_delta={row['delta_sampled_vs_idle_vmrss_kb']}KiB "
              f"-> {'PASS' if row['within_32mib'] else 'FAIL'}")
    print(f'功能摘要两版一致: {digest_ok} -> {json.dumps(digests[0], ensure_ascii=False)}')
    print(f'报告: {out_report}')
    print(f'总体: {"PASS" if report["passed"] else "FAIL"}')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
