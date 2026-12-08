"""多机房模型验收的语义与端到端测试（仅用标准库 unittest）。

运行（仓库根目录）::

    python3 -m unittest discover -s tests -v
"""

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from math import sin, tau
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reedcall_acoustics import (  # noqa: E402
    Event,
    RoomLimit,
    RoomTrainingClip,
    HoldoutRecording,
    Signal,
    ThresholdCandidate,
    acceptance as acceptance_mod,
    detection as detection_mod,
    duplicate_training_room,
    load_manifest,
    model_from_dict,
    model_to_dict,
    run_acceptance,
    run_manifest_acceptance,
    train_multi_room,
    verify_replay,
    write_json,
)
from reedcall_acoustics.acceptance import (  # noqa: E402
    CandidateResult,
    compare_replay_to_report,
    replay_acceptance,
    score_recording,
    select_candidate,
)
from reedcall_acoustics.room_dataset import (  # noqa: E402
    ANOMALY,
    BLOCK_INCOMPLETE_HOLDOUT,
    BLOCK_NO_COMMON_THRESHOLD,
    BLOCK_ROOM_OVERLAP,
    NORMAL,
    AcceptanceSpec,
)
from reedcall_acoustics.room_training import (  # noqa: E402
    check_duplication_invariance,
    room_balanced_prototypes,
    room_balanced_weights,
)

sys.path.insert(0, str(ROOT / 'examples'))
import multi_room_scenario as scenario  # noqa: E402
import multi_room_demo as demo_cli  # noqa: E402

RATE = 4000
DIM = 7


def tone_signal(freq, seconds=1.0, amplitude=0.5, rate=RATE):
    count = round(rate * seconds)
    return Signal(rate, tuple(amplitude * sin(tau * freq * i / rate) for i in range(count)))


def silence_signal(seconds=1.0, rate=RATE):
    return Signal(rate, (0.0,) * round(rate * seconds))


def room_clip(room, rid, label, signal=None):
    return RoomTrainingClip(room, rid, label, signal or tone_signal(375))


def holdout(room, rid, review=NORMAL, label=None, signal=None):
    return HoldoutRecording(room, rid, review, signal or silence_signal(), label)


def spec_with(training, holdouts, limits=None, candidates=None):
    rooms = tuple(sorted({r.room_id for r in holdouts}))
    if limits is None:
        limits = tuple(RoomLimit(room, 0.25, 0.8) for room in rooms)
    if candidates is None:
        candidates = (ThresholdCandidate(0.15, 0.02), ThresholdCandidate(0.10, 0.04))
    return AcceptanceSpec(training=training, holdout=tuple(holdouts),
                          limits=limits, candidates=candidates)


class RoomBalancedAggregationTests(unittest.TestCase):
    def test_prototype_equal_weights_each_participating_room(self):
        # 类别 c：r1 有两行（均值 1），r2 一行（值 4）。
        # 机房等权原型 = (1 + 4) / 2 = 2.5，而逐帧池化均值 = 2.0。
        grouped = {'c': {
            'r1': [(0.0,) * DIM, (2.0,) * DIM],
            'r2': [(4.0,) * DIM],
        }}
        prototypes = room_balanced_prototypes(grouped)
        self.assertEqual(len(prototypes), 1)
        proto = prototypes[0]
        self.assertEqual(proto.label, 'c')
        self.assertEqual(proto.samples, 3)
        self.assertTrue(all(abs(v - 2.5) < 1e-12 for v in proto.vector))

    def test_weights_equal_room_within_class_and_equal_class(self):
        grouped = {
            'c1': {  # 原型 2.5；两级散布 = mean(3.25, 2.25) = 2.75
                'r1': [(0.0, 0.0), (2.0, 2.0)],
                'r2': [(4.0, 4.0)],
            },
            'c2': {  # 仅一个机房，原型 5；散布 = 25
                'r1': [(0.0, 0.0), (10.0, 10.0)],
            },
        }
        prototypes = room_balanced_prototypes(grouped)
        weights = room_balanced_weights(grouped, prototypes)
        # 跨类别等权：每维散布 = (2.75 + 25) / 2 = 13.875，两维相同 → 各 0.5
        self.assertEqual(len(weights), 2)
        self.assertAlmostEqual(weights[0], 0.5, places=12)
        self.assertAlmostEqual(weights[1], 0.5, places=12)
        self.assertAlmostEqual(sum(weights), 1.0, places=12)
        self.assertTrue(all(w > 0 for w in weights))

    def test_duplicating_whole_room_set_keeps_public_outputs_bitwise(self):
        clips = (
            room_clip('R1', 'r1-a', 'alpha', tone_signal(375, 1.0)),
            room_clip('R1', 'r1-b', 'alpha', tone_signal(376, 1.0)),
            room_clip('R1', 'r1-c', 'beta', tone_signal(1125, 1.0)),
            room_clip('R2', 'r2-a', 'alpha', tone_signal(625, 1.0)),
            room_clip('R2', 'r2-b', 'beta', tone_signal(1130, 1.0)),
        )
        augmented = duplicate_training_room(clips, 'R1', 1)
        # 每条原始录音恰好一份补录，补录有独立编号、同一机房、相同采样
        self.assertEqual(len(augmented), len(clips) + 3)
        originals = {c.recording_id for c in clips}
        copies = [c for c in augmented if c.recording_id not in originals]
        self.assertEqual(len(copies), 3)
        self.assertTrue(all(c.room_id == 'R1' for c in copies))
        for original in (c for c in clips if c.room_id == 'R1'):
            copy = next(c for c in copies if c.recording_id.startswith(original.recording_id + '~'))
            self.assertEqual(copy.signal.samples, original.signal.samples)
            self.assertEqual(copy.label, original.label)

        check = check_duplication_invariance(
            clips, augmented, holdout=(), tolerance=1e-9)
        self.assertTrue(check.within_tolerance)
        self.assertEqual(check.max_absolute_deviation, 0.0)
        self.assertEqual(check.max_prototype_delta, 0.0)
        self.assertEqual(check.max_weight_delta, 0.0)

        # 对比：旧的逐帧池化训练在同样补录下会移动原型（证明均衡化是必要修复）
        from reedcall_acoustics import AnnotatedClip, train as legacy_train
        legacy_before = legacy_train([AnnotatedClip(c.label, c.signal) for c in clips])
        legacy_after = legacy_train([AnnotatedClip(c.label, c.signal) for c in augmented])
        legacy_delta = max(
            abs(a - b)
            for p0, p1 in zip(legacy_before.prototypes, legacy_after.prototypes)
            for a, b in zip(p0.vector, p1.vector, strict=True)
        )
        self.assertGreater(legacy_delta, 1e-9)


class RecordingAccountingTests(unittest.TestCase):
    def _verdict(self, review, label, events):
        recording = holdout('H1', 'rec-1', review, label, silence_signal())
        with patch.object(acceptance_mod, 'detect', return_value=tuple(events)):
            return score_recording(recording, model=object())

    def test_normal_recording_any_event_is_false_alarm_once(self):
        verdict = self._verdict(NORMAL, None, (Event('bearing_alarm', 0.1, 0.3),))
        self.assertFalse(verdict.hit)
        self.assertTrue(verdict.false_alarm)
        # 多条异常事件也只计一次误报
        verdict_multi = self._verdict(
            NORMAL, None,
            (Event('bearing_alarm', 0.1, 0.3), Event('fan_chime', 0.5, 0.7)))
        self.assertTrue(verdict_multi.false_alarm)

    def test_clean_normal_is_no_alarm(self):
        verdict = self._verdict(NORMAL, None, ())
        self.assertFalse(verdict.hit)
        self.assertFalse(verdict.false_alarm)

    def test_anomaly_same_class_is_hit_only(self):
        verdict = self._verdict(ANOMALY, 'bearing_alarm',
                                (Event('bearing_alarm', 0.2, 0.5),))
        self.assertTrue(verdict.hit)
        self.assertFalse(verdict.false_alarm)

    def test_anomaly_other_class_is_false_alarm(self):
        verdict = self._verdict(ANOMALY, 'bearing_alarm',
                                (Event('fan_chime', 0.2, 0.5),))
        self.assertFalse(verdict.hit)
        self.assertTrue(verdict.false_alarm)

    def test_anomaly_both_classes_counts_hit_and_false_alarm_each_once(self):
        verdict = self._verdict(ANOMALY, 'bearing_alarm', (
            Event('bearing_alarm', 0.2, 0.5),
            Event('bearing_alarm', 0.6, 0.9),
            Event('fan_chime', 1.0, 1.3),
        ))
        self.assertTrue(verdict.hit)
        self.assertTrue(verdict.false_alarm)

    def test_acceptance_uses_original_detect_entry(self):
        self.assertIs(acceptance_mod.detect, detection_mod.detect)


class SelectionOrderTests(unittest.TestCase):
    @staticmethod
    def result(distance_limit, margin, min_hit, mean_far, feasible=True):
        return CandidateResult(
            candidate=ThresholdCandidate(distance_limit, margin),
            verdicts=(), rooms=(), feasible=feasible,
            min_hit_rate=Fraction(min_hit),
            mean_false_alarm_rate=Fraction(mean_far),
        )

    def test_primary_maximizes_min_room_hit_rate(self):
        results = [
            self.result(0.20, 0.02, '3/4', '1/10'),
            self.result(0.10, 0.02, '1', '1/2'),  # 最差机房命中率最高
        ]
        self.assertIs(select_candidate(results), results[1])

    def test_secondary_lower_mean_false_alarm(self):
        results = [
            self.result(0.20, 0.02, '1', '3/10'),
            self.result(0.20, 0.02, '1', '1/10'),
        ]
        self.assertIs(select_candidate(results), results[1])

    def test_tie_break_smaller_distance_limit(self):
        results = [
            self.result(0.16, 0.02, '1', '1/12'),
            self.result(0.15, 0.02, '1', '1/12'),
        ]
        self.assertIs(select_candidate(results), results[1])

    def test_tie_break_larger_margin(self):
        results = [
            self.result(0.15, 0.02, '1', '1/24'),
            self.result(0.15, 0.05, '1', '1/24'),
        ]
        self.assertIs(select_candidate(results), results[1])

    def test_no_feasible_returns_none(self):
        results = [self.result(0.1, 0.02, '1/2', '0', feasible=False)]
        self.assertIsNone(select_candidate(results))


class StructuralBlockerTests(unittest.TestCase):
    def test_room_overlap_blocks_with_distinct_reason(self):
        spec = spec_with(
            training=[room_clip('R1', 't1', 'alpha')],
            holdouts=[holdout('R1', 'n1', NORMAL)],
        )
        report = run_acceptance(spec)
        self.assertEqual(report.status, 'blocked')
        self.assertEqual(report.block_reason, BLOCK_ROOM_OVERLAP)
        self.assertEqual(report.blockers[0].details['overlapping_rooms'], ['R1'])
        self.assertEqual(report.candidate_results, ())
        self.assertIsNone(report.delivered_model)
        payload = report.to_dict()
        self.assertEqual(payload['block_reason'], BLOCK_ROOM_OVERLAP)
        json.dumps(payload, ensure_ascii=False, allow_nan=False)

    def test_missing_anomaly_and_missing_normal_distinguished(self):
        only_normal = spec_with(
            training=[room_clip('T1', 't1', 'alpha'), room_clip('T2', 't2', 'beta')],
            holdouts=[holdout('H1', 'n1', NORMAL)],
        )
        report = run_acceptance(only_normal)
        self.assertEqual(report.block_reason, BLOCK_INCOMPLETE_HOLDOUT)
        self.assertEqual(
            report.blockers[0].details['rooms']['H1']['missing_reviews'], [ANOMALY])

        only_anomaly = spec_with(
            training=[room_clip('T1', 't1', 'alpha'), room_clip('T2', 't2', 'beta')],
            holdouts=[holdout('H1', 'a1', ANOMALY, 'alpha')],
        )
        report2 = run_acceptance(only_anomaly)
        self.assertEqual(report2.block_reason, BLOCK_INCOMPLETE_HOLDOUT)
        self.assertEqual(
            report2.blockers[0].details['rooms']['H1']['missing_reviews'], [NORMAL])

    def test_overlap_and_incomplete_both_reported(self):
        spec = spec_with(
            training=[room_clip('H1', 't-leak', 'alpha')],
            holdouts=[holdout('H1', 'n1', NORMAL)],
        )
        report = run_acceptance(spec)
        codes = [b.code for b in report.blockers]
        self.assertIn(BLOCK_ROOM_OVERLAP, codes)
        self.assertIn(BLOCK_INCOMPLETE_HOLDOUT, codes)
        # 重叠是更优先的隔离错误，顶层原因取它
        self.assertEqual(report.block_reason, BLOCK_ROOM_OVERLAP)
        self.assertEqual(len(report.to_dict()['block_reasons']), 2)

    def test_spec_validation_errors(self):
        with self.assertRaises(ValueError):
            AcceptanceSpec(
                training=[room_clip('T1', 't1', 'alpha')],
                holdout=[holdout('H1', 'n1', NORMAL)],
                limits=(RoomLimit('OTHER', 0.25, 0.8),),
                candidates=(ThresholdCandidate(0.15, 0.02),),
            )
        with self.assertRaises(ValueError):
            AcceptanceSpec(
                training=[room_clip('T1', 't1', 'alpha')],
                holdout=[holdout('H1', 'n1', NORMAL)],
                limits=(RoomLimit('H1', 0.25, 0.8),),
                candidates=(ThresholdCandidate(0.15, 0.02), ThresholdCandidate(0.15, 0.02)),
            )
        with self.assertRaises(ValueError):
            ThresholdCandidate(0.0, 0.02)
        with self.assertRaises(ValueError):
            ThresholdCandidate(0.15, -0.01)
        with self.assertRaises(ValueError):
            RoomLimit('H1', 1.5, 0.8)
        with self.assertRaises(ValueError):
            RoomLimit('H1', 0.2, 1.7)
        with self.assertRaises(ValueError):
            AcceptanceSpec(
                training=[room_clip('T1', 'dup', 'alpha'), room_clip('T1', 'dup', 'beta')],
                holdout=[holdout('H1', 'n1', NORMAL)],
                limits=(RoomLimit('H1', 0.25, 0.8),),
                candidates=(ThresholdCandidate(0.15, 0.02),),
            )

    def test_unknown_holdout_anomaly_label_raises(self):
        spec = AcceptanceSpec(
            training=[room_clip('T1', 't1', 'alpha'), room_clip('T2', 't2', 'beta')],
            holdout=[holdout('H1', 'n1', NORMAL),
                     holdout('H1', 'a1', ANOMALY, 'gamma')],
            limits=(RoomLimit('H1', 0.25, 0.8),),
            candidates=(ThresholdCandidate(0.15, 0.02),),
        )
        with self.assertRaises(ValueError):
            run_acceptance(spec)


class EndToEndScenarioTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix='mr-test-'))

    def test_release_demo_full_checks_and_selection_chain(self):
        summary = demo_cli.run_demo_summary(str(self.tmp / 'demo'))
        self.assertTrue(summary['all_checks_pass'], msg=json.dumps(summary['checks'], ensure_ascii=False))
        release = summary['release']
        self.assertEqual(release['status'], 'released')
        # 夹具的设计前沿使完整字典序链最终选中 (0.15, 0.05)
        self.assertEqual((release['selected']['distance_limit'],
                          release['selected']['margin']), (0.15, 0.05))
        self.assertEqual(release['selected']['rooms']['H1']['hits'], 6)
        self.assertEqual(release['selected']['rooms']['H1']['false_alarms'], 1)
        self.assertEqual(release['selected']['rooms']['H2']['hits'], 6)
        self.assertEqual(release['selected']['rooms']['H2']['false_alarms'], 0)
        self.assertTrue(release['replay']['reproduced'])
        self.assertTrue(summary['invariance']['passed'])
        self.assertTrue(summary['invariance']
                        ['full_acceptance_conclusion_identical'])
        for scenario in summary['blocked_scenarios']:
            self.assertTrue(scenario['correctly_distinguished'], scenario['scenario'])
        compact = demo_cli.compact_summary(summary)
        self.assertTrue(compact['all_checks_pass'])
        self.assertEqual(compact['selected_threshold'],
                         {'distance_limit': 0.15, 'margin': 0.05})
        self.assertLessEqual(compact['invariance']['max_absolute_deviation'], 1e-9)

    def test_manifest_report_model_and_replay_reproduce(self):
        package = scenario.build_release_package(self.tmp / 'pkg')
        report = run_manifest_acceptance(package.manifest_path)
        self.assertEqual(report.status, 'released')
        report_dict = report.to_dict()
        report_path = write_json(self.tmp / 'acceptance_report.json', report_dict)
        model_path = write_json(self.tmp / 'delivered_model.json',
                                model_to_dict(report.delivered_model, report.training_info))
        replay = verify_replay(package.manifest_path, model_path, report_path)
        self.assertTrue(replay['reproduced'], msg=json.dumps(replay['differences'], ensure_ascii=False))
        self.assertEqual(replay['differences'], [])

        # 序列化模型可重建且参数一致
        payload = json.loads(model_path.read_text(encoding='utf-8'))
        restored = model_from_dict(payload)
        self.assertEqual(restored.distance_limit, report.selected.candidate.distance_limit)
        self.assertEqual(restored.margin, report.selected.candidate.margin)
        self.assertEqual([p.label for p in restored.prototypes],
                         [p.label for p in report.delivered_model.prototypes])
        self.assertEqual(restored.weights, report.delivered_model.weights)

        # 报告包含选中门槛、各机房计数与逐录音事件
        selected = report_dict['selected']
        self.assertIn('H1', selected['rooms'])
        self.assertIn('H2', selected['rooms'])
        self.assertEqual(len(selected['recordings']), 24)
        for item in selected['recordings']:
            for event in item['events']:
                self.assertIn('start_sample', event)
                self.assertIn('end_sample', event)

        # 复算比对函数对人为篡改能报差异
        verdicts, scores = replay_acceptance(
            load_manifest(package.manifest_path), restored)
        tampered = json.loads(json.dumps(report_dict))
        tampered['selected']['recordings'][0]['hit'] = not tampered['selected']['recordings'][0]['hit']
        diffs = compare_replay_to_report(tampered, verdicts, scores, restored)
        self.assertTrue(any(d['kind'] == 'verdict_mismatch' for d in diffs))

    def test_direct_invariance_with_independent_copy_ids(self):
        package = scenario.build_release_package(self.tmp / 'inv')
        spec = load_manifest(package.manifest_path)
        augmented = duplicate_training_room(spec.training, 'T1', 2)
        check = check_duplication_invariance(
            spec.training, augmented, holdout=spec.holdout,
            threshold=0.15, margin=0.05, tolerance=1e-9)
        self.assertLessEqual(check.max_absolute_deviation, 1e-9)
        self.assertTrue(check.within_tolerance)
        self.assertTrue(check.event_signatures_identical)
        self.assertEqual(check.event_differences, ())

    def test_no_common_threshold_scenario(self):
        package = scenario.build_no_threshold_package(self.tmp / 'nt')
        report = run_manifest_acceptance(package.manifest_path)
        self.assertEqual(report.status, 'blocked')
        self.assertEqual(report.block_reason, BLOCK_NO_COMMON_THRESHOLD)
        self.assertEqual(len(report.candidate_results), 4)
        self.assertTrue(all(not r.feasible for r in report.candidate_results))
        payload = report.to_dict()
        self.assertIsNone(payload['selected'])
        self.assertIn('per_candidate', payload['block_reasons'][0]['details'])

    def test_overlap_and_incomplete_packages(self):
        overlap = scenario.build_overlap_package(self.tmp / 'ov')
        report = run_manifest_acceptance(overlap.manifest_path)
        self.assertEqual(report.block_reason, BLOCK_ROOM_OVERLAP)

        missing_normal = scenario.build_incomplete_package(self.tmp / 'mn', 'normal')
        report = run_manifest_acceptance(missing_normal.manifest_path)
        self.assertEqual(report.block_reason, BLOCK_INCOMPLETE_HOLDOUT)
        detail = report.blockers[0].details['rooms']['H2']['missing_reviews']
        self.assertEqual(detail, ['normal'])

        missing_anomaly = scenario.build_incomplete_package(self.tmp / 'ma', 'anomaly')
        report = run_manifest_acceptance(missing_anomaly.manifest_path)
        detail = report.blockers[0].details['rooms']['H2']['missing_reviews']
        self.assertEqual(detail, ['anomaly'])

    def test_cli_run_and_replay_main(self):
        package = scenario.build_release_package(self.tmp / 'cli-pkg')
        run_dir = self.tmp / 'cli-run'
        rc = demo_cli.main(['run', '--manifest', str(package.manifest_path),
                             '--out', str(run_dir)])
        self.assertEqual(rc, 0)
        report_path = run_dir / 'acceptance_report.json'
        model_path = run_dir / 'delivered_model.json'
        self.assertTrue(report_path.exists() and model_path.exists())
        rc = demo_cli.main(['replay', '--manifest', str(package.manifest_path),
                            '--model', str(model_path), '--report', str(report_path),
                            '--out', str(self.tmp / 'replay.json')])
        self.assertEqual(rc, 0)
        replay = json.loads((self.tmp / 'replay.json').read_text(encoding='utf-8'))
        self.assertTrue(replay['reproduced'])


class LegacyWorkflowRegressionTests(unittest.TestCase):
    def test_original_detect_demo_unchanged(self):
        from examples.demo import run as demo_run
        events = demo_run('detect')
        self.assertEqual([e['label'] for e in events], ['low_call', 'high_call'])
        self.assertAlmostEqual(events[0]['start'], 0.24, places=6)
        self.assertAlmostEqual(events[0]['end'], 0.592, places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
