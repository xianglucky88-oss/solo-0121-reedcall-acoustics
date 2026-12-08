"""无 pytest 环境下运行 tests/test_archive_parity.py 的极简 runner。

用一个最小 pytest 垫片提供 ``fixture`` 装饰器与 ``raises`` 上下文，
然后按测试函数签名注入 ``tmp_path`` 与模块级 ``model``。
用法: python3 -I tools/run_unit_tests.py
"""

from __future__ import annotations

import importlib.util
import pathlib
import re
import sys
import tempfile
import types
import traceback

WORKSPACE = '/workspace'
sys.path.insert(0, WORKSPACE)


class _Raises:
    def __init__(self, expected, match=None):
        self.expected = expected
        self.match = match
        self.caught = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc is None:
            raise AssertionError(f'期望抛出 {self.expected.__name__}，但没有异常')
        if not issubclass(exc_type, self.expected):
            return False
        if self.match and not re.search(self.match, str(exc)):
            raise AssertionError(f'异常消息 {exc!r} 不匹配 {self.match!r}')
        self.caught = exc
        return True


def _install_pytest_shim():
    shim = types.ModuleType('pytest')

    def fixture(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]

        def decorate(fn):
            return fn
        return decorate

    shim.fixture = fixture
    shim.raises = _Raises
    shim.main = lambda *a, **k: 0
    sys.modules['pytest'] = shim


def load_test_module():
    _install_pytest_shim()
    path = pathlib.Path(WORKSPACE) / 'tests' / 'test_archive_parity.py'
    spec = importlib.util.spec_from_file_location('test_archive_parity', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    mod = load_test_module()
    model = mod.model()
    passed = 0
    failures = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        recording = mod.recording_wav(tmp_path)  # fixture 接收 pytest 的 tmp_path

        cases = [
            ('floor_and_frames', lambda: mod.test_floor_and_all_frames_match_reference(recording, model)),
            ('events_boundaries', lambda: mod.test_events_have_same_labels_and_half_open_boundaries(recording, model)),
            ('overlap_inspection', lambda: mod.test_inspection_parity_with_overlap_sources(tmp_path, model)),
            ('duplicate_reject', lambda: mod.test_duplicate_key_different_content_rejected(tmp_path, model)),
            ('tail_and_empty', lambda: mod.test_tail_short_and_empty_file(tmp_path, model)),
        ]
        for name, fn in cases:
            try:
                fn()
                print(f'[PASS] {name}')
                passed += 1
            except Exception:
                print(f'[FAIL] {name}')
                traceback.print_exc()
                failures.append(name)

    print(f'\n单元等价测试: {passed}/{len(cases)} 通过')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
