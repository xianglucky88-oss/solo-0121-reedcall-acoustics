#!/usr/bin/env bash
# 一键复现归档 WAV 巡检的等价性验证与性能/内存基准。
# 用法: bash tools/run_all.sh [data_dir] [core]
set -euo pipefail
cd "$(dirname "$0")/.."

DATA_DIR="${1:-/workspace/data/generated}"
CORE="${2:-0}"

echo "== 1/3 编译检查 =="
python3 -m compileall -q reedcall_acoustics examples tests

echo "== 2/3 生成对照与性能负载 =="
python3 -I tools/audio_factory.py "$DATA_DIR" >/dev/null

echo "== 3/3 对照等价性（62 项断言） =="
python3 -I tools/verify_controls.py "$DATA_DIR" | tail -5

if python3 -c "import pytest" 2>/dev/null; then
  echo "== 快速 pytest =="
  python3 -m pytest tests/test_archive_parity.py -q
else
  echo "== 无 pytest，使用零依赖单元 runner =="
  python3 -I tools/run_unit_tests.py
fi

echo "== 性能与内存基准（3 次独立回放/版本，绑核 $CORE） =="
python3 -I tools/bench.py "$DATA_DIR" --runs 3 --core "$CORE"
