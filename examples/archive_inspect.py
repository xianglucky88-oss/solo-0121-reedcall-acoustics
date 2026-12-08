"""归档 WAV 离线巡检命令行入口。

用法::

    python3 -m examples.archive_inspect job.json [--model model.json] [--out result.json]
    python3 -m examples.archive_inspect audit --model model.json --wav a.wav \
        --frames 0,1,2,300 [--out audit.json]

作业 JSON 的结构见 ``reedcall_acoustics.archive.run_archive_job``。
"""

from reedcall_acoustics.archive import main

if __name__ == '__main__':
    raise SystemExit(main())
