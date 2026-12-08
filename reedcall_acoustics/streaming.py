"""流式归档 WAV 巡检的兼容模块名。

实际实现位于 :mod:`reedcall_acoustics.archive`；本模块重新导出其公开
API，方便以 ``reedcall_acoustics.streaming`` 名义接入。
"""

from .archive import (
    ArchiveAudit,
    ArchiveRecording,
    FrameAudit,
    WavArchive,
    audit_wav,
    check_frames,
    detect_archive,
    inspect_archive,
    run_archive_job,
    stream_detect,
    stream_inspect_asset,
    main,
)

__all__ = [
    'ArchiveAudit',
    'ArchiveRecording',
    'FrameAudit',
    'WavArchive',
    'audit_wav',
    'check_frames',
    'detect_archive',
    'inspect_archive',
    'run_archive_job',
    'stream_detect',
    'stream_inspect_asset',
    'main',
]
