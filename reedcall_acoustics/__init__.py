"""芦鸣识别领域库。"""

from .signal import Signal
from .wave_input import read_wave
from .training_set import AnnotatedClip
from .prototype_model import Model, train
from .observed_labels import LabelFrame, label_frames
from .detection import detect
from .events import Event
from .evaluation import evaluate
from .inspection import AlarmRule, Recording, inspect_asset

# 多机房模型验收
from .room_dataset import (
    ANOMALY,
    NORMAL,
    AcceptanceSpec,
    HoldoutRecording,
    RoomLimit,
    RoomTrainingClip,
    ThresholdCandidate,
    duplicate_training_room,
    load_manifest,
)
from .room_training import (
    InvarianceCheck,
    check_duplication_invariance,
    room_balanced_prototypes,
    room_balanced_weights,
    train_multi_room,
)
from .acceptance import (
    AcceptanceReport,
    CandidateResult,
    RecordingVerdict,
    RoomScore,
    run_acceptance,
    run_manifest_acceptance,
    replay_acceptance,
    verify_replay,
    model_to_dict,
    model_from_dict,
    write_json,
)

__all__ = [
    'Signal', 'read_wave', 'AnnotatedClip', 'Model', 'train',
    'LabelFrame', 'label_frames', 'detect', 'Event', 'evaluate',
    'AlarmRule', 'Recording', 'inspect_asset',
    # 多机房验收
    'NORMAL', 'ANOMALY', 'AcceptanceSpec', 'HoldoutRecording',
    'RoomLimit', 'RoomTrainingClip', 'ThresholdCandidate',
    'duplicate_training_room', 'load_manifest',
    'InvarianceCheck', 'check_duplication_invariance',
    'room_balanced_prototypes', 'room_balanced_weights', 'train_multi_room',
    'AcceptanceReport', 'CandidateResult', 'RecordingVerdict', 'RoomScore',
    'run_acceptance', 'run_manifest_acceptance', 'replay_acceptance',
    'verify_replay', 'model_to_dict', 'model_from_dict', 'write_json',
]
