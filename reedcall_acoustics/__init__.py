"""芦鸣识别领域库。"""

from .signal import Signal
from .wave_input import read_wave
from .training_set import AnnotatedClip
from .prototype_model import train
from .observed_labels import label_frames
from .detection import detect
from .events import Event
from .evaluation import (
    MatchedPair,
    evaluate,
    evaluate_reviewed,
    evaluate_audited,
    reviewed_evaluate,
    evaluate_with_review,
)
from .iou import ReviewInterval, reviewed_iou, reviewed_overlap_details
from .inspection import AlarmRule, Recording, inspect_asset
from . import review
