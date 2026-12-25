"""Распознавание событий в камере: детектор участков, признаки, классификатор."""

from .classifier import (CLASSES, MODEL_KINDS, TITLES, Event, EventClassifier,  # noqa: F401
                         TrainingData, build_training_data, compare_models, cross_validate,
                         default_classifier, label_segments, recognize, train)
from .detector import DetectorConfig, Segment, detect  # noqa: F401
from .features import FEATURES, extract  # noqa: F401
