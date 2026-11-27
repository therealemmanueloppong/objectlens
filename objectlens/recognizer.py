"""Two-stage recognizer. Stage 1 (YOLOX) finds where objects are. Stage 2 (CLIP) names each one
from a library of thousands of words, after first checking what you have taught it."""

from dataclasses import dataclass, field

import numpy as np

from objectlens.clip import ImageEncoder
from objectlens.detector import ObjectDetector
from objectlens.memory import TaughtMemory
from objectlens.vocabulary import Vocabulary

CROP_MARGIN = 0.05
REFRESH_EVERY = 20
MAX_NAMED_PER_FRAME = 2
SAME_OBJECT_OVERLAP = 0.5
PROPOSAL_CONFIDENCE = 0.25


@dataclass
class Recognition:
    left: int
    top: int
    right: int
    bottom: int
    label: str
    confidence: float
    alternatives: list = field(default_factory=list)
    taught: bool = False
    vector: np.ndarray = None
    age: int = 0


def overlap_ratio(first, second):
    left, top = max(first.left, second.left), max(first.top, second.top)
    right, bottom = min(first.right, second.right), min(first.bottom, second.bottom)
    inside = max(right - left, 0) * max(bottom - top, 0)
    union = (first.right - first.left) * (first.bottom - first.top) + (second.right - second.left) * (second.bottom - second.top) - inside
    return inside / union if union else 0.0


def crop_with_margin(frame, box):
    height, width = frame.shape[:2]
    margin_x = int((box.right - box.left) * CROP_MARGIN)
    margin_y = int((box.bottom - box.top) * CROP_MARGIN)
    return frame[max(box.top - margin_y, 0) : min(box.bottom + margin_y, height), max(box.left - margin_x, 0) : min(box.right + margin_x, width)]


class Recognizer:
    def __init__(self, memory=None, vocabulary=None, detector=None):
        self.detector = detector or ObjectDetector(confidence=PROPOSAL_CONFIDENCE)
        self.encoder = ImageEncoder()
        self.vocabulary = vocabulary or Vocabulary()
        self.memory = memory or TaughtMemory()
        self.previous = []

    def name_vector(self, vector):
        remembered = self.memory.best_match(vector)
        if remembered:
            return remembered[0], remembered[1], [], True
        ranked = self.vocabulary.top(vector, count=4)
        return ranked[0][0], ranked[0][1], [name for name, _ in ranked[1:]], False

    def recognize(self, frame, name_limit=MAX_NAMED_PER_FRAME):
        proposals = self.detector.detect(frame)
        results, to_encode = [], []
        for found in proposals:
            if found.label == "person":
                results.append(Recognition(found.left, found.top, found.right, found.bottom, "person", found.confidence))
                continue
            current = Recognition(found.left, found.top, found.right, found.bottom, found.label, found.confidence)
            earlier = max(self.previous, key=lambda old: overlap_ratio(old, current), default=None)
            if earlier is not None and overlap_ratio(earlier, current) >= SAME_OBJECT_OVERLAP and earlier.age < REFRESH_EVERY and earlier.vector is not None:
                current.label, current.confidence = earlier.label, earlier.confidence
                current.alternatives, current.taught = earlier.alternatives, earlier.taught
                current.vector, current.age = earlier.vector, earlier.age + 1
            else:
                to_encode.append(current)
            results.append(current)
        to_encode = sorted(to_encode, key=lambda item: -(item.right - item.left) * (item.bottom - item.top))[:name_limit]
        if to_encode:
            vectors = self.encoder.encode([crop_with_margin(frame, item) for item in to_encode])
            for item, vector in zip(to_encode, vectors):
                item.label, item.confidence, item.alternatives, item.taught = self.name_vector(vector)
                item.vector, item.age = vector, 0
        self.previous = results
        return results

    def teach_nearest_to_centre(self, frame, name):
        """Learn the non-person object closest to the middle of the frame. Returns how many looks were saved."""
        candidates = [item for item in self.previous if item.label != "person" or item.vector is not None]
        candidates = [item for item in candidates if item.vector is not None]
        if not candidates:
            return 0
        height, width = frame.shape[:2]
        target = min(candidates, key=lambda item: ((item.left + item.right) / 2 - width / 2) ** 2 + ((item.top + item.bottom) / 2 - height / 2) ** 2)
        crop = crop_with_margin(frame, target)
        looks = [crop, crop[:, ::-1], np.clip(crop.astype(np.int16) * 1.15, 0, 255).astype(np.uint8), np.clip(crop.astype(np.int16) * 0.85, 0, 255).astype(np.uint8)]
        self.memory.teach(name, self.encoder.encode([np.ascontiguousarray(look) for look in looks]))
        return len(looks)
