"""YOLOX-S object detector that runs on OpenCV's DNN module (no PyTorch needed)."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "yolox_s.onnx"
INPUT_SIZE = 640
STRIDES = (8, 16, 32)
PAD_COLOR = 114

CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


@dataclass
class Detection:
    label: str
    confidence: float
    left: int
    top: int
    right: int
    bottom: int


def build_grid_and_strides():
    """Centre point and stride of every prediction cell, in the same order the model outputs them."""
    grids, strides = [], []
    for stride in STRIDES:
        cells = INPUT_SIZE // stride
        grid_x, grid_y = np.meshgrid(np.arange(cells), np.arange(cells))
        grids.append(np.stack((grid_x, grid_y), axis=2).reshape(-1, 2))
        strides.append(np.full((cells * cells, 1), stride))
    return np.concatenate(grids).astype(np.float32), np.concatenate(strides).astype(np.float32)


GRID, CELL_STRIDE = build_grid_and_strides()


def letterbox(frame):
    """Shrink the frame to fit a 640x640 square, padding the rest, and return the shrink ratio."""
    height, width = frame.shape[:2]
    ratio = min(INPUT_SIZE / height, INPUT_SIZE / width)
    resized = cv2.resize(frame, (int(width * ratio), int(height * ratio)))
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), PAD_COLOR, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, ratio


class ObjectDetector:
    def __init__(self, model_path=MODEL_PATH, confidence=0.45, overlap=0.5):
        self.network = cv2.dnn.readNetFromONNX(str(model_path))
        self.confidence = confidence
        self.overlap = overlap

    def detect(self, frame):
        canvas, ratio = letterbox(frame)
        blob = cv2.dnn.blobFromImage(canvas, scalefactor=1.0, size=(INPUT_SIZE, INPUT_SIZE), swapRB=False)
        self.network.setInput(blob)
        raw = self.network.forward()[0]
        return self.read_predictions(raw, ratio, frame.shape[1], frame.shape[0])

    def read_predictions(self, raw, ratio, frame_width, frame_height):
        centres = (raw[:, :2] + GRID) * CELL_STRIDE
        sizes = np.exp(raw[:, 2:4]) * CELL_STRIDE
        scores = raw[:, 4:5] * raw[:, 5:]
        class_ids = scores.argmax(axis=1)
        best_scores = scores[np.arange(len(scores)), class_ids]
        keep = best_scores > self.confidence
        if not keep.any():
            return []
        centres, sizes = centres[keep], sizes[keep]
        class_ids, best_scores = class_ids[keep], best_scores[keep]
        corners = np.concatenate((centres - sizes / 2, centres + sizes / 2), axis=1) / ratio
        boxes_xywh = [
            [float(x1), float(y1), float(x2 - x1), float(y2 - y1)] for x1, y1, x2, y2 in corners
        ]
        survivors = cv2.dnn.NMSBoxesBatched(
            boxes_xywh, best_scores.tolist(), class_ids.tolist(), self.confidence, self.overlap
        )
        detections = []
        for index in np.array(survivors).flatten():
            x1, y1, x2, y2 = corners[index]
            detections.append(
                Detection(
                    label=CLASS_NAMES[class_ids[index]],
                    confidence=float(best_scores[index]),
                    left=int(max(x1, 0)),
                    top=int(max(y1, 0)),
                    right=int(min(x2, frame_width - 1)),
                    bottom=int(min(y2, frame_height - 1)),
                )
            )
        return sorted(detections, key=lambda found: -found.confidence)
