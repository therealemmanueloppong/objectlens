"""CLIP (ViT-B/32) running on onnxruntime: turns pictures and words into the same 512-number space,
so any picture can be matched against any list of object names."""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime
from tokenizers import Tokenizer

MODELS = Path(__file__).resolve().parent.parent / "models"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
IMAGE_SIZE = 224
PROMPTS = ("a photo of a {}.", "a close-up photo of a {} held in a hand.", "a blurry photo of a {}.")


def normalize_rows(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def square_with_padding(crop):
    """Fit the whole crop inside a square (grey padding) so a tall wallet is not cut off."""
    height, width = crop.shape[:2]
    side = max(height, width)
    canvas = np.full((side, side, 3), 124, dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    canvas[top : top + height, left : left + width] = crop
    return canvas


class ImageEncoder:
    def __init__(self):
        self.session = onnxruntime.InferenceSession(str(MODELS / "clip_vision.onnx"), providers=["CPUExecutionProvider"])

    def encode(self, crops):
        """crops: list of BGR images. Returns one unit-length 512-number vector per crop."""
        batch = []
        for crop in crops:
            square = cv2.resize(square_with_padding(crop), (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(square, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            batch.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
        vectors = self.session.run(None, {"pixel_values": np.stack(batch).astype(np.float32)})[0]
        return normalize_rows(vectors)


class TextEncoder:
    def __init__(self):
        self.session = onnxruntime.InferenceSession(str(MODELS / "clip_text.onnx"), providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(MODELS / "clip_tokenizer.json"))

    def encode_names(self, names, batch_size=64):
        """One unit vector per name, averaged over several sentence templates."""
        result = []
        for start in range(0, len(names), batch_size):
            chunk = names[start : start + batch_size]
            sentences = [prompt.format(name) for name in chunk for prompt in PROMPTS]
            token_lists = [self.tokenizer.encode(sentence).ids[:77] for sentence in sentences]
            longest = max(len(tokens) for tokens in token_lists)
            ids = np.zeros((len(token_lists), longest), dtype=np.int64)
            for row, tokens in enumerate(token_lists):
                ids[row, : len(tokens)] = tokens
            vectors = normalize_rows(self.session.run(None, {"input_ids": ids})[0])
            result.append(normalize_rows(vectors.reshape(len(chunk), len(PROMPTS), -1).mean(axis=1)))
        return np.concatenate(result)
