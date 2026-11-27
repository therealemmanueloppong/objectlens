"""Things you have taught ObjectLens. Each lesson is a name plus the CLIP vector of what the
object looked like, so no retraining is needed: a new object is matched to the closest lesson."""

from pathlib import Path

import numpy as np

MEMORY_FILE = Path(__file__).resolve().parent.parent / "memory" / "taught.npz"
MATCH_THRESHOLD = 0.80


class TaughtMemory:
    def __init__(self, path=MEMORY_FILE):
        self.path = Path(path)
        self.names = []
        self.vectors = np.zeros((0, 512), dtype=np.float32)
        if self.path.exists():
            saved = np.load(self.path)
            self.names = [str(name) for name in saved["names"]]
            self.vectors = saved["vectors"].astype(np.float32)

    def teach(self, name, vectors):
        """Remember several looks (unit vectors) of one object under this name."""
        name = name.strip().lower()
        self.names += [name] * len(vectors)
        self.vectors = np.concatenate([self.vectors, np.asarray(vectors, dtype=np.float32)])
        self.save()

    def forget(self, name):
        name = name.strip().lower()
        keep = [index for index, known in enumerate(self.names) if known != name]
        removed = len(self.names) - len(keep)
        self.names = [self.names[index] for index in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, 512), dtype=np.float32)
        self.save()
        return removed

    def best_match(self, vector):
        """(name, similarity) of the closest lesson, or None if nothing close enough."""
        if not self.names:
            return None
        similarities = self.vectors @ vector
        best = int(similarities.argmax())
        if similarities[best] < MATCH_THRESHOLD:
            return None
        return self.names[best], float(similarities[best])

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.path, names=np.array(self.names), vectors=self.vectors)

    def known_names(self):
        return sorted(set(self.names))
