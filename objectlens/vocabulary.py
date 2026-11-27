import numpy as np

from objectlens.clip import MODELS

SAME_MEANING = 0.93


class Vocabulary:
    def __init__(self, path=MODELS / "vocabulary.npz"):
        saved = np.load(path)
        self.names = [str(name) for name in saved["names"]]
        self.vectors = saved["vectors"].astype(np.float32)
        # Words that mean nearly the same thing (phone, smartphone, cell phone) share their confidence.
        self.same_meaning = (self.vectors @ self.vectors.T >= SAME_MEANING).astype(np.float32)

    def top(self, image_vector, count=4):
        """Best names for one image vector as (name, confidence). Near-synonyms are pooled, and each
        group is shown under its single most likely word."""
        scores = 100 * self.vectors @ image_vector
        shares = np.exp(scores - scores.max())
        shares /= shares.sum()
        pooled = self.same_meaning @ shares
        ranked, used = [], np.zeros(len(self.names), dtype=bool)
        for index in pooled.argsort()[::-1]:
            if used[index]:
                continue
            members = self.same_meaning[index] > 0
            used |= members
            best_word = int(np.where(members, shares, -1).argmax())
            if any(name == self.names[best_word] for name, _ in ranked):
                continue
            ranked.append((self.names[best_word], float(min(pooled[index], 1.0))))
            if len(ranked) == count:
                break
        return ranked
