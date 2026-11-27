"""Builds models/vocabulary.npz: a big list of object names and CLIP's vector for each one.
Run once (about a minute). Add your own words to EXTRA_WORDS or pass them at run time with --words."""

import csv
import re
from pathlib import Path

import numpy as np

from objectlens.clip import TextEncoder
from objectlens.curated_words import CURATED, COCO_FIXES
from objectlens.detector import CLASS_NAMES

MODELS = Path("models")
# ImageNet and Open Images names that are alternate names or scene words and only confuse the guess.
NOISY = {"madagascar cat", "cooking spray", "whiskey jug", "water jug", "bolo tie", "maillot", "cuirass", "breastplate",
         "oxygen mask", "chain mail", "abaya", "poncho", "padlock", "jigsaw puzzle", "wing", "container", "tableware"}


def clean(name):
    name = name.lower().strip()
    name = re.sub(r"\s+", " ", name)
    return COCO_FIXES.get(name, name)


def main():
    names = [clean(word) for word in CURATED.replace("\n", " ").split(",")]
    names += [clean(name) for name in CLASS_NAMES]
    names += [clean(line) for line in (MODELS / "imagenet_classes.txt").read_text().splitlines() if line.strip()]
    with open(MODELS / "openimages_classes.csv") as handle:
        names += [clean(row[1]) for row in csv.reader(handle) if len(row) > 1]
    unique = [name for name in dict.fromkeys(names) if name and name not in NOISY and "furniture" not in name]
    print(len(unique), "words")
    vectors = TextEncoder().encode_names(unique)
    np.savez_compressed(MODELS / "vocabulary.npz", names=np.array(unique), vectors=vectors.astype(np.float16))
    print("saved models/vocabulary.npz", vectors.shape)


if __name__ == "__main__":
    main()
