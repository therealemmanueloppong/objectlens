"""Score ObjectLens on a slice of the COCO val2017 set (images are downloaded on demand).

    python evaluate.py --images 500
"""

import argparse
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from objectlens.detector import ObjectDetector

LABELS = Path("eval_data/annotations/instances_val2017.json")
CACHE = Path("eval_data/images")


def fetch(image_id):
    path = CACHE / f"{image_id:012d}.jpg"
    if not path.exists():
        url = f"http://images.cocodataset.org/val2017/{image_id:012d}.jpg"
        path.write_bytes(urllib.request.urlopen(url, timeout=30).read())
    return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, default=500)
    count = parser.parse_args().images
    CACHE.mkdir(parents=True, exist_ok=True)
    truth = COCO(str(LABELS))
    category_ids = sorted(truth.getCatIds())
    image_ids = sorted(truth.getImgIds())[:count]
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(fetch, image_ids))

    detector = ObjectDetector(confidence=0.01, overlap=0.65)
    from objectlens.detector import CLASS_NAMES
    results, seconds = [], []
    for image_id, path in zip(image_ids, paths):
        frame = cv2.imread(path)
        start = time.perf_counter()
        found = detector.detect(frame)
        seconds.append(time.perf_counter() - start)
        for item in found:
            results.append({
                "image_id": image_id,
                "category_id": category_ids[CLASS_NAMES.index(item.label)],
                "bbox": [item.left, item.top, item.right - item.left, item.bottom - item.top],
                "score": item.confidence,
            })
    print(f"{len(results)} detections on {count} images")
    print(f"detect() per image: mean {1000 * np.mean(seconds):.0f} ms, median {1000 * np.median(seconds):.0f} ms")
    scores = COCOeval(truth, truth.loadRes(results), "bbox")
    scores.params.imgIds = image_ids
    scores.evaluate(); scores.accumulate(); scores.summarize()
    print(f"RESULT mAP@[.5:.95]={scores.stats[0]:.3f} mAP@.5={scores.stats[1]:.3f}")


if __name__ == "__main__":
    main()
