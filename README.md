# ObjectLens

Hold an object up to your webcam and ObjectLens tells you what it is. It draws a box and a confidence score around each object and says "I see a cup" once an object has been steady for a moment. It recognizes the 80 everyday object types of the COCO dataset (cup, laptop, bottle, cell phone, book, scissors, backpack, and more).

![example](samples/cats.detected.jpg)

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./get_model.sh
.venv/bin/python -m objectlens.app            # live webcam, q quits, s saves a snapshot, + / - changes confidence
.venv/bin/python -m objectlens.app --speak    # also says each new object out loud (macOS)
.venv/bin/python -m objectlens.app --image samples/cats.jpg
.venv/bin/python -m objectlens.app --video clip.mp4
```

On macOS, allow camera access for your terminal the first time. If the wrong camera opens (for example an iPhone), pass `--camera 1`.

## How it works

1. Each frame is shrunk to fit a 640x640 square and padded, so the picture is never stretched.
2. A pretrained YOLOX-S network (Apache-2.0, from the OpenCV Zoo) runs on OpenCV's DNN module, so no PyTorch is needed and it runs on a laptop CPU.
3. The raw output is decoded by hand into boxes (cell centre plus offset, times stride) and class scores, then non-maximum suppression removes duplicate boxes.
4. An announcer smooths the result over the last 10 frames, so a label is spoken only after it appears in 6 of them and is not repeated while it stays visible. This stops flickering detections from spamming you.

## Measured results

Checked with `evaluate.py` on the first 500 images of COCO val2017, on an Apple Silicon laptop CPU:

| Measure | Result |
|---|---|
| mAP (IoU 0.50 to 0.95) | 0.435 |
| mAP at IoU 0.50 | 0.623 |
| Time per frame | 68 ms, about 15 FPS |

The model weights are pretrained and not trained here. The decoding, thresholding, NMS, announcer, app and evaluation are written for this project, and 7 unit tests cover the announcer and the detector.

## Limits

It only knows the 80 COCO classes, so a rare object may be called something similar or missed. Small or heavily blocked objects score lower.
