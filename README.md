# ObjectLens

Hold an object up to your webcam and ObjectLens names it. It draws a box, a name and a confidence score, lists the next best guesses so a miss is still close ("or leather wallet, purse"), and says "I see a wallet" once an object has been steady for a moment. If it is wrong, press `t` and teach it, and it remembers.

![example](samples/cats.detected.jpg)

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./get_model.sh                                  # downloads about 650 MB of free models and builds the word library
.venv/bin/python -m objectlens.app              # live webcam
.venv/bin/python -m objectlens.app --speak      # also says each new object out loud (macOS)
.venv/bin/python -m objectlens.app --image samples/cats.jpg
.venv/bin/python -m objectlens.app --video clip.mp4
```

Keys in the camera window: `q` quit, `s` save a snapshot, `t` teach it a correction, `x` forget something you taught. On macOS allow camera access for your terminal the first time. If the wrong camera opens (for example an iPhone), pass `--camera 1`.

## Teaching it when it is wrong

Put the object in the middle of the picture, press `t`, switch to the Terminal and type its real name (for example "my wallet"). ObjectLens stores what the object looks like next to that name, and from then on any object that looks like it gets your name, drawn in orange with "(taught)". Nothing is retrained: it is a small memory file in `memory/taught.npz` that you can delete to start over.

## How it works

1. A pretrained YOLOX-S network (Apache-2.0, OpenCV Zoo) running on OpenCV's DNN module finds where objects are. Its own labels only cover 80 classes, so they are used for boxes, not for the final name.
2. Each box is cropped and a pretrained CLIP ViT-B/32 model (MIT, run with onnxruntime) turns the crop into a vector. That vector is compared with the vectors of a library of about 1,600 object names (built by `build_vocabulary.py` from ImageNet, Open Images, COCO and a hand-written list of things people hold up, such as wallet, computer mouse, charger, passport and keys). Words that mean nearly the same thing share their confidence, and the next best guesses are shown too.
3. Before the library is searched, the crop is compared with everything you have taught it, and a close match wins.
4. Names are cached per object between frames, and the announcer waits until a name shows up in 6 of the last 10 frames, so labels do not flicker or repeat.

## Measured results

On an Apple Silicon laptop CPU, with the full pipeline, about 120 ms per frame (about 8 FPS). Box finding, checked with `evaluate.py` on the first 500 images of COCO val2017:

| Measure | Result |
|---|---|
| Box finding mAP (IoU 0.50 to 0.95) | 0.435 |
| Box finding mAP at IoU 0.50 | 0.623 |

The naming stage is open vocabulary, so it has no single accuracy number. Its quality depends on how clear the camera view is, and a blurry or unusual angle can still produce a wrong name, which is what the teach key is for. The model weights are pretrained and not trained here. The decoding, naming, library, teaching memory, announcer, app and evaluation are written for this project, with unit tests for each.

## Limits

An object must first be found by the box stage, so very unusual objects can be missed. Names come from the library, so an object outside it gets the closest word or needs to be taught. Small, blurry or hidden objects are harder.
