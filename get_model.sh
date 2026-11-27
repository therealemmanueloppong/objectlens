#!/usr/bin/env bash
# Downloads the pretrained models into models/. All are free and open (Apache-2.0 or MIT).
set -e
mkdir -p models
cd models
curl -L -o yolox_s.onnx "https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx"
CLIP=https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main
curl -L -o clip_vision.onnx "$CLIP/onnx/vision_model.onnx"
curl -L -o clip_text.onnx "$CLIP/onnx/text_model.onnx"
curl -L -o clip_tokenizer.json "$CLIP/tokenizer.json"
curl -L -o imagenet_classes.txt https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
curl -L -o openimages_classes.csv https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv
cd ..
../.venv/bin/python build_vocabulary.py 2>/dev/null || python3 build_vocabulary.py
