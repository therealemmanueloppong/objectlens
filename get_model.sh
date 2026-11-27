#!/usr/bin/env bash
# Downloads the pretrained YOLOX-S ONNX model (Apache-2.0, from the OpenCV Zoo) into models/.
set -e
mkdir -p models
curl -L -o models/yolox_s.onnx "https://huggingface.co/opencv/object_detection_yolox/resolve/main/object_detection_yolox_2022nov.onnx"
