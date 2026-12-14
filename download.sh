#!/bin/bash
set -eu
for split in train val test-dev; do
 curl -fL --retry 3 "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-$split.zip" -o "$split.zip"
done
curl -fL --retry 3 https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt -o yolov8n.pt
curl -fL --retry 3 https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi -o video.avi
sha256sum -c sources.sha256
