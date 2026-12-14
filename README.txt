AI 375   /   VisDrone small-object detection   /   YOLOv8n
==========================================================
Start with VisDrone-study.pdf. VisDrone-demo.mp4 shows inference on a paced stream.
The scripts, logs, outputs and weights belong to one CPU experiment with seed 2026.

Reproduction (Linux x86-64, Python 3.12.16, AMD EPYC 9V74, no GPU)
Use a clean copy. Re-running writes new artifacts in the working directory.
Install FFmpeg, curl and a Python 3.12 venv. Run from the project root.
  python -m venv .venv
  source .venv/bin/activate
  python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements.txt
  bash download.sh
  OMP_NUM_THREADS=6 python -u train.py > training.log 2>&1
  cp run/adapt/weights/best.pt .
  python evaluate.py > evaluation.log
  python figures.py > examples.log
  python demo.py > demo.log
To score the delivered predictions offline, run python evaluate.py --rescore after
installing packages. This reads selection.json, latency.json and detections.json.gz.
The PDF describes the delivered run only. Measurement time varies by machine.
For evaluation with the delivered checkpoint, download inputs, run
  python -c "from train import prepare; prepare()"
then run evaluate.py, figures.py and demo.py. Skip training and checkpoint copying.

Data and design
https://github.com/VisDrone/VisDrone-Dataset
The download script retrieves the VisDrone2019 DET archives from Ultralytics,
the original COCO weights and OpenCV's vtest.avi, then checks SHA-256.
No unannotated challenge images are used. train.py selects 256/64/128 images
from train/val/test-dev in that order using one seeded generator. Images are kept
at source resolution until YOLO resizing. Boxes are clipped. Zero-area boxes,
ignored labels and categories without a clear COCO counterpart are excluded.
The six indices are car, person (pedestrian + people), truck, bus, motorcycle
(motor) and bicycle. Coordinates saved for training are normalized center x/y
and width/height. The manifest keeps original-pixel x/y/width/height and hashes.
The first ten layers are frozen. Validation selects weights. The YAML records
the original paths. train.py regenerates local paths. No test labels enter training.

Evaluation and retained data
Both models see square 448 input with the same letterboxing, confidence floor
0.001, class-aware NMS IoU 0.65 and 300 detections before mapping by class name.
COCOeval uses maxDets=100 per image and category. Precision and recall pool
IoU 0.50 matches at confidence >=0.25. Scores cover a shared subset. Detections
in ignored regions may count as false positives. The highest-count 32 images
define dense scenes. Ties follow sample order. AP_small uses COCO's area range,
whereas the descriptive small counts are strictly below 1024 square pixels.
The two arrays in latency.json and detections.json.gz are original then adapted.
Image IDs are zero-based positions within test-dev in selection.json. scores.json
records per-image, per-class and pooled outcomes. examples/ includes full-size
panels and separate images. Confidence labels are model outputs, not correctness.
demo.py pipes real video through FFmpeg at 10 Hz for 180 frames. It uses a 0.15
display threshold. stream.json contains xyxy, confidence and zero-based class ID
per detection. Wall time and frame counts are in demo.log.

Project repository: https://github.com/Qandeel-Imran/cv-assigment-2-
