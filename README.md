# Small object detection in aerial imagery

[Six-page study](VisDrone-study.pdf) · [Reproduction guide](README.txt) · [Video](VisDrone-demo.mp4) · [Weights](best.pt)

The experiment compares two YOLOv8n checkpoints at 448 pixels on 128 VisDrone test-dev images across six shared classes. At confidence 0.25, fine-tuning increased small-object matches from 13 to 77 out of 3,726. False positives increased from 120 to 588.

![Measured comparison](performance.png)

The [training history](run/adapt/results.csv), [test scores](scores.json), [example detections](examples/) and [inference times](latency.json) are included. Use the archived detections to recompute metrics without retraining.
