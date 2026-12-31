# Training my own PPE model

The weights that came with the original project have no recorded
dataset or scores, so I am training a replacement myself and writing
down exactly how. This page is the recipe; the numbers only get added
here after a real run finishes.

## Dataset

I use the Ultralytics Construction-PPE dataset: about 1,000 images
with YOLO-format labels, released under CC BY 4.0, so it can be used
and shared with attribution.

- Documentation: https://docs.ultralytics.com/datasets/detect/construction-ppe
- Attribution: Ultralytics Construction-PPE Dataset, Ultralytics team,
  November 2026, CC BY 4.0.

That dataset has twelve classes. The retrained model uses five
(`person`, `no_vest`, `no_helmet`, `vest`, `helmet`) — `person` plus
the four classes the current weights detect — so the labels
have to be remapped to those class ids and the rest dropped before
training. I keep the downloaded data out of git; only the preparation
code and the split seed are committed, so anyone can rebuild the same
split.

## Steps

```bash
# 1. Download and unpack the dataset (see the docs link above),
#    remap labels to the five classes, then validate and split:
python -m training.prepare_dataset \
    --images data/raw/images --labels data/raw/labels --out data/ppe

# 2. Train. Start small to check the pipeline end to end.
python -m training.train --data data/ppe/ppe.yaml --epochs 60

# 3. Evaluate on the held-out test split.
python -m training.evaluate \
    --weights runs/ppe/ppe-v1/weights/best.pt \
    --images data/ppe/test/images --labels data/ppe/test/labels
```

The training config is saved next to the weights
(`train_config.json`), and evaluation writes `runs/evaluation.json`
with per-class precision, recall and AP plus mean AP at IoU 0.5.

## What I will report after a run

- Dataset version, image counts per split, boxes per class.
- Base weights, epochs, image size, hardware and training time.
- Per-class precision/recall and mAP@0.5 on the test split, with the
  confidence threshold used.
- Failure cases I actually saw: small or distant people, occlusion,
  poor light. A single mAP number hides the classes that matter here
  (`no_helmet`, `no_vest`), so those get their own lines.

Until that run exists, there are no accuracy claims for this project.
