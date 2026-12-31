"""Train the detector.

    python -m training.train --data data/ppe/ppe.yaml --epochs 60

The config used for the run is saved next to the weights, so the run
can be repeated or compared later. Nothing here downloads a dataset;
prepare one first (see docs/TRAINING.md).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import TrainConfig


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=TrainConfig.data_yaml)
    parser.add_argument("--weights", default=TrainConfig.base_weights)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch", type=int, default=TrainConfig.batch)
    parser.add_argument("--device", default=TrainConfig.device)
    parser.add_argument("--name", default=TrainConfig.run_name)
    args = parser.parse_args(argv)

    config = TrainConfig(data_yaml=args.data, base_weights=args.weights,
                         epochs=args.epochs, batch=args.batch,
                         device=args.device, run_name=args.name)
    if not Path(config.data_yaml).exists():
        raise SystemExit(f"dataset config not found: {config.data_yaml} "
                         "(run training.prepare_dataset first)")
    from ultralytics import YOLO
    model = YOLO(config.base_weights)
    model.train(data=config.data_yaml, epochs=config.epochs,
                imgsz=config.image_size, batch=config.batch,
                lr0=config.learning_rate, patience=config.patience,
                seed=config.seed, device=config.device,
                project=config.output_dir, name=config.run_name)
    run_dir = Path(config.output_dir) / config.run_name
    config.save(run_dir / "train_config.json")
    print(f"done. weights: {run_dir / 'weights' / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
