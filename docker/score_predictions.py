"""Score a submission folder for the 100 public FS Lost & Found images.

Usage: python docker/score_predictions.py <submission> <labels_dir> <work_dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import scoring
from validate_evaluator import load_labels

# UGainS paper (arXiv 2308.02046), Table 2, last row: FS L&F validation set.
TARGET = {"AP": (29.75, 3.0), "AP50": (48.35, 5.0)}


def read_submission(folder):
    predictions = {}
    for text in sorted(folder.glob("*_instanceIds_pred.txt")):
        items = []
        for line in text.read_text().splitlines():
            filename, _, score = line.split()
            items.append((np.array(Image.open(folder / filename)) > 0, float(score)))
        predictions[text.name[: -len("_instanceIds_pred.txt")]] = items
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("labels_dir", type=Path)
    parser.add_argument("work_dir", type=Path)
    args = parser.parse_args()

    ours = scoring.run_evaluate(args.submission, args.labels_dir, args.work_dir)
    reference = scoring.run_cityscapes(args.submission, args.labels_dir)
    print(f"[ugains] segmentation AP {ours['AP']:.2f} AP50 {ours['AP50']:.2f} "
          f"(cityscapesScripts: {reference['AP']:.2f} {reference['AP50']:.2f})")

    labels = load_labels(args.labels_dir)
    label_file = args.work_dir / "detection_labels" / "fishyscapes_label.json"
    scoring.write_detection_labels(labels, label_file)
    scoring.write_detection(read_submission(args.submission),
                            args.work_dir / "detection")
    boxes = scoring.run_evaluate_detection(
        args.work_dir / "detection", label_file.parent,
        args.work_dir / "detection_scores")
    print("[ugains] detection "
          + " ".join(f"{key} {value:.2f}" for key, value in boxes.items()))

    ok = True
    for key, (target, tolerance) in TARGET.items():
        good = abs(ours[key] - target) <= tolerance
        ok &= good
        print(f"[ugains] {key}: {ours[key]:.2f}, UGainS paper {target} "
              f"+/- {tolerance}: {'ok' if good else 'OUT OF RANGE'}")
    (args.work_dir / "ugains.json").write_text(
        json.dumps({"segmentation": ours, "detection": boxes, "ok": ok}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
