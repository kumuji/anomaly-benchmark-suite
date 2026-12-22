"""Check the OoDIS scoring programs on cases whose score is known in advance.

Ground truth: the public instance labels of the 100 FS Lost & Found validation
images. Predictions are built from these labels, written in the submission
format of the README, and scored by the unmodified upstream scripts.

Usage: python docker/validate_evaluator.py <labels_dir> <work_dir>
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import scoring

VOID, INLIER = 1, 7


def load_labels(labels_dir):
    labels = {}
    for path in sorted(Path(labels_dir).glob("*_instanceIds.png")):
        labels[path.name[: -len("_instanceIds.png")]] = np.array(Image.open(path))
    return labels


def square_in(region, side=20):
    """Return a side x side square that lies completely inside a region."""
    integral = np.pad(region.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    total = (
        integral[side:, side:]
        - integral[:-side, side:]
        - integral[side:, :-side]
        + integral[:-side, :-side]
    )
    row, col = np.argwhere(total == side * side)[0]
    mask = np.zeros(region.shape, dtype=bool)
    mask[row : row + side, col : col + side] = True
    return mask


def build(labels, case, rng):
    """Predictions {image: [(mask, score), ...]} for one constructed case."""
    predictions, counter = {}, 0
    for name, label in labels.items():
        items = []
        for instance in np.unique(label[label >= 1000]):
            mask = label == instance
            counter += 1
            if case == "missing" and counter % 4 == 0:
                continue
            if case == "iou072":
                rows, cols = np.nonzero(mask)
                keep = math.ceil(0.72 * len(rows))
                mask = np.zeros_like(mask)
                mask[rows[:keep], cols[:keep]] = True
            if case == "noisy":
                if rng.random() < 0.2:
                    continue
                shift = tuple(int(v) for v in rng.integers(-3, 4, size=2))
                mask = np.roll(mask, shift, axis=(0, 1))
            score = float(rng.random()) if case == "noisy" else 0.5
            items.append((mask, score))
            if case == "duplicates":
                items.append((mask, 0.25))
            if case == "noisy" and rng.random() < 0.3:
                items.append((mask, float(rng.random())))
        if case == "false_positives":
            items.append((square_in(label == INLIER), 0.9))
        if case == "ignored_region":
            items.append((square_in(label == VOID), 0.9))
        if case == "noisy":
            for _ in range(int(rng.integers(0, 3))):
                items.append(
                    (np.roll(square_in(label == INLIER), int(rng.integers(0, 400)), 1),
                     float(rng.random()))
                )
        predictions[name] = items
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels_dir", type=Path)
    parser.add_argument("work_dir", type=Path)
    args = parser.parse_args()

    labels = load_labels(args.labels_dir)
    counts = [len(np.unique(lab[lab >= 1000])) for lab in labels.values()]
    total, images = sum(counts), len(labels)
    with_anomaly = sum(1 for count in counts if count)
    print(f"[labels] {images} images, {total} instances, "
          f"{images - with_anomaly} image(s) without anomaly")
    kept = total - total // 4

    expected = {
        "perfect": (100.0, 100.0),
        "missing": (100.0 * kept / total,) * 2,
        "iou072": (50.0, 100.0),
        "false_positives": (50.0 * total / (total + images),) * 2,
        "ignored_region": (100.0, 100.0),
        "duplicates": (100.0, 100.0),
    }
    ok = True
    for case in [*expected, "noisy"]:
        rng = np.random.default_rng(0)
        predictions = build(labels, case, rng)
        folder = args.work_dir / case / "submission"
        scoring.write_submission(predictions, folder)
        ours = scoring.run_evaluate(folder, args.labels_dir, args.work_dir / case)
        if case == "noisy":
            reference = scoring.run_cityscapes(folder, args.labels_dir)
            tolerance = 1e-9
        else:
            reference = dict(zip(("AP", "AP50"), expected[case]))
            tolerance = 1e-6
        good = all(abs(ours[k] - reference[k]) <= tolerance for k in ("AP", "AP50"))
        ok &= good
        print(f"[segmentation] {case:16s} AP {ours['AP']:8.4f} "
              f"AP50 {ours['AP50']:8.4f} | expected {reference['AP']:8.4f} "
              f"{reference['AP50']:8.4f} | {'ok' if good else 'DIFFERENT'}",
              flush=True)

    recall_points = np.linspace(0.0, 1.0, 101)
    interpolated = 100.0 * float(np.mean(recall_points <= kept / total + 1e-12))
    detection_expected = {
        "perfect": {"AP": 100.0, "AP50": 100.0, "AR100": 100.0,
                    "AR1": 100.0 * with_anomaly / total},
        "missing": {"AP": interpolated, "AP50": interpolated,
                    "AR100": 100.0 * kept / total},
        "noisy": None,
    }
    label_file = args.work_dir / "detection_labels" / "fishyscapes_label.json"
    scoring.write_detection_labels(labels, label_file)
    for case, wanted in detection_expected.items():
        predictions = build(labels, case, np.random.default_rng(0))
        folder = args.work_dir / case / "detection"
        scoring.write_detection(predictions, folder)
        ours = scoring.run_evaluate_detection(
            folder, label_file.parent, args.work_dir / case / "detection_scores"
        )
        tolerance = 1e-6
        if wanted is None:
            wanted = scoring.run_coco(folder / "fishyscapes.json", label_file)
            tolerance = 1e-9
        good = all(abs(ours[k] - v) <= tolerance for k, v in wanted.items())
        ok &= good
        print(f"[detection]    {case:16s} "
              + " ".join(f"{k} {ours[k]:.4f}/{v:.4f}" for k, v in wanted.items())
              + f" (ours/expected) | {'ok' if good else 'DIFFERENT'}", flush=True)

    summary = args.work_dir / "validation.json"
    summary.write_text(json.dumps({"evaluator_ok": bool(ok)}))
    print(f"[evaluator] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
