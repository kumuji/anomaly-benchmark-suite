"""Helpers: write predictions in the OoDIS formats and call the scorers."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from collections import namedtuple
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PROGRAM = ROOT / "scoring_program"


def write_submission(predictions, folder):
    """One PNG per instance plus one *_instanceIds_pred.txt per image."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, items in predictions.items():
        if not items:
            # The scorer wants at least one line per image; it skips empty masks.
            items = [(np.zeros((1024, 2048), dtype=bool), 0.0)]
        lines = []
        for number, (mask, score) in enumerate(items):
            filename = f"{name}_instanceIds_{number}_1.png"
            Image.fromarray(mask.astype(np.uint8) * 255).save(
                folder / filename, compress_level=1
            )
            lines.append(f"{filename} 1 {score!r}")
        (folder / f"{name}_instanceIds_pred.txt").write_text("\n".join(lines) + "\n")


def box_of(mask):
    rows, cols = np.nonzero(mask)
    x, y = int(cols.min()), int(rows.min())
    return [x, y, int(cols.max()) - x + 1, int(rows.max()) - y + 1]


def image_id(name):
    return name.replace("_gtCoarse", "_leftImg8bit") + ".png"


def write_detection(predictions, folder):
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        {"image_id": image_id(name), "bbox": box_of(mask), "category_id": 1,
         "score": score}
        for name, items in predictions.items()
        for mask, score in items
        if mask.any()
    ]
    (folder / "fishyscapes.json").write_text(json.dumps(rows))


def write_detection_labels(labels, path):
    """COCO boxes from the instance labels (the original file is not public)."""
    images, annotations = [], []
    for name, label in labels.items():
        images.append({"id": image_id(name), "file_name": image_id(name),
                       "height": label.shape[0], "width": label.shape[1]})
        for instance in np.unique(label[label >= 1000]):
            box = box_of(label == instance)
            annotations.append(
                {"id": len(annotations) + 1, "image_id": image_id(name),
                 "category_id": 1, "bbox": box, "area": box[2] * box[3],
                 "iscrowd": 0}
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(
        {"images": images, "annotations": annotations,
         "categories": [{"id": 1, "name": "outlier"}]}
    ))


def read_scores(folder):
    pairs = (line.split(": ") for line in
             (Path(folder) / "scores.txt").read_text().splitlines())
    return {key: float(value) for key, value in pairs}


def run_script(script, *arguments):
    """Run an upstream script in a scratch folder (it writes matches.json)."""
    with tempfile.TemporaryDirectory() as scratch:
        done = subprocess.run(
            [sys.executable, str(PROGRAM / script), *map(str, arguments)],
            cwd=scratch, capture_output=True, text=True,
            env={**os.environ, "PIP_ROOT_USER_ACTION": "ignore"}, check=False,
        )
    if done.returncode:
        print(done.stdout[-2000:], done.stderr[-4000:], sep="\n")
        raise SystemExit(f"{script} failed")
    return done.stdout


def run_evaluate(submission, labels_dir, output):
    # The scorer caches gtinstances.json (absolute paths) next to the labels.
    cache = Path(labels_dir) / "gtinstances.json"
    cache.unlink(missing_ok=True)
    Path(output).mkdir(parents=True, exist_ok=True)
    run_script("evaluate.py", submission, labels_dir, output)
    cache.unlink(missing_ok=True)
    return read_scores(output)


def run_evaluate_detection(submission, labels_dir, output):
    Path(output).mkdir(parents=True, exist_ok=True)
    text = run_script("evaluate_detection.py", submission, labels_dir, output)
    scores = read_scores(output)
    scores["PPF"] = float(text.rsplit("'ppf': ", 1)[1].split("}")[0].split(",")[0])
    return scores


def run_cityscapes(submission, labels_dir):
    """The same scores from the original cityscapesScripts package."""
    import cityscapesscripts.evaluation.evalInstanceLevelSemanticLabeling as cs

    info = namedtuple("info", ["city", "sequenceNb", "frameNb"])

    def file_info(path):
        parts = Path(path).name.split("_")
        return info("_".join(parts[:-4]), parts[-4], parts[-3])

    before = Path.cwd()
    with tempfile.TemporaryDirectory() as scratch:
        for text in Path(submission).glob("*.txt"):
            rows = [line.split() for line in text.read_text().splitlines()]
            for filename, _, _ in rows:
                (Path(scratch) / filename).symlink_to(
                    (Path(submission) / filename).resolve())
            (Path(scratch) / text.name).write_text(
                "".join(f"{row[0]} 26 {row[2]}\n" for row in rows))
        cs.args.predictionPath = str(Path(scratch).resolve())
        cs.args.predictionWalk = None
        cs.args.gtInstancesFile = str(Path(scratch) / "gtInstances.json")
        cs.args.JSONOutput = False
        cs.args.quiet = True
        cs.args.minRegionSizes = np.array([10, 10, 10])
        cs.getCsFileInfo = file_info
        truth = [str(p.resolve()) for p in
                 sorted(Path(labels_dir).glob("*_instanceIds.png"))]
        os.chdir(scratch)
        try:
            found = [cs.getPrediction(path, cs.args) for path in truth]
            result = cs.evaluateImgLists(found, truth, cs.args)["averages"]
        finally:
            os.chdir(before)
    return {"AP": result["allAp"] * 100, "AP50": result["allAp50%"] * 100}


def run_coco(predictions_json, label_json, kind="bbox"):
    """The same scores from pycocotools directly."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        truth = COCO(str(label_json))
        evaluation = COCOeval(truth, truth.loadRes(str(predictions_json)), kind)
        evaluation.evaluate()
        evaluation.accumulate()
        evaluation.summarize()
    names = {"AP": 0, "AP50": 1, "AR1": 6, "AR10": 7, "AR100": 8}
    return {key: float(evaluation.stats[i]) * 100 for key, i in names.items()}
