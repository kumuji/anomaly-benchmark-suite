---
venue: ICRA
year: 2025
repo: kumuji__anomaly-benchmark-suite
url: https://github.com/kumuji/anomaly-benchmark-suite
commit: "1561900"
paper: "OoDIS: Anomaly Instance Segmentation and Detection Benchmark"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/ (README.md, run_demo.sh, validate_evaluator.py, score_predictions.py, scoring.py, prepare_labels.py, fetch_lost_found_val.py, Dockerfile.ugains, ugains_predict.py)
base_image: python:3.11-slim (scorers); local PyTorch 2.0.1 + CUDA 11.8 image (optional UGainS inference)
gpu_required: optional
data: "downloaded: public instance labels of 100 FS Lost & Found validation images (0.7 MB), the 100 images (0.3 GB by range requests), UGainS checkpoint (0.4 GB), half-precision SAM ViT-H (1.3 GB)"
demo: Scores constructed predictions with known results using the unmodified scoring programs; with mounted predictions, scores the released UGainS model on the 100 public validation images
run_command: docker build -t oodis . && docker run --rm -v <predictions>:/predictions:ro oodis
result: partial
result_detail: "No number of the OoDIS paper reproduced: its tables use 787 test images with private labels (CodaLab). Scorers correct on 10 of 10 constructed cases (7 segmentation, 3 detection). UGainS, released weights, scored by evaluate.py on the 100 public FS L&F validation images: AP 29.84, AP50 48.59, against 29.75 and 48.35 in the UGainS paper"
fixes: "flat label folder made from the zip (evaluate.py does not look in sub-folders); COCO label file for detection built from the instance labels (the original is not published); 100 images read out of a 5.8 GB zip with range requests; pyquaternion added for the cityscapesScripts reference; UGainS metric objects replaced by a writer of the submission format; half-precision copy of SAM ViT-H to limit downloads"
image_size: 331 MB (scorers); 16.9 GB (UGainS, of which 16.4 GB is the local base)
build_minutes: 3
work_minutes: 75
date: "2026-12-22"
---

## Summary

The repository holds the scoring programs of the OoDIS benchmark: AP and AP50 for anomaly instance segmentation, and COCO box metrics for detection. It contains no model, no labels and no predictions.

**No number of the OoDIS paper was reproduced.** Its Tables II to V are computed on 787 test images whose instance labels are kept on the CodaLab server. Nothing was submitted there.

What could be checked:

- The scoring programs give the known result on all 10 constructed cases, and agree with the original cityscapesScripts and with pycocotools.
- UGainS, the best method of the paper's tables, has a public checkpoint. Run on the 100 public validation images and scored by this repository's `evaluate.py`, it gives AP 29.84 and AP50 48.59. The UGainS paper reports 29.75 and 48.35 for the same validation set.

The result is partial, because the match is with the UGainS paper and not with the OoDIS paper.

## Repository

- `scoring_program/evaluate.py`: instance AP with a copy of the Cityscapes evaluator, minimum region 10 pixels.
- `scoring_program/evaluate_detection.py`: COCO box metrics and predictions per frame.
- `verify_submission.py`: format check of a CodaLab zip.
- One branch, no pull requests, one open issue (#1, a request to publish the dataset on Hugging Face).

What is public:

| Item | Public? |
| --- | --- |
| Instance labels, 100 FS Lost & Found validation images | yes, `fs_lost_found_instance.zip` (188 instances; one image has none) |
| Instance labels, test sets (275 + 100 + 412 images) | no |
| Images of all sets | yes, two Hugging Face mirrors |
| Box labels for detection (`fishyscapes_label.json`) | no |
| Submission files of the three methods | none found |
| UGainS checkpoint and ignore mask | yes, authors' server |

## Steps

### Pass criterion (written 2026-12-22, before any evaluator or model run)

What is public: instance labels of the 100 FS Lost & Found *validation* images. The labels behind Tables II-V (275 + 100 + 412 test images) are private (CodaLab). So no number of the OoDIS tables can be recomputed, whatever the outcome below.

- A. Evaluator, segmentation (`scoring_program/evaluate.py`), on the 100 public labels:
  A1 perfect predictions AP = AP50 = 100; A2 every 4th instance missing AP = AP50 = recall; A3 masks cut to IoU 0.72 AP = 50, AP50 = 100;
  A4 one confident false positive per image AP = 50 * 188/288; A5 the same false positives inside the ignore region AP = 100; A6 duplicates with a lower score AP = 100. Tolerance 1e-6.
  A7 random noisy predictions: same AP and AP50 as cityscapesScripts 2.2.2 (min. region 10) within 1e-9.
- B. Evaluator, detection (`evaluate_detection.py`): perfect boxes AP = AP50 = AR100 = 100, AR1 = (images with anomalies)/(instances), missing boxes AP = 101-point value of the recall; equal to pycocotools within 1e-9.
- C. UGainS (a method of the tables), authors' checkpoint, on the same 100 validation images, scored by `evaluate.py`: AP within 3.0 points of 29.75 and AP50 within 5.0 points of 48.35 (UGainS paper, Table 2, last row; not an OoDIS number).

PASS only if A, B and C all hold.

The criterion was not changed afterwards.

### What was done

1. Read the paper (arXiv 2406.11835v2), Tables II to V from the page images as well as from the text. The "Mean" columns of Tables II and III follow from the per-dataset columns with weights 275, 100 and 412: all 12 agree within 0.01.
2. Compared `scoring_program/evaluation/` with cityscapesScripts 2.2.2: only imports and one `try`/`except` for a missing file differ.
3. Built a CPU image and wrote constructed predictions in the README's submission format. The first run stopped at case A7 because cityscapesScripts needs `pyquaternion`; after adding it all cases passed.
4. Read the 100 validation images out of the 5.8 GB `leftImg8bit.zip` with HTTP range requests (308 MB).
5. Built UGainS (commit 82c0c6d) with its two CUDA extensions. The model, its parameters and its `test_step` are unmodified; only its metric objects are replaced, by a writer of the OoDIS format.
6. SAM ViT-H: used the half-precision copy `fastforks/sam-vit-h-fp16` (1.3 GB) instead of Meta's 2.6 GB file, to limit downloads. The file hash matches its model card, the 594 tensor names and shapes match Meta's file, and 24 sampled tensors are equal after rounding. Three of the 24 are half precision; the others are stored in full precision.
7. Ran the 100 images. The GPU was shared, so the run was stopped after 94 images when another job started to use it, and the last 6 were done later. A second full run could not be completed, because the GPU stayed in use: only 8 predictions were repeated (4 images, twice), and all their files are identical to the first run.

## Result

```
[labels] 100 images, 188 instances, 1 image(s) without anomaly
[segmentation] perfect          AP 100.0000 AP50 100.0000 | expected 100.0000 100.0000 | ok
[segmentation] missing          AP  75.0000 AP50  75.0000 | expected  75.0000  75.0000 | ok
[segmentation] iou072           AP  50.0000 AP50 100.0000 | expected  50.0000 100.0000 | ok
[segmentation] false_positives  AP  32.6389 AP50  32.6389 | expected  32.6389  32.6389 | ok
[segmentation] ignored_region   AP 100.0000 AP50 100.0000 | expected 100.0000 100.0000 | ok
[segmentation] duplicates       AP 100.0000 AP50 100.0000 | expected 100.0000 100.0000 | ok
[segmentation] noisy            AP  14.6390 AP50  30.8616 | expected  14.6390  30.8616 | ok
[detection]    perfect          AP 100.0000/100.0000 AP50 100.0000/100.0000 AR100 100.0000/100.0000 AR1 52.6596/52.6596 (ours/expected) | ok
[detection]    missing          AP 75.2475/75.2475 AP50 75.2475/75.2475 AR100 75.0000/75.0000 (ours/expected) | ok
[detection]    noisy            AP 19.6103/19.6103 AP50 38.1276/38.1276 AR1 16.3298/16.3298 AR10 45.6915/45.6915 AR100 45.6915/45.6915 (ours/expected) | ok
[evaluator] PASS
[ugains] segmentation AP 29.84 AP50 48.59 (cityscapesScripts: 29.84 48.59)
[ugains] detection AP 19.78 AP50 28.35 AR1 15.53 AR10 51.76 AR100 52.39 PPF 13.07
[ugains] AP: 29.84, UGainS paper 29.75 +/- 3.0: ok
[ugains] AP50: 48.59, UGainS paper 48.35 +/- 5.0: ok
[demo] RESULT: PASS (evaluator checks and UGainS on 100 FS L&F validation images; no number of the OoDIS paper is reproduced, its test labels are private)
```

(The same command without network gives the same lines.)

UGainS, FS Lost & Found validation set, 100 images:

| Metric | This run | UGainS paper, Table 2 | Difference |
| --- | --- | --- | --- |
| AP | 29.84 | 29.75 | +0.09 |
| AP50 | 48.59 | 48.35 | +0.24 |

The pixel-level scores of the UGainS paper (pAP 80.08, FPR95 6.61) were not checked: they need all 100 images in one run, and the run was interrupted.

For orientation only, not a comparison: on the private FS Lost & Found *test* set (275 images) the OoDIS paper gives UGainS AP 27.14 and AP50 45.82 (Table II), and for detection AP 15.55 and AP50 24.27 (Table III). On the validation set the detection scorer gives AP 19.78, AP50 28.35, AR1 15.53, AR10 51.76, AR100 52.39 and 13.07 predictions per frame, with box labels made here from the instance labels.

GPU: at most 280 W and 63 C, 9.3 GiB of memory, about 4 to 5 s per image with 3 CPU cores. The run overlapped with the other GPU job for at most about 5 s before it was stopped.

### Problems found in the repository

Checked by running them:

1. `verify_submission.py --task detection` rejects a zip that has the optional `description.txt` described in the README. Line 37 tests `expected_files >= files`, and `description.txt` is not in `expected_files`. The same zip without the file is accepted.
2. `verify_submission.py --task segmentation` rejects a zip without explicit directory entries (`zip -D`, or Python's `zipfile`), because it only counts entries that are directories.
3. The released `evaluate.py` handles only the FS Lost & Found file names. With the RoadAnomaly21 and RoadObstacle21 names listed in `assets/expected_files.txt` it stops: `TypeError` for `airplane0000`, "Found no prediction" for `curvy-street_carton_5` (`get_fs_file_info`, lines 37 to 44). The label names used on the server are not known, so this assumes that they follow the prediction names.
4. `evaluate.py` caches `gtinstances.json`, with absolute paths, in the labels folder. If the folder is moved after the first run, the next run ends with `KeyError`.
5. `evaluate.py` looks for labels only in the top level of the labels folder (line 58), but `fs_lost_found_instance.zip` has sub-folders. With the zip unpacked as it is, the script writes `AP: nan` and `AP50: nan` and exits without an error. `prepare_labels.py` makes the flat folder.

`docker/suggested_fixes.patch` has a small change for each of the five. It is not applied in the image. With it, all these cases work, incomplete or unexpected zips are still rejected, and the output shown under Result does not change.

Seen by reading:

- The README asks for "all 2104" Lost & Found images, but `expected_files.txt` lists 2239, which is also the number of images in the zip on Hugging Face.
- The leaderboard page of the project (`kumuji/oodis_website`, `leaderboard.html`, read again on 2026-12-22) shows 27.22 and 46.54 for Mask2Anomaly on RoadObstacle21. These are the UGainS values; Table II has 17.23 and 28.44, which agree with the mean.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kumuji__anomaly-benchmark-suite.git
cd kumuji__anomaly-benchmark-suite
docker build -t oodis .
docker run --rm oodis                 # evaluator checks only, CPU, about 2 minutes
```

For the UGainS scores follow `docker/README.md`: it downloads the labels, the 100 images and the weights to `<data>`, runs the inference on an NVIDIA GPU (9.3 GiB of memory at peak), and then:

```bash
docker run --rm -v <data>/predictions:/predictions:ro oodis
```

## Limitations / notes

- The tables of the OoDIS paper cannot be recomputed without the private labels. Mask2Anomaly and U3HS were not run.
- The tolerance for UGainS (3 and 5 points) was chosen here, not by the authors.
- `Dockerfile.ugains` was tested only on a local base image with Python 3.10, PyTorch 2.0.1 and CUDA 11.8. Its public default base (`pytorch/pytorch:2.0.1-cuda11.7-cudnn8-devel`) was not tested, to limit downloads.
- Case A7 and the "noisy" detection case compare with the libraries the code comes from, so they show that the wrappers change nothing. The independent evidence is in the cases with a known score.
- UGainS has no CPU path: its code calls `.cuda()` directly. The scorers need no GPU.
- The UGainS repository has no licence file; its code is cloned at build time and not redistributed.
- `evaluate_detection.py` runs `pip install` when it starts; the image already has that version, so no network is needed.

## Reviewer note (2026-12-22)

- Result `partial` confirmed. The labels of the benchmark's test sets are private, so no number of this paper can be recomputed. The agreement of UGainS (AP 29.84 and AP50 48.59 against 29.75 and 48.35) is with the UGainS paper on the public validation images. It shows that the released scorer and the released model work together as published.
- Checked: the criterion was written before the first run; the values of the UGainS paper; the reasons of the rejected zip files in `verify_submission.py`; the output of the tool checks.
