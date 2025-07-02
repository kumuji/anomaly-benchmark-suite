# OoDIS Benchmark Suite
Official evaluation toolkit for the [OoDIS: Anomaly Instance Segmentation and Detection Benchmark](https://vision.rwth-aachen.de/oodis)

**🏠 [Project Page](https://vision.rwth-aachen.de/oodis)** | **📄 [arXiv Paper](https://arxiv.org/abs/2406.11835)**

**[Instance Benchmark](https://codalab.lisn.upsaclay.fr/competitions/19384)** | **[Detection Benchmark](https://codalab.lisn.upsaclay.fr/competitions/19836)**

## Task Overview
Anomaly instance segmentation identifies unknown objects during inference (e.g., deer, cardboard boxes on roads).
Benchmark evaluates **instance-level segmentation** and **object detection** to support downstream tasks like planning and object tracking in complex driving scenarios.

## Key Features
- Extends labels from SegmentMeIfYouCan and FishyScapes Lost & Found
- Unified evaluation across 3 datasets
- Instance-level and Detection-level Benchmarks

## Datasets
| Dataset          | Images | Notes                                                                 |
|------------------|--------|-----------------------------------------------------------------------|
| RoadAnomaly21    | 100    | [Download](https://huggingface.co/datasets/kumuji/roadanomaly21_roadobstacle21) |
| RoadObstacle21   | 412    | [Download](https://huggingface.co/datasets/kumuji/roadanomaly21_roadobstacle21) |
| FishyScapes LaF  | 275    | **[Submit full Lost & Found (2104 images)](https://huggingface.co/datasets/kumuji/lost_and_found)** |

**Training Requirements:**
- CityScapes as in-distribution dataset
- Auxiliary data permitted (Mapillary, COCO, etc.)

## Evaluation Protocol
### Common to Both Tasks
- **Classes:** `inlier` (known), `outlier` (anomaly), `ignore` (ambiguous)
- **Focus:** Evaluation only on `outlier` instances
- **Min. Object Size:** 10 pixels (segmentation)
- **Metrics:** Weighted average across datasets

### Instance Segmentation
- **Metrics:** Weighted average of AP/AP50 across datasets
- **Framework:** CityScapes-style evaluation

### Detection
- **Metrics:** AP, AP50, AR1, AR10, AR100 + Predictions Per Frame
- **Framework:** COCO-style evaluation

## Submission Format
### Instance Segmentation Submission Format
**Required Structure:**
```tree
submission.zip
├── description.txt  # Optional method info
├── fishyscapes/     # All 2104 Lost & Found images
│   ├── [image_id]_instanceIds_[predicted_instance_id]_1.png
│   ├── ...
│   └── [image_id]_instanceIds_pred.txt
├── roadanomaly/     # 100 test images
└── roadobstacle/    # 412 test images
```

**File Requirements:**
1. PNG files: Binary masks for each instance
2. Prediction TXT file contains information about every predicted instance (per image):
```yaml
# Format: <filename> <class=1> <confidence>
[image_id]_instanceIds_0_1.png 1 0.85
[image_id]_instanceIds_1_1.png 1 0.72
...
[image_id]_instanceIds_N_1.png 1 0.72
```
Where `N` is the number of instances in the image.

### Detection Segmentation Submission Format
**Required Structure:**
```
submission.zip
├── description.txt  # Optional
├── fishyscapes.json
├── roadanomaly.json
└── roadobstacle.json
```

**JSON Format (COCO-style):**
```json
[
  {
    "image_id": "image_name.png",
    "bbox": [x, y, width, height],
    "category_id": 1,
    "score": 0.85
  },
  ...
]
```

### Optional `description.txt` in the submission:
You can include `description.txt` in your submission, to include information about your method. The file should be formatted as follows:
```
name: MyMethod
paper_link: https://paper.url
code_link: https://github.url
```

## Suite Usage Instructions

### 1. Verify Submission
```bash
python verify_submission.py \
  --task segmentation \
  --expected_files assets/expected_files.txt \
  ./submission.zip
```

### 2. Evaluate Predictions
```bash
# For instance segmentation:
python scoring_program/evaluate.py \
  data/fishyscapes_submission \
  data/fishyscapes \
  ./output

# For detection (auxiliary):
python scoring_program/evaluate_detection.py \
  data/fishyscapes_submission \
  labels \
  ./output
```

### Dataset Preparation
Download extended validation set labels:
[fs_lost_found_instance.zip](https://omnomnom.vision.rwth-aachen.de/data/ugains/fs_lost_found_instance.zip)

## Recommendations
- Always run verification before submission
- Include `description.txt` for method documentation
- Test with provided sample data
- Allow sufficient upload time (no progress indicator)

## Citation
```bibtex
@inproceedings{nekrasov2024oodis,
  title={{OoDIS: Anomaly Instance Segmentation and Detection Benchmark}},
  author={Nekrasov, Alexey and Zhou, Rui and Ackermann, Miriam and Hermans, Alexander and Leibe, Bastian and Rottmann, Matthias},
  booktitle = {{International Conference on Robotics and Automation (ICRA)}},
  year={2024}
}
```

---

**Important Notes:**
- FishyScapes submissions require **BOTH** train/test sets
- Minimum 1 instance prediction per anomalous image
- Each instance is a separate PNG file
- Check individual benchmarks for even more details on submission format and evaluation
