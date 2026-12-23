# Docker files for the OoDIS benchmark suite

| File | Purpose |
| --- | --- |
| `../Dockerfile` | CPU image with the scoring programs and the public validation labels |
| `run_demo.sh` | Default command: evaluator checks, plus UGainS scores if predictions are mounted |
| `validate_evaluator.py` | Constructed predictions whose score is known in advance |
| `score_predictions.py` | Scores a submission for the 100 public FS Lost & Found images |
| `scoring.py`, `prepare_labels.py` | Helpers: submission formats, flat label folder |
| `Dockerfile.ugains`, `ugains_predict.py` | Optional GPU inference with the released UGainS model |
| `fetch_lost_found_val.py` | Reads the 100 images out of the 5.8 GB zip with range requests (0.3 GB) |
| `suggested_fixes.patch` | Small fixes for `evaluate.py` and `verify_submission.py`; not applied in the image |

## Evaluator only

```bash
docker build -t oodis .
docker run --rm oodis
```

## With UGainS predictions

`Dockerfile.ugains` was tested only on a local base image (Python 3.10, PyTorch
2.0.1, CUDA 11.8). Its public default base was **not** tested; another one can be
given with `--build-arg BASE_IMAGE=...`.

```bash
# 1. labels, images and weights
curl -LO https://omnomnom.vision.rwth-aachen.de/data/ugains/fs_lost_found_instance.zip
python docker/prepare_labels.py fs_lost_found_instance.zip data/labels
python docker/fetch_lost_found_val.py data/labels data/images      # needs requests
mkdir -p data/weights data/predictions
curl -L -o data/weights/rude0fhk.ckpt https://omnomnom.vision.rwth-aachen.de/data/ugains/rude0fhk.ckpt
curl -L -o data/weights/ignore_mask.pth https://omnomnom.vision.rwth-aachen.de/data/ugains/ignore_mask.pth
curl -L -o data/weights/sam_vit_h_fp16.safetensors \
  https://huggingface.co/fastforks/sam-vit-h-fp16/resolve/main/sam-vit-h-fp16.safetensors
# 2. inference (GPU)
docker build -f docker/Dockerfile.ugains -t oodis-ugains .
docker run --rm --gpus all --user "$(id -u)" -v "$PWD/data:/data" oodis-ugains \
  /data/images /data/labels /data/weights /data/predictions
# 3. scores
docker run --rm -v "$PWD/data/predictions:/predictions:ro" oodis
```

The SAM file is a half-precision copy of Meta's `sam_vit_h_4b8939.pth` (1.3 GB
instead of 2.6 GB).

The labels of the test sets are private, so the numbers obtained here are for
the validation set and cannot be compared with the tables of the OoDIS paper.
