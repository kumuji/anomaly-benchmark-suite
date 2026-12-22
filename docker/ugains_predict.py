"""Run the released UGainS model and write its instances as an OoDIS submission.

Inference only. The model, its parameters (sam_sampling.yaml) and its test_step
are the unmodified code of https://github.com/kumuji/ugains; only the metric
objects are replaced, by a writer of the OoDIS submission format.

Usage: python ugains_predict.py <images> <labels> <weights> <submission>
"""
import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file

UGAINS = Path("/opt/ugains")
sys.path.insert(0, str(UGAINS))

from ugains.metrics.ood import OODMetrics  # noqa: E402
from ugains.models.sam_sampling import Segmentation  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class SubmissionWriter:
    """Takes the place of CityscapesInstanceEvaluator; same inputs."""

    def __init__(self, folder):
        self.folder = folder
        self.counts = []

    def add(self, prediction, targets):
        for instances, target in zip(prediction, targets):
            name = Path(target).name[: -len("_instanceIds.png")]
            masks, scores = instances["masks"], instances["scores"]
            self.counts.append(len(scores))
            if not len(scores):
                masks, scores = np.zeros((1, 1024, 2048), np.uint8), [[-1.0]]
            lines = []
            for number, (mask, score) in enumerate(zip(masks, scores)):
                filename = f"{name}_instanceIds_{number}_1.png"
                Image.fromarray(mask * 255).save(self.folder / filename)
                lines.append(f"{filename} 1 {float(score[0])!r}")
            (self.folder / f"{name}_instanceIds_pred.txt").write_text(
                "\n".join(lines) + "\n")


def load_pair(images_dir, label_path):
    name = label_path.name.replace("_gtCoarse_instanceIds", "_leftImg8bit")
    with Image.open(images_dir / name) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    label = np.array(Image.open(label_path))
    semantic = np.full(label.shape, 255, dtype=np.uint8)  # void
    semantic[label == 7] = 0
    semantic[label >= 1000] = 1
    return ((pixels - MEAN) / STD).transpose(2, 0, 1), semantic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true",
                        help="skip pairs of images that already have predictions")
    args = parser.parse_args()
    args.submission.mkdir(parents=True, exist_ok=True)

    config = OmegaConf.load(UGAINS / "ugains/conf/model/sam_sampling.yaml").model_config
    loss = OmegaConf.create({"_target_": "torch.nn.Identity"})  # training only
    with tempfile.TemporaryDirectory() as scratch:
        # The half-precision copy of the SAM weights, back in the .pth layout.
        state = load_file(args.weights / "sam_vit_h_fp16.safetensors")
        checkpoint = Path(scratch) / "sam_vit_h.pth"
        torch.save({k: v.float() for k, v in state.items()}, checkpoint)
        config.sam_checkpoint = str(checkpoint)
        config.ignore_mask = str(args.weights / "ignore_mask.pth")
        config.model_path = str(args.weights / "rude0fhk.ckpt")
        model = Segmentation(OmegaConf.to_container(config), None, None, loss, None)
    released = torch.load(args.weights / "rude0fhk.ckpt", map_location="cpu")
    result = model.test_proposal_sampler.nls_model.load_state_dict(
        released["state_dict"], strict=False)
    print(f"[ugains] checkpoint: {len(result.missing_keys)} missing keys, "
          f"unexpected keys: {result.unexpected_keys[:5]}")
    model = model.cuda().eval()
    writer = SubmissionWriter(args.submission)
    model.metrics = {"instance": writer, "ood": OODMetrics(ignore_label=255)}

    labels = sorted(args.labels.glob("*_instanceIds.png"))[: args.limit]
    start = time.time()
    with torch.no_grad():
        for first in range(0, len(labels), 2):  # validation_batch_size: 2
            batch = labels[first : first + 2]
            done = [args.submission / f"{path.stem}_pred.txt" for path in batch]
            if args.resume and all(path.exists() for path in done):
                continue
            pairs = [load_pair(args.images, path) for path in batch]
            images = torch.from_numpy(np.stack([p[0] for p in pairs])).float().cuda()
            target = {
                "sem_seg": torch.from_numpy(np.stack([p[1] for p in pairs])),
                "id": [str(path) for path in batch],
                "panoptic_id": [""] * len(batch),
            }
            model.test_step((images, target), first)
    torch.cuda.synchronize()
    images_run = len(writer.counts)
    if not images_run:
        print("[ugains] nothing left to do")
        return
    print(f"[ugains] {images_run} images, {sum(writer.counts)} instances "
          f"({min(writer.counts)} to {max(writer.counts)} per image), "
          f"{(time.time() - start) / images_run:.2f} s per image, peak GPU memory "
          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    pixel = model.metrics["ood"].value()
    print(f"[ugains] pixel level on these {images_run} images (labels derived from the instance labels): "
          f"pAP {pixel['AP']:.2f} FPR95 {pixel['FPR95']:.2f} "
          "(UGainS paper: 80.08 and 6.61)")


if __name__ == "__main__":
    main()
