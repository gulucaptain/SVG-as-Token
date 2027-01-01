"""Panoptic segmentation of photos: Mask2Former (drafts), EoMT (reading generated images back), OneFormer."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from svgtoken.config import ASSETS

MODELS = {
    "m2f": {"coco": "facebook/mask2former-swin-large-coco-panoptic", "ade": "facebook/mask2former-swin-large-ade-panoptic"},
    "oneformer": {"coco": "shi-labs/oneformer_coco_swin_large", "ade": "shi-labs/oneformer_ade20k_swin_large"},
    "eomt": {"coco": "tue-mps/coco_panoptic_eomt_large_640", "ade": "tue-mps/ade20k_panoptic_eomt_large_640"},
}


class Segmenter:
    def __init__(self, vocab: str = "coco", model: str = "m2f", device: str | None = None):
        import torch
        import transformers as tf
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        name, self.kind, self.device = MODELS[model][vocab], model, device
        proc, net = {"m2f": (tf.AutoImageProcessor, "Mask2FormerForUniversalSegmentation"),
                     "oneformer": (tf.OneFormerProcessor, "OneFormerForUniversalSegmentation"),
                     "eomt": (tf.AutoImageProcessor, "EomtForUniversalSegmentation")}[model]
        self.proc = proc.from_pretrained(name)
        self.model = getattr(tf, net).from_pretrained(name).to(device).eval()
        cats = json.loads((ASSETS / f"categories_{vocab}.json").read_text())
        by_name = {c["name"]: c for c in cats}
        self.classes = {}
        for k, n in self.model.config.id2label.items():
            c = by_name.get(n) or by_name.get(n.replace("_", "-"))
            if c is None and vocab == "ade":
                c = cats[int(k)]
            if c is None:
                raise KeyError(f"{name}: label {k} {n!r} is not a {vocab} category")
            self.classes[int(k)] = c
        self.stuff = {k for k, c in self.classes.items() if not c["isthing"]}

    def __call__(self, img: Image.Image, threshold: float = 0.8, overlap: float = 0.8):
        """-> (label map int32 (H, W), 0 = nothing; [{id, name, isthing}])"""
        import torch
        kw = dict(task_inputs=["panoptic"]) if self.kind == "oneformer" else {}
        with torch.no_grad():
            out = self.model(**self.proc(images=img, return_tensors="pt", **kw).to(self.device))
        fuse = dict(stuff_classes=sorted(self.stuff)) if self.kind == "eomt" else dict(label_ids_to_fuse=self.stuff)
        res = self.proc.post_process_panoptic_segmentation(
            out, threshold=threshold, overlap_mask_area_threshold=overlap, target_sizes=[img.size[::-1]], **fuse)[0]
        L = res["segmentation"].cpu().numpy().astype(np.int32)
        L[L < 0] = 0
        segs = []
        for s in res["segments_info"]:
            c = self.classes[int(s["label_id"])]
            segs.append(dict(id=int(s["id"]), name=c["name"], isthing=bool(c["isthing"])))
        return L, segs
