"""Compose independent 2GAO placements on one normal image and export their masks."""
import json
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import geometry as G


class OverlapError(ValueError):
    """A pair of actual placements intersects, even if the drawings were disjoint."""

    def __init__(self, first, second, pixels):
        self.first, self.second, self.pixels = first, second, pixels
        super().__init__(f"Layers {first} and {second} overlap by {pixels} pixels")


def _union(layers, shape):
    owner = np.zeros(shape, np.int32)
    for index, layer in enumerate(layers, 1):
        mask = G.as_bool(layer["paste_mask"])
        if mask.shape != shape or not mask.any():
            raise ValueError(f"Empty or incorrectly sized mask in layer {index}")
        previous = owner[mask]
        collisions = previous[previous != 0]
        if collisions.size:
            first = int(collisions.min())
            raise OverlapError(first, index, int(np.count_nonzero(collisions == first)))
        owner[mask] = index
    return owner != 0


def combine_plans(plans):
    """Return a single paste / inpainting plan without changing any input plan.

    Each layer was fitted to the original image, never a previous model output.
    Use the actual placements after snapping and clipping for both collision
    detection and supervision. For joint refinement call generate with zoom=1.
    """
    plans = list(plans)
    if not plans:
        raise ValueError("At least one placement is required")
    normal = plans[0]["normal"]
    paste = _union(plans, normal.shape[:2])
    if len(plans) == 1:
        return plans[0]

    composite = normal.copy()
    edit = np.zeros_like(paste)
    occupied = paste.copy()
    for plan in plans:
        if plan["normal"] is not normal and not np.array_equal(normal, plan["normal"]):
            raise ValueError("All placements must use the same normal image")
        mask = G.as_bool(plan["paste_mask"])
        # Preserve core.build_plan's two-pixel feather. Actual masks always
        # win over halos. Where two halos meet, keep the earlier layer's edge.
        footprint = G.dilate(mask, 2)
        take = mask | (footprint & ~occupied)
        composite[take] = plan["composite"][take]
        occupied |= footprint
        edit |= G.as_bool(plan["edit_mask"])

    # Feather the union once to avoid seams between nearby edits.
    blend = cv2.GaussianBlur(edit.astype(np.float32), (0, 0), 3.0)
    blend = np.clip((blend - 0.5) * 2.0, 0, 1) * edit
    info = dict(mode="multi", layer_count=len(plans), paste_area=int(paste.sum()),
                paste_area_frac=float(paste.mean()), edit_area_frac=float(edit.mean()))
    return dict(normal=normal, composite=composite, paste_mask=paste, edit_mask=edit,
                blend=blend, info=info)


def _json_value(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported metadata type: {type(value).__name__}")


def save_result(out_dir, result, normal_path, layers):
    """Save image, union mask, individual placement masks and their provenance.

    Validate against the generated mask before writing. Exclusive creation keeps
    earlier exports intact, and failed saves remove only their own partial files.
    """
    layers = list(layers)
    image = result["image"]
    if not layers or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB image and at least one layer")
    union = _union(layers, image.shape[:2])
    if not np.array_equal(union, G.as_bool(result["mask"])):
        raise ValueError("Generated mask and layer masks do not agree")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = out / f"{stem}_image.png"
    mask_path = out / f"{stem}_mask.png"
    meta = dict(result.get("info", {}), normal=str(normal_path), image_file=image_path.name,
                mask_file=mask_path.name, layer_count=len(layers), layers=[])
    if len(layers) == 1:
        meta["reference"] = layers[0]["metadata"].get("reference")

    with ExitStack() as rollback:
        def create(path):
            stream = path.open("xb")
            rollback.callback(path.unlink, missing_ok=True)
            return stream

        def write_png(path, pixels):
            with create(path) as f:
                Image.fromarray(pixels).save(f, format="PNG")

        write_png(image_path, image)
        write_png(mask_path, union.astype(np.uint8) * 255)
        for index, layer in enumerate(layers, 1):
            mask = G.as_bool(layer["paste_mask"])
            path = out / f"{stem}_layer_{index:02d}_mask.png"
            write_png(path, mask.astype(np.uint8) * 255)
            meta["layers"].append(dict(layer["metadata"], index=index, mask_file=path.name,
                                       paste_area=int(mask.sum())))
        with create(out / f"{stem}_info.json") as f:
            f.write(json.dumps(meta, indent=2, default=_json_value, ensure_ascii=False,
                               allow_nan=False).encode("utf-8"))
        rollback.pop_all()
    return image_path
