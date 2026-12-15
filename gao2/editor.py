"""Per-defect editing state. No GUI, model or file dialogs."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import core, geometry as G
from .layers import combine_plans

S = core.SIZE
FITS = ("auto", "match", "overlap", "cover", "translate", "similarity")
CONTEXTS = ("off", "nearest", "best")
COLORS = (True, "local", False)
PALETTE = ("#36E2C1", "#FFAB62", "#B293FF", "#58B6FF", "#FF7893", "#E0DD68")


def find_mask(path):
    path = Path(path)
    mask = path.with_name(path.stem + "_mask.png")
    return mask if mask.is_file() else None


@dataclass(eq=False)
class Reference:
    path: Path
    mask_path: Path
    image: np.ndarray
    mask: np.ndarray

    @classmethod
    def load(cls, path, mask_path):
        mask = core.load_mask(mask_path)
        if not mask.any():
            raise EmptyMask()
        return cls(Path(path), Path(mask_path), core.load_rgb(path), mask)


class EmptyMask(ValueError):
    pass


class LayerError(ValueError):
    def __init__(self, index, key, detail=""):
        super().__init__(f"{index + 1}: {key} {detail}")
        self.index, self.key, self.detail = index, key, detail


@dataclass(eq=False)
class Layer:
    color: str
    ref: Reference = None
    mode: str = "draw"
    region: np.ndarray = field(default_factory=lambda: np.zeros((S, S), bool))
    center: tuple = None
    fit: str = "auto"
    context: str = "off"
    color_match: object = True
    snap: bool = False
    scale: float = 1.0
    angle: float = 0.0
    undo: list = field(default_factory=list)
    redo: list = field(default_factory=list)

    @property
    def placed(self):
        return self.center is not None if self.mode == "shape" else self.region.any()

    @property
    def has_content(self):
        # Both editing modes preserve their own target, even while hidden.
        return self.center is not None or self.region.any()

    def snapshot(self):
        return self.mode, self.center, np.packbits(self.region)

    def checkpoint(self, before=None):
        self.undo.append(self.snapshot() if before is None else before)
        del self.undo[:-40]
        self.redo.clear()

    def history(self, forward=False):
        src, dst = (self.redo, self.undo) if forward else (self.undo, self.redo)
        if src:
            dst.append(self.snapshot())
            self.mode, self.center, bits = src.pop()
            self.region = np.unpackbits(bits).reshape(S, S).astype(bool)

    def clear(self):
        self.checkpoint()
        self.region.fill(False)
        self.center = None

    def stroke(self, point, radius, previous=None, erase=False):
        if self.mode == "shape":
            self.center = None if erase else point
            return
        mask = self.region.view(np.uint8)
        if previous is not None:
            cv2.line(mask, previous, point, int(not erase), thickness=radius * 2)
        cv2.circle(mask, point, radius, int(not erase), -1)

    def _offset(self):
        return tuple(float(t - c) for t, c in zip(self.center, G.moments(self.ref.mask)["c"]))

    def target(self):
        if self.mode == "draw":
            return self.region
        if self.center is None or self.ref is None:
            return np.zeros_like(self.region)
        a = G.similarity(G.moments(self.ref.mask)["c"], self.scale, self.angle, self._offset())
        return G.warp_mask(self.ref.mask, a, (S, S))

    def plan(self, normal, obj):
        args = dict(scale=self.scale, context=self.context, color_match=self.color_match,
                    object_mask=obj, snap=self.snap and self.context == "off")
        if self.mode == "shape":
            args.update(offset=self._offset(), angle=self.angle)
        else:
            args.update(target_mask=self.region.copy(), mode=self.fit)
        plan = core.build_plan(normal, self.ref.image, self.ref.mask, **args)
        meta = dict(reference=str(self.ref.path), reference_mask=str(self.ref.mask_path),
                    mode=self.mode, fit=self.fit if self.mode == "draw" else None,
                    center=self.center if self.mode == "shape" else None, scale=self.scale,
                    angle=self.angle if self.mode == "shape" else None, color_match=self.color_match,
                    context=self.context, snap=args["snap"], info=plan["info"])
        return plan, dict(paste_mask=plan["paste_mask"], metadata=meta)


def prepare(normal, obj, layers):
    """Compute all placements against the clean image, before merging or running diffusion."""
    plans, exports = [], []
    for i, layer in enumerate(layers):
        if layer.ref is None:
            raise LayerError(i, "need_ref")
        if not layer.placed or (layer.mode == "draw" and layer.region.sum() < 9):
            raise LayerError(i, "need_region")
        try:
            plan, export = layer.plan(normal, obj)
        except ValueError as e:
            raise LayerError(i, "no_fit", str(e)) from e
        plans.append(plan)
        exports.append(export)
    return combine_plans(plans), exports


_HAZELNUT = (
    ("hole/004.png", 31, [(326, 201)]),
    ("cut/007.png", 11, [(206, 351), (325, 314)]),
    ("print/001.png", 20, [(149, 275), (222, 248)]),
)
_PCB = (
    ("burnt/027.JPG", (309, 352), 2),
    ("extra/028.JPG", (289, 177), 1),
    ("scratch/076.JPG", (196, 342), 1),
    ("damage/023.JPG", (121, 239), 1),
)


def example_available(root, pcb=False):
    base = root / "examples" / "studio" / ("pcb4" if pcb else "hazelnut")
    if not (base / "good" / ("0025.JPG" if pcb else "000.png")).is_file():
        return False
    donors = (base / "bad" / row[0] for row in (_PCB if pcb else _HAZELNUT))
    return all(path.is_file() and find_mask(path) is not None for path in donors)


def example(root):
    """Hazelnut example with three editable brush layers."""
    base = root / "examples" / "studio" / "hazelnut"
    layers = []
    for file, radius, points in _HAZELNUT:
        path = base / "bad" / file
        layer = Layer(PALETTE[len(layers)], Reference.load(path, path.with_name(path.stem + "_mask.png")))
        layer.checkpoint()
        for i, pt in enumerate(points):
            layer.stroke(pt, radius, points[i-1] if i else None)
        layers.append(layer)
    return base / "good" / "000.png", layers


def pcb_example(root):
    """Four editable reference shapes on a circuit board."""
    base = root / "examples" / "studio" / "pcb4"
    layers = []
    for file, point, angle in _PCB:
        path = base / "bad" / file
        ref = Reference.load(path, path.with_name(path.stem + "_mask.png"))
        layer = Layer(PALETTE[len(layers)], ref, mode="shape", angle=angle)
        layer.checkpoint()
        layer.center = point
        layers.append(layer)
    return base / "good" / "0025.JPG", layers
