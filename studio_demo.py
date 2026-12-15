"""Reproduce the two README rows with the same layer plans as the desktop editor."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from gao2 import core, editor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refine", action="store_true", help="also run local diffusion")
    parser.add_argument("--out", type=Path, default=Path("gao2_out/examples"))
    args = parser.parse_args()
    generator = core.Gao2Generator() if args.refine else None
    root = Path(__file__).resolve().parent
    for name, scene, prompt in (
        ("hazelnut", editor.example, "a photo of a hazelnut with a hole, a cut and a print"),
        ("pcb4", editor.pcb_example, "a photo of a printed circuit board with defects"),
    ):
        path, layers = scene(root)
        normal = core.load_rgb(path)
        foreground = core.load_mask(editor.find_mask(path))
        plan, records = editor.prepare(normal, foreground, layers)
        paste = core.paste_only(plan)
        mask = paste["mask"] > 0
        areas = [int(np.count_nonzero(r["paste_mask"])) for r in records]
        if not all(areas) or sum(areas) != int(mask.sum()):
            raise ValueError("Missing or overlapping layer masks")
        if np.any(mask & (foreground == 0)):
            raise ValueError("Example placement extends outside the object mask")
        images = {"input": normal, "paste": paste["image"], "mask": paste["mask"]}
        if args.refine:
            result = generator.generate(plan, prompt=prompt, seed=1, steps=50,
                                        strength=0.4, anchor=0.5, zoom=1)
            np.testing.assert_array_equal(result["mask"], paste["mask"])
            outside = plan["edit_mask"] == 0
            np.testing.assert_array_equal(result["image"][outside], normal[outside])
            images["refined"] = result["image"]
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        for key, pixels in images.items():
            Image.fromarray(pixels).save(folder / f"{key}.png")
        print(f"{name}: {len(areas)} layers, areas {areas}, union {mask.sum()} px -> {folder}")


if __name__ == "__main__":
    main()
