"""CPU-only regression checks: python -m unittest gao2.tests.test_layers"""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from gao2 import core, geometry as G
from gao2.layers import OverlapError, combine_plans, save_result


class LayerTest(unittest.TestCase):
    def setUp(self):
        self.normal = np.full((96, 96, 3), 127, np.uint8)
        self.first = self.place(12, 16, (200, 10, 10))
        self.second = self.place(65, 48, (10, 200, 10))

    def place(self, x, y, color):
        ref = self.normal.copy()
        mask = np.zeros(ref.shape[:2], bool)
        mask[4:16, 4:16] = True
        ref[mask] = color
        return core.build_plan(self.normal, ref, mask, offset=(x - 4, y - 4))

    @staticmethod
    def snapshot(plans):
        return [dict(paste_mask=plan["paste_mask"], metadata=dict(
            reference=f"参考/{i}.jpg", info=plan["info"], center=np.array([2, 3])))
                for i, plan in enumerate(plans)]

    def test_single_matches_core(self):
        self.assertIs(combine_plans([self.first]), self.first)
        with self.assertRaises(ValueError):
            combine_plans([])
        with self.assertRaises(ValueError):
            combine_plans([self.first, dict(self.second, normal=self.normal + 1)])

    def test_joint_plan_matches_union_protocol(self):
        plans = [self.first, self.second, self.place(40, 24, (0, 20, 70)),
                 self.place(28, 68, (140, 120, 70))]
        before = [plan["composite"].copy() for plan in plans]
        merged = combine_plans(plans)
        actual = core.paste_only(merged)
        expected = self.normal.copy()
        for plan, pixels in zip(plans, before):
            np.testing.assert_array_equal(plan["composite"], pixels)
            changed = np.any(pixels != self.normal, axis=2)
            expected[changed] = pixels[changed]
        union = np.logical_or.reduce([plan["paste_mask"] for plan in plans])
        edit = G.dilate(union, 12)
        blurred = cv2.GaussianBlur(edit.astype(np.float32), (0, 0), 3.0)
        np.testing.assert_array_equal(actual["image"], expected)
        np.testing.assert_array_equal(actual["mask"], union.astype(np.uint8) * 255)
        np.testing.assert_array_equal(merged["edit_mask"], edit)
        np.testing.assert_array_equal(merged["blend"], np.clip((blurred - 0.5) * 2, 0, 1) * edit)
        self.assertEqual(merged["info"]["mode"], "multi")
        self.assertEqual(merged["info"]["paste_area"], 4 * 12 * 12)

    def test_neighbouring_edges_cannot_overpaint_masks(self):
        adjacent = self.place(24, 16, (10, 10, 200))
        plans = [self.first, adjacent]
        for order in (plans, plans[::-1]):
            merged = combine_plans(order)
            for plan in plans:
                m = plan["paste_mask"]
                np.testing.assert_array_equal(merged["composite"][m], plan["composite"][m])

    def test_reports_exact_pair_and_intersection(self):
        overlap = self.place(71, 51, (40, 40, 10))
        with self.assertRaises(OverlapError) as ctx:
            combine_plans([self.first, self.second, overlap])
        err = ctx.exception
        self.assertEqual((err.first, err.second, err.pixels), (2, 3, 6 * 9))

    def test_roundtrip_with_unicode_and_repeat_save(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "导出"
            for plans in ([self.first], [self.first, self.second]):
                plan = combine_plans(plans)
                result = dict(core.paste_only(plan), info=dict(plan["info"], seed=32))
                image_path = save_result(out, result, "底图.png", self.snapshot(plans))
                info_path = out / image_path.name.replace("_image.png", "_info.json")
                meta = json.loads(info_path.read_text(encoding="utf-8"))
                self.assertEqual((meta["normal"], meta["seed"]), ("底图.png", 32))
                self.assertEqual(meta["layer_count"], len(plans))
                if len(plans) == 1:
                    self.assertEqual(meta["reference"], "参考/0.jpg")
                with Image.open(image_path) as image:
                    np.testing.assert_array_equal(np.asarray(image), result["image"])
                with Image.open(out / meta["mask_file"]) as image:
                    np.testing.assert_array_equal(np.asarray(image), result["mask"])
                for i, record in enumerate(meta["layers"]):
                    self.assertEqual(record["index"], i + 1)
                    self.assertEqual(record["reference"], f"参考/{i}.jpg")
                    self.assertEqual(record["center"], [2, 3])
                    with Image.open(out / record["mask_file"]) as image:
                        np.testing.assert_array_equal(np.asarray(image) > 127, plans[i]["paste_mask"])
            self.assertEqual(len(list(out.glob("*_image.png"))), 2)

    def test_no_partial_or_mismatched_export(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            result = core.paste_only(self.first)
            layers = self.snapshot([self.first])
            with self.assertRaises(ValueError):
                save_result(out, core.paste_only(self.second), "base.png", layers)
            layers[0]["metadata"]["angle"] = float("nan")
            with self.assertRaises(ValueError):
                save_result(out, result, "base.png", layers)
            self.assertEqual(list(out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
