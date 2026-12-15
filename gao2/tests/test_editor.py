"""Regression tests for the production editor. Runs without model weights or a GPU."""
import json
from pathlib import Path
import tempfile
import time
import tkinter as tk
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from gao2 import core
from gao2.app import App
from gao2.editor import Reference, S


class EditorTest(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(str(e))
        self.root.geometry("+3000+3000")
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)
        self.errors = []
        self.root.report_callback_exception = lambda *err: self.errors.append(err)
        self.app = App(self.root, preferences=self.path / "language", output=self.path / "out")
        self.root.geometry("1040x650+3000+3000")
        self.root.update()
        self.app.load_normal(self.input_image("正常", 115))
        self.red = self.donor("red", (220, 55, 40))
        self.blue = self.donor("blue", (10, 75, 210))
        self.app.set_reference(self.red)
        self.root.update()

    def tearDown(self):
        self.root.destroy()
        self.tmp.cleanup()
        self.assertFalse(self.errors, self.errors)

    def input_image(self, name, color):
        img = np.empty((S, S, 3), np.uint8)
        img[:] = color
        path = self.path / f"{name}.png"
        Image.fromarray(img).save(path)
        return path

    def donor(self, name, color):
        path = self.input_image(name, color)
        mask = self.path / f"{name}_mask.png"
        pixels = np.zeros((S, S), np.uint8)
        pixels[242:271, 242:271] = 255
        Image.fromarray(pixels).save(mask)
        return Reference.load(path, mask)

    def point(self, x, y, button=1):
        c = self.app.canvas
        left, top, side = c.bbox_xy
        coords = dict(x=left+round((x+.5)*side/S), y=top+round((y+.5)*side/S))
        c.event_generate(f"<ButtonPress-{button}>", **coords)
        c.event_generate(f"<ButtonRelease-{button}>", **coords)
        self.root.update()

    def generate(self):
        a = self.app
        a.sliders["strength"].set(0, True)
        a.go.invoke()
        self.assertTrue(a.busy)
        a.add_layer()
        a.set_reference(self.red)
        end = time.monotonic()+4
        while a.busy and time.monotonic() < end:
            self.root.update()
            time.sleep(.01)
        self.assertFalse(a.busy)
        self.assertEqual(a.view, "result")

    def test_offline_default(self):
        self.assertEqual(self.app.sliders["strength"].value, 0)
        self.point(110, 120)
        with patch("gao2.core.Gao2Generator", side_effect=AssertionError("model used in paste mode")):
            self.generate()
        self.assertIsNone(self.app.gen)

    def test_incremental_edit_preview_save(self):
        a = self.app
        self.point(110, 120)
        first = a.active.region.copy()
        a.set_param("color_match", False)
        self.generate()
        expected = a.result["image"].copy()
        a.add_btn.invoke()
        self.assertIsNone(a.result)
        self.assertIsNone(a.save())
        self.assertIs(a.active.ref, self.red)
        self.assertFalse(a.active.placed)
        a.set_reference(self.blue)
        a.tools["shape"].invoke()
        a.sliders["angle"].set(45, True)
        self.point(360, 310)
        a.prompt.set("two flaws in a disc")
        a.switch_language("en")
        a.select(0)
        self.assertIs(a.active.ref, self.red)
        self.assertEqual(a.boxes["color_match"].current(), 2)
        np.testing.assert_array_equal(a.active.region, first)
        a.switch_language("zh")
        a.select(1)
        self.assertEqual(a.active.angle, 45)
        self.assertEqual(a.prompt.get(), "two flaws in a disc")
        a.views["mask"].invoke()
        self.assertEqual(a.view, "mask")
        a.show("paste")
        self.generate()
        self.assertEqual(len(a.layers), 2)
        self.assertIs(a.active.ref, self.blue)
        a.select(0)
        self.assertEqual(a.view, "result")
        self.assertEqual(len(a.exports), 2)
        self.assertEqual(a.result["info"]["zoom"], 1)
        m1, m2 = [l["paste_mask"] for l in a.exports]
        self.assertTrue(m1[120,110] and m2[310,360])
        np.testing.assert_array_equal(a.result["image"][m1], expected[m1])
        a.sliders["strength"].set(0, True)
        path = a.save()
        self.assertTrue(path.exists())
        meta = json.loads(next(path.parent.glob("*_info.json")).read_text(encoding="utf-8"))
        self.assertEqual([m["reference"] for m in meta["layers"]], [str(self.red.path), str(self.blue.path)])
        np.testing.assert_array_equal(core.load_mask(path.parent / meta["mask_file"]), m1 | m2)
        a.seed.set("55")
        self.assertIsNone(a.result)
        self.assertFalse(a.save_btn.enabled)

    def test_zoom_stroke_history_and_delete(self):
        a = self.app
        a.canvas.magnify(2)
        self.point(175, 190)
        self.assertTrue(a.active.region[190, 175])
        self.assertEqual(a.active.region.sum(), 613)
        a.history()
        self.assertFalse(a.active.placed)
        self.point(210, 190, 3)
        a.history(True)
        self.assertTrue(a.active.placed)
        a.add_layer()
        self.point(277, 300)
        a.clear_region()
        self.assertFalse(a.active.placed)
        self.assertTrue(a.layers[0].placed)
        a.history()
        self.assertTrue(a.active.placed)
        a.set_tool("shape")
        with patch("gao2.app.messagebox.askyesno", return_value=False) as ask:
            a.remove_layer(1)
            ask.assert_called_once()
        self.assertEqual(len(a.layers), 2)
        with patch("gao2.app.messagebox.askyesno", return_value=True):
            a.remove_layer(1)
        self.assertEqual(len(a.layers), 1)
        self.assertTrue(a.active.region[190, 175])

    def test_empty_and_intersecting_layers_block_generation(self):
        a = self.app
        self.point(250, 240)
        a.add_layer()
        a.add_layer()
        self.assertEqual(len(a.layers), 2)
        with patch("gao2.app.messagebox.showwarning") as warn:
            a.generate()
            self.assertIn("02", warn.call_args.args[1])
            self.point(250, 240)
            a.generate()
            self.assertIn("01", warn.call_args.args[1])
            self.assertIn("02", warn.call_args.args[1])
            self.assertIsNone(a.plan)
            self.assertIsNone(a.result)
            self.assertIsNone(a.gen)
            self.assertFalse(a.busy)


if __name__ == "__main__":
    unittest.main()
