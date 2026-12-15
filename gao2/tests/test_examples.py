"""Exercise both editable example scenes in a source checkout."""
from pathlib import Path
import unittest

import numpy as np

from gao2 import core, editor


class ExampleTest(unittest.TestCase):
    def test_examples(self):
        root = Path(__file__).resolve().parents[2]
        if not (root / "examples" / "studio").is_dir():
            self.skipTest("Example assets are absent from this checkout")
        for pcb, count, loader in [(False, 3, editor.example), (True, 4, editor.pcb_example)]:
            with self.subTest(name=loader.__name__):
                self.assertTrue(editor.example_available(root, pcb))
                path, layers = loader(root)
                self.assertEqual(len(layers), count)
                obj = editor.find_mask(path)
                normal = core.load_rgb(path)
                plan, exports = editor.prepare(normal, core.load_mask(obj) if obj else None, layers)
                result = core.paste_only(plan)
                areas = [int(row["paste_mask"].sum()) for row in exports]
                self.assertGreater(min(areas), 0)
                self.assertEqual(np.count_nonzero(result["mask"]), sum(areas))
                self.assertTrue(np.any(result["image"] != normal))
