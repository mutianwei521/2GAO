# 2GAO Defect Studio

[简体中文](README_CN.md) · [Project and videos](../README.md) · [Example images](../examples/studio)

Place a reference defect on a clean image, add a different defect on another layer, then export the image and all masks together. **Strength = 0** runs on the CPU with no weights. Set a positive strength to refine the same placements with a local diffusion model.

## First run

Use **64-bit Python 3.11 with Tk**. Run these commands from the repository root in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r gao2/requirements.txt
.\gao2\run_app.bat
```

After setup, double-click [run_app.bat](run_app.bat). It prefers `.venv` at the repository root, then tries `python` on your PATH. In an existing Python 3.11 environment with Tk, run `python -m pip install -r gao2/requirements.txt` and `python -m gao2.app`. The desktop interface needs a graphical session.

Select **EN** or **中文** at the top right. The app remembers the language. Open **Hazelnut × 3** to edit brush strokes or **PCB × 4** to reposition reference shapes. Choose **Paste** and **Mask** to inspect placement, then **Generate** and **Save result**. The example buttons appear when the corresponding image and mask sets are present.

## Use your own images

1. Open a **Normal image**. For a foreground mask, put `part_mask.png` beside `part.jpg`, with the object in white.
2. Choose **Layer reference**. Put a binary mask such as `cut_mask.png` beside `cut.jpg`, with the defect in white. If the file is missing, a dialog lets you select a mask. Each image and its mask must be aligned. Studio resizes inputs to **512 × 512** and treats mask values above 127 as foreground. Crop rectangular inputs and masks together before loading to preserve proportions.
3. Use **Brush** to draw a target or **Stamp** to place the reference shape. Scroll to zoom and drag with the middle button to pan. **Position → As drawn** keeps your placement when snapping is off. Inspect **Mask** after adjusting position or snapping.
4. Choose **Add defect** (`Ctrl+N`) after placing the current layer. The new layer inherits the reference. Change it to add a different type. Each layer is fitted to the original image. Studio checks for overlap after fitting and identifies the two conflicting layers.
5. Generate with `Ctrl+Enter` and save with `Ctrl+S` before adjusting the layers or settings. `Ctrl+Z` and `Ctrl+Y` undo and redo edits within the selected layer.

## Optional diffusion refinement

The local backend uses a Stable Diffusion 1.x **inpainting** pipeline in Diffusers directory format. Obtain trusted, licensed weights separately. Set `GAO2_MODEL_DIR` to the folder containing `model_index.json`, `unet`, `vae`, `text_encoder`, `tokenizer` and `scheduler`. The default path is `models_plain/stable-diffusion-inpainting/` at the repository root. Studio loads weights locally.

Install the PyTorch 2.7.1 build for your hardware first if you need a specific CUDA build. Then run the following in the same PowerShell session, replacing the example path.

```powershell
.\.venv\Scripts\python.exe -m pip install -r gao2/requirements-diffusion.txt
$env:GAO2_MODEL_DIR = Join-Path $HOME "models\stable-diffusion-inpainting"
.\gao2\run_app.bat
```

Try **Strength 0.40**, **Structure 0.50** and **Steps 50**. Strength selects the fraction of the denoising schedule to run. Structure controls how long the reference anchors the defect. For multiple layers the model refines the union in one pass. Hold **Hold for paste** to compare. CUDA is used when available. CPU refinement can be slow. The local research backend runs without the pipeline's content checker and is intended for industrial imagery.

## Outputs and checks

**Output folder** opens `gao2_out/app/`. Each save uses a new timestamp.

| File | Contents |
| --- | --- |
| `*_image.png` | Synthesized RGB image |
| `*_mask.png` | Union of all placed defect masks |
| `*_layer_01_mask.png`, … | Binary placement mask per layer |
| `*_info.json` | Reference paths, image paths, placement and generation settings |

The masks describe the fitted placements. Diffusion can change pixels near their boundaries. Check the image and mask together before training. Review the JSON for local paths before sharing.

Run `.\gao2\run_app.bat --check` or `python -m unittest discover -s gao2/tests -v`. The tests exercise geometry, example scenes, layer edits, collisions and export without downloading a model. GUI tests skip when Tk cannot open a display.
