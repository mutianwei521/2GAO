<div align="center">

**English** · [简体中文](README_CN.md)

# 2GAO

### Two-shot Generation with Attention-guided Optimization

**Tianwei Mu** · Guangzhou Institute of Industrial Intelligence

[**Windows x64**](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Windows-x64.zip) · [**Studio source**](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Source.zip) · [**User guide**](gao2/README.md) · [**Research code**](docs/RESEARCH.md) · [**v0.01 release**](https://github.com/mutianwei521/2GAO/releases/tag/v0.01)

</div>

Start with a clean part and one annotated defect. Draw where the defect should appear or place its original shape. Add a different reference on each new layer. **2GAO Defect Studio** exports the synthetic image, a mask for every layer and their union.

## 🔥 News
- **[2026-12-15]** The [v0.01 release](https://github.com/mutianwei521/2GAO/releases/tag/v0.01) includes versioned Windows and source packages with SHA-256 checksums.
- **[2026-12-15]** [2GAO Defect Studio](https://github.com/mutianwei521/2GAO/releases/tag/studio-2026.12.15) is available with a bilingual editor, editable three- and four-defect examples, and [English](https://github.com/mutianwei521/2GAO/releases/download/studio-2026.12.15/demo-en.mp4) and [Chinese](https://github.com/mutianwei521/2GAO/releases/download/studio-2026.12.15/demo-zh.mp4) walkthroughs.
- **[2026-02-09]** A complete and reproducible program is now uploaded, containing core, batch process, ablation study.
- **[2025-08-21]**  2-gao core code is released and results.

## Watch the workflow

[![Full English interface demo with bilingual captions. The operator draws three defects on a hazelnut, compares the result with the paste, then places four defects on a circuit board.](media/full-en.webp)](https://github.com/mutianwei521/2GAO/releases/download/v0.01/demo-en.mp4)

**1 min 55 s** · The full recording loops above. Select the image for the 1080p MP4. Both recordings are silent with English and Chinese captions.

| Interface | Full video | Subtitle file |
| :-- | :-- | :-- |
| English | [Download MP4](https://github.com/mutianwei521/2GAO/releases/download/v0.01/demo-en.mp4) | [English + 中文](media/demo-en.srt) |
| 中文 | [下载 MP4](https://github.com/mutianwei521/2GAO/releases/download/v0.01/demo-zh.mp4) | [中文 + English](media/demo-zh.srt) |

**00:12** Draw a hole · **00:20** Add a cut and a print · **00:47** Inspect and refine · **01:07** Compare and export · **01:27** Place four PCB defects

## Try it on a real image

| Package | Start here | What runs |
| :-- | :-- | :-- |
| [Windows x64 portable](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Windows-x64.zip) | Extract the entire folder and open `2GAO-Studio.exe`. | Offline editing, direct paste and export. No Python installation or GPU required. |
| [Studio source](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Source.zip) | Use Python 3.11 with Tk. See the [setup guide](gao2/README.md). | All editing functions plus optional diffusion refinement using local model weights. |

1. Select **EN** and open **Hazelnut × 3** or **PCB × 4**. Both packages include the [sample images and masks](examples/studio).
2. Edit a layer, or press **Ctrl+N** and choose another reference. Use **Paste** and **Mask** to check the fitted regions. Resolve any overlaps before generating.
3. Select **Generate** and **Save result**. With the source version, set **Strength** to **0** for direct paste or **0.40** to reproduce the refinement step shown in the video. [Model setup](gao2/README.md) is required for that step.

<details>
<summary><strong>Run the source and check both examples</strong></summary>

From the extracted source folder or repository root, in a clean Python 3.11 environment with Tk, run

```bash
python -m pip install -r gao2/requirements.txt
python -m unittest discover -s gao2/tests -v
python studio_demo.py
python -m gao2.app
```

On Windows, [run_app.bat](run_app.bat) launches the editor after setup. The small source download includes both examples and avoids downloading the historical experiment archive.

</details>

## What changes when the same placements are refined?

| Example | Clean image | Direct paste | Diffusion refinement | Placement mask |
| :-- | :--: | :--: | :--: | :--: |
| **Hazelnut**<br>3 brush layers | ![Clean hazelnut](media/results/hazelnut/input.png) | ![Pasted hole, cut and print](media/results/hazelnut/paste.png) | ![Jointly refined hazelnut](media/results/hazelnut/refined.png) | ![Union of three regions](media/results/hazelnut/mask.png) |
| **PCB**<br>4 reference shapes | ![Clean circuit board](media/results/pcb4/input.png) | ![Four pasted defects](media/results/pcb4/paste.png) | ![Jointly refined PCB](media/results/pcb4/refined.png) | ![Union of four regions](media/results/pcb4/mask.png) |

Each pair starts from one placement plan. The white pixels mark the transferred regions, which cover **9,563 pixels** on the hazelnut and **6,307 pixels** on the PCB at 512 × 512. Refinement can also change the narrow margin around each region. The placement masks alone cannot establish that a detector will improve on real defects.

[Reproduce these rows](studio_demo.py) with `python studio_demo.py --refine` after configuring the local inpainting model. The script fixes the seed at 1, uses strength 0.40 and anchor 0.50 on a 50-step schedule, and checks mask equality and unchanged pixels outside the editing region.

## Research

**[2-GAO: Spatial-Semantic Consistent Industrial Defect Synthesis via Training-Free Latent Optimization](https://drive.google.com/file/d/1oZm9E2qCikHOpMeODedFsH2RQZxJ4bw8/view?usp=drive_link)** · Original manuscript on Google Drive, access may be required.

![Original 2-GAO architecture with image encoding, geometry alignment, attention-guided reverse diffusion and decoding](paper/2gao_03.png)

The [original experiments](main_contrastive.py) study how reference alignment and attention guidance affect defect transfer. In [Studio](gao2/core.py), a reference and its mask move together. The editor combines all layers on the clean image before optional local inpainting. The attention-guided latent update is a separate research option and is off in the desktop examples.

| Resource | Entry points |
| :-- | :-- |
| Research workflow | [Installation and batch generation](docs/RESEARCH.md) · [Parameters](PARAMETERS.md) · [Custom data](CUSTOM_DATASET.md) |
| Experiments | [Ablations](run_ablation.py) · [Evaluation scripts](test) · [Archived results](outputsResults) · [Result archive on Drive](https://drive.google.com/file/d/1FEvOEMTT9A-Ykt7jTK17nSAblMLfGHZa/view) |
| Qualitative results | [MVTec AD 1](paper/mvtec_qual_group1_1defect.png) · [2](paper/mvtec_qual_group2_1defect.png) · [3](paper/mvtec_qual_group3_1defect.png) · [4](paper/mvtec_qual_group4_1defect.png) |
| Dataset sources | [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [VisA](https://registry.opendata.aws/visa/) |
| Original Drive folders and archives, access may be required | [MVTec AD](https://drive.google.com/file/d/1BZzy7apJ91cr33-_KG01_Qh-jAeN_zVg/view?usp=drive_link) · [VisA](https://drive.google.com/file/d/1jaKbzgfHThh7AGqfYQvdphyZfxERbHmq/view?usp=drive_link) · [Concrete cracks](https://drive.google.com/file/d/1ysoPO7OU6GQm2tVTrXvRP0BKX236Aype/view?usp=drive_link) |

## Acknowledgements and licences

The name **2-GAO** honours Dr. Enyang Gao, General Manager of Deep-Sea 3D Vision Co., Ltd. We thank him for his mentorship and continued support of this research. [Portrait of Dr. Gao](paper/7d36d1c9cd551d9554675c3f3528f0c6.jpg)

[Project code · MIT](LICENSE) · [Data and media credits](DATA_LICENSES.md). MVTec AD examples and combined demo recordings are shared under CC BY-NC-SA 4.0. VisA examples are shared under CC BY 4.0. Model weights are distributed separately by their providers.
