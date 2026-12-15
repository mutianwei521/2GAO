# 2GAO 缺陷合成工作台

[English](README.md) · [项目主页与演示视频](../README_CN.md) · [示例图像](../examples/studio)

在正常图上画出第一个缺陷，再添加新图层、换一张参考图，就能合成多种缺陷并同时导出各层掩膜。默认**重绘强度为 0**，CPU 可直接运行纯粘贴。配置好本地扩散模型后，调高强度即可在相同位置上做扩散细化。

## 首次启动

推荐使用带 Tk 的 **64 位 Python 3.11**。在仓库根目录打开 Windows PowerShell，依次运行以下命令。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r gao2/requirements.txt
.\gao2\run_app.bat
```

安装后可直接双击 [run_app.bat](run_app.bat)。脚本优先读取仓库根目录的 `.venv`，找不到时使用系统搜索路径中的 `python`。如果已经有带 Tk 的 Python 3.11 环境，也可在该环境中依次运行 `python -m pip install -r gao2/requirements.txt` 和 `python -m gao2.app`。工作台需要可显示窗口的桌面环境。

点击右上角的 **中文** 或 **EN** 即可切换语言，下次打开时会沿用上次的选择。选择**榛子示例 · 3 层**可修改笔刷形状，选择**电路板示例 · 4 层**可移动参考缺陷。先看**粘贴预览**和**掩膜**，再点击**生成图像**和**保存结果**。示例图和配套掩膜齐全时，欢迎页会显示对应按钮。

## 使用自己的图像

1. 打开**正常底图**。如需提供物体轮廓，将白色表示物体的 `part_mask.png` 放在 `part.jpg` 旁边。
2. 选择**本层参考缺陷**。在参考图 `cut.jpg` 旁边放置同名的 `cut_mask.png`，白色表示缺陷。缺少配套文件时，可在对话框中手动选择掩膜。图像和掩膜需要对齐。工作台将输入统一缩放到 **512 × 512**，掩膜中大于 127 的灰度值会被视为前景。对于非正方形图像，建议先将图像和掩膜按相同范围裁成正方形，避免变形。
3. 用**画笔**绘制目标区域，或用**参考形状**放置原有轮廓。滚轮缩放，中键拖动平移。要保持手绘位置，可在**位置调整**中选择**按绘制位置**并关闭吸附。启用位置校正或吸附后，请检查**掩膜**中的实际位置。
4. 完成本层后，点击**添加缺陷**（`Ctrl+N`）。新层沿用前一层的参考图，点击参考图即可更换缺陷类型。每一层都根据原始底图定位。若贴合后的缺陷区域重叠，界面会提示需要调整的两个图层。
5. 按 `Ctrl+Enter` 生成，按 `Ctrl+S` 保存。请在继续编辑或修改参数前保存需要的结果。按 `Ctrl+Z` 或 `Ctrl+Y` 可撤销或恢复当前层的绘制操作。

## 可选的扩散细化

扩散后端使用 Diffusers 目录格式的 Stable Diffusion 1.x **局部修复模型**。请自行获取来源可信且有权使用的权重。将 `GAO2_MODEL_DIR` 指向包含 `model_index.json`、`unet`、`vae`、`text_encoder`、`tokenizer` 和 `scheduler` 的目录。默认目录是仓库根目录下的 `models_plain/stable-diffusion-inpainting/`。工作台只从本地加载模型。

如果要使用特定 CUDA 版本，先安装与硬件匹配的 PyTorch 2.7.1。随后在同一个 PowerShell 窗口中运行以下命令，并将示例路径改成你的模型目录。

```powershell
.\.venv\Scripts\python.exe -m pip install -r gao2/requirements-diffusion.txt
$env:GAO2_MODEL_DIR = Join-Path $HOME "models\stable-diffusion-inpainting"
.\gao2\run_app.bat
```

可从**重绘强度 0.40、结构保持 0.50、扩散步数 50** 开始。重绘强度决定实际执行的去噪步数占比，结构保持控制在去噪前段保留参考缺陷结构的时长。多层缺陷会在同一次生成中联合细化。按住**按住看粘贴图**可对比原始粘贴结果。程序优先使用 CUDA，CPU 扩散速度较慢。本地研究后端面向工业图像，未启用扩散管线的内容检查器。

## 输出与自检

点击**输出目录**打开 `gao2_out/app/`。每次保存会生成一组带新时间戳的文件。

| 文件 | 内容 |
| --- | --- |
| `*_image.png` | 合成的 RGB 图像 |
| `*_mask.png` | 所有缺陷实际放置区域的并集 |
| `*_layer_01_mask.png` 等 | 每个图层的二值放置掩膜 |
| `*_info.json` | 底图和参考图路径、放置与生成参数 |

掩膜记录贴合后的缺陷位置。扩散可能改变边界附近的像素，训练前请对照检查图像和掩膜。对外分享 JSON 前请先检查其中的本地路径。

在仓库根目录运行 `.\gao2\run_app.bat --check` 或 `python -m unittest discover -s gao2/tests -v`。自检覆盖几何计算、两套示例、图层编辑、重叠检测和导出，无需下载模型。若 Tk 无法打开图形窗口，界面测试会自动跳过。
