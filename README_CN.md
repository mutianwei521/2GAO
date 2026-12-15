<div align="center">

[English](README.md) · **简体中文**

# 2GAO

### 双样本注意力引导优化生成 · Two-shot Generation with Attention-guided Optimization

**牟天蔚** · 广州工业智能研究院

[**Windows 免安装版**](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Windows-x64.zip) · [**软件源码**](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Source.zip) · [**使用手册**](gao2/README_CN.md) · [**研究代码**](docs/RESEARCH_CN.md) · [**v0.01 发布说明**](https://github.com/mutianwei521/2GAO/releases/tag/v0.01)

</div>

给定一张正常底图和一处带掩膜的参考缺陷，用户可以手绘缺陷形状，也可以直接放置参考图中的轮廓。每增加一层，就能换一种缺陷。**2GAO 缺陷合成工作台**可同时导出合成图、每层的掩膜和合并掩膜。

## 🔥 News · 项目动态
- **[2026-12-15]** 发布 [v0.01 正式版](https://github.com/mutianwei521/2GAO/releases/tag/v0.01)，提供带版本号的 Windows 免安装包、源码包与 SHA-256 校验文件。
- **[2026-12-15]** 发布 [2GAO 缺陷合成工作台](https://github.com/mutianwei521/2GAO/releases/tag/studio-2026.12.15)，支持中英文切换，提供三层和四层可编辑示例，以及[中文界面](https://github.com/mutianwei521/2GAO/releases/download/studio-2026.12.15/demo-zh.mp4)与[英文界面](https://github.com/mutianwei521/2GAO/releases/download/studio-2026.12.15/demo-en.mp4)两版演示。
- **[2026-02-09]** 上传完整复现程序，包括核心代码、批量处理和消融实验。
- **[2025-08-21]** 发布 2-GAO 核心代码和实验结果。

## 操作演示

[![中文界面完整演示，带中英双语字幕。从榛子上手绘三种缺陷、对比粘贴与细化结果，到在电路板上放置四种缺陷。](media/full-zh.webp)](https://github.com/mutianwei521/2GAO/releases/download/v0.01/demo-zh.mp4)

**全长 1 分 55 秒** · 上方为原速循环演示，点击画面可下载 1080p MP4。两版视频均为无声录屏，画面内含中英文双字幕。

| 软件界面 | 完整视频 | 独立字幕 |
| :-- | :-- | :-- |
| 中文 | [下载 MP4](https://github.com/mutianwei521/2GAO/releases/download/v0.01/demo-zh.mp4) | [中文 + English](media/demo-zh.srt) |
| English | [Download MP4](https://github.com/mutianwei521/2GAO/releases/download/v0.01/demo-en.mp4) | [English + 中文](media/demo-en.srt) |

**00:12** 手绘孔洞 · **00:20** 逐层添加切痕和印痕 · **00:47** 预览与细化 · **01:07** 对比与保存 · **01:27** 电路板四层放置

## 试做一张多缺陷图

| 下载 | 如何启动 | 可用功能 |
| :-- | :-- | :-- |
| [Windows x64 免安装版](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Windows-x64.zip) | 完整解压，双击 `2GAO-Studio.exe`。 | 可离线编辑、纯粘贴和导出，无需安装 Python 或使用显卡。 |
| [工作台源码版](https://github.com/mutianwei521/2GAO/releases/download/v0.01/2GAO-Studio-v0.01-Source.zip) | 使用带 Tk 的 Python 3.11，详见[安装说明](gao2/README_CN.md)。 | 包含全部编辑功能，另可加载本地模型进行扩散细化。 |

1. 选择 **中文**，打开 **榛子示例 · 3 层** 或 **电路板示例 · 4 层**。两个版本均附带[示例图像和掩膜](examples/studio)。
2. 修改已有图层，或按 **Ctrl+N** 添加一层并更换参考缺陷。切换 **粘贴预览** 和 **掩膜** 核对位置。如有重叠，请先调整图层。
3. 点击 **生成图像**，再点击 **保存结果**。源码版的 **重绘强度** 设为 **0** 时只做粘贴。[配置本地模型](gao2/README_CN.md)后，设为 **0.40** 即可体验视频中的扩散细化。

<details>
<summary><strong>从源码启动并检查两套示例</strong></summary>

在带 Tk 的独立 Python 3.11 环境中，进入解压后的源码目录或仓库根目录，依次运行下列命令。

```bash
python -m pip install -r gao2/requirements.txt
python -m unittest discover -s gao2/tests -v
python studio_demo.py
python -m gao2.app
```

Windows 安装依赖后也可直接双击 [run_app.bat](run_app.bat)。工作台源码包已包含两套示例，使用软件无需下载历史实验归档。

</details>

## 固定缺陷位置后，扩散细化改变了什么？

| 示例 | 正常底图 | 纯粘贴 | 扩散细化 | 放置掩膜 |
| :-- | :--: | :--: | :--: | :--: |
| **榛子**<br>手绘 3 层 | ![正常榛子](media/results/hazelnut/input.png) | ![粘贴孔洞、切痕与印痕](media/results/hazelnut/paste.png) | ![三层联合细化](media/results/hazelnut/refined.png) | ![三层掩膜并集](media/results/hazelnut/mask.png) |
| **电路板**<br>参考形状 4 层 | ![正常电路板](media/results/pcb4/input.png) | ![粘贴四种缺陷](media/results/pcb4/paste.png) | ![电路板四层联合细化](media/results/pcb4/refined.png) | ![四层掩膜并集](media/results/pcb4/mask.png) |

每一行的粘贴和细化共用同一套放置方案。在 512 × 512 画布上，白色区域对应实际贴入的掩膜，榛子共 **9,563 像素**，电路板共 **6,307 像素**。扩散细化还可能调整边缘附近的纹理。仅凭这两组图无法判断真实缺陷检测性能是否提高。

配置本地修复模型后，运行 `python studio_demo.py --refine` 即可[复现这两组对照](studio_demo.py)。脚本固定随机种子为 1，重绘强度为 0.40，结构保持比例为 0.50，采用 50 步调度，同时检查两种输出的掩膜是否一致，以及允许重绘区域外的像素是否保持不变。

## 研究方法与实验

**[2-GAO: Spatial-Semantic Consistent Industrial Defect Synthesis via Training-Free Latent Optimization](https://drive.google.com/file/d/1oZm9E2qCikHOpMeODedFsH2RQZxJ4bw8/view?usp=drive_link)** · 原稿保存在 Google Drive，访问可能需要权限。

![原版 2-GAO 网络结构，含图像编码、几何对齐、注意力引导反向扩散与解码](paper/2gao_03.png)

[原版实验](main_contrastive.py)研究参考缺陷对齐与注意力引导如何影响缺陷迁移。[工作台](gao2/core.py)让缺陷纹理与掩膜同步变换，在同一张正常底图上合并各层，再按需做局部扩散修复。研究代码另提供注意力引导的潜变量更新选项，桌面示例默认关闭这一选项。

| 资源 | 入口 |
| :-- | :-- |
| 复现实验 | [安装和批量生成](docs/RESEARCH_CN.md) · [参数说明](PARAMETERS_CN.md) · [自定义数据集](CUSTOM_DATASET_CN.md) |
| 运行与评估 | [消融实验](run_ablation.py) · [评估脚本](test) · [仓库结果](outputsResults) · [Google Drive 结果压缩包](https://drive.google.com/file/d/1FEvOEMTT9A-Ykt7jTK17nSAblMLfGHZa/view) |
| 原研究生成图 | [MVTec AD 第 1 组](paper/mvtec_qual_group1_1defect.png) · [第 2 组](paper/mvtec_qual_group2_1defect.png) · [第 3 组](paper/mvtec_qual_group3_1defect.png) · [第 4 组](paper/mvtec_qual_group4_1defect.png) |
| 公开数据来源 | [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) · [VisA](https://registry.opendata.aws/visa/) |
| 原 Google Drive 数据链接，访问可能需要权限 | [MVTec AD](https://drive.google.com/file/d/1BZzy7apJ91cr33-_KG01_Qh-jAeN_zVg/view?usp=drive_link) · [VisA](https://drive.google.com/file/d/1jaKbzgfHThh7AGqfYQvdphyZfxERbHmq/view?usp=drive_link) · [混凝土裂缝](https://drive.google.com/file/d/1ysoPO7OU6GQm2tVTrXvRP0BKX236Aype/view?usp=drive_link) |

## 致谢与许可

**2-GAO** 这一名称寄托了我们对深海三维视觉有限公司总经理高恩阳博士的敬意。感谢高博士对本研究的悉心指导和长期支持。[高恩阳博士肖像](paper/7d36d1c9cd551d9554675c3f3528f0c6.jpg)

[项目代码 · MIT](LICENSE) · [数据与演示素材署名](DATA_LICENSES.md)。MVTec AD 示例及包含这些图像的演示录屏遵循 CC BY-NC-SA 4.0，VisA 示例遵循 CC BY 4.0。扩散权重需按模型提供方的许可另行获取。
