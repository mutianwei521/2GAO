# Examples and recordings · 示例与演示素材

The [MIT licence](LICENSE) covers the project code. The following media have separate terms.
The datasets and their creators do not endorse this software.

| Source | Files and changes | Attribution and terms |
| --- | --- | --- |
| [MVTec Anomaly Detection Dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | `examples/studio/hazelnut` contains one normal image and three annotated references (hole, cut and print). Images and defect masks are arranged for the editor. The normal image has an additional foreground mask. | MVTec Software GmbH. Bergmann, P., Fauser, M., Sattlegger, D. & Steger, C. [MVTec AD — A comprehensive real-world dataset for unsupervised anomaly detection](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html). CVPR (2019). [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). |
| [Visual Anomaly (VisA) dataset](https://registry.opendata.aws/visa/) | `examples/studio/pcb4` contains one normal PCB and four annotated references. The files are grouped by defect for the editor and include a foreground mask for the board. | Amazon. Zou, Y., Jeong, J., Pemula, L., Zhang, D. & Dabeer, O. [SPot-the-Difference self-supervised pre-training for anomaly detection and segmentation](https://github.com/amazon-science/spot-diff). ECCV (2022). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |

- The 2GAO authors prepared the sample scenes, mask placements, software recordings and subtitles. The two scenes use the same input files as the demonstrations. The generated images in `media/results/` show resized inputs, transferred defects, optional model refinement and the union of the placement masks. Each row retains the terms of its source dataset.
- Recordings and animated previews combine editor footage with sample imagery and bilingual captions. The combined demonstrations are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Keep these credits with redistributed copies and mark any further changes. Commercial use of the MVTec AD examples and the combined demonstrations is excluded by this licence.
- The optional inpainting weights are **not bundled**. Obtain them from a source you are authorised to use. The model provider’s licence applies separately. For the original research figures, data mirrors and other third-party materials, follow the respective source terms.

## 中文

项目代码采用 [MIT 许可证](LICENSE)。数据和录屏另有授权条件，来源及作者见上表。

- 榛子示例来自 MVTec Software GmbH 的 MVTec AD，遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。电路板示例来自 Amazon 的 VisA，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 项目整理了缺陷参考图与掩膜，提供正常图的前景掩膜，设置了可编辑的图层位置。结果图展示缩放后的输入、粘贴、可选扩散细化及放置掩膜的并集，各行遵循对应数据集的许可。
- 录屏与动画包含公开数据集画面、图层编辑、合成结果和双语字幕，整体按 CC BY-NC-SA 4.0 分享。再分发请保留署名、许可与改动说明。榛子样例和包含该样例的演示素材不可商用。
- 软件不附带扩散权重。模型、原研究图件和其他第三方素材分别遵守对应来源的许可。
