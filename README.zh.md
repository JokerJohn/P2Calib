<div align="center">

<h1>P²Calib: Utilizing Pattern Priors for LiDAR-Camera Extrinsic Calibration</h1>

<p><a href="https://github.com/JokerJohn"><b>Xiangcheng Hu</b></a></p>

<p><a href="README.md">English</a> | <a href="README.zh.md"><b>中文</b></a></p>

<img src="./README/hero.png" width="92%">

<a href="https://arxiv.org/abs/2609.07516"><img src="https://img.shields.io/badge/arXiv-P%C2%B2Calib-b31b1b" alt="arXiv"></a><a><img src="https://img.shields.io/badge/IEEE%20TII-Accepted-00629B" alt="IEEE TII"></a><a href="./README/p2calib_video.mp4"><img src="https://img.shields.io/badge/Video-Paper%20Video-blue" alt="Video"></a><a><img alt="PRs-Welcome" src="https://img.shields.io/badge/PRs-Welcome-white" /></a>[![GitHub Stars](https://img.shields.io/github/stars/JokerJohn/P2Calib.svg)](https://github.com/JokerJohn/P2Calib/stargazers)<a href="https://github.com/JokerJohn/P2Calib/network/members"><img alt="FORK" src="https://img.shields.io/github/forks/JokerJohn/P2Calib?color=white" /></a>[![GitHub Issues](https://img.shields.io/github/issues/JokerJohn/P2Calib.svg)](https://github.com/JokerJohn/P2Calib/issues)[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

</div>

## 简介

基于四孔标定板的 LiDAR-相机外参标定，其精度受限于 LiDAR 端的孔心提取：稀疏的角度覆盖和混合像素会使孔心估计产生偏差。

**核心思想。** 标定板的 CAD 模型已给出孔半径和孔位布局。**P²Calib** 将二者作为图案先验，使孔心提取的未知量由 12 个减少到 4 个。

- **图案先验。** 半径先验将每个孔固定为设计尺寸，消除孔拟合退化；布局先验保证四个孔心的全局一致性。
- **约束分析。** 随着可测圆弧变短，半径先验将条件数的恶化速率由四次阶降低为二次阶。
- **交互式工具。** 两种先验均集成在开源标定工具中。

| <img src="./README/teaser.png"> | <img src="./README/setup.png"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

## 动态

- **2026/12/25**：P²Calib 被 *IEEE Transactions on Industrial Informatics*（TII）录用，代码、标定工具和标定板仿真器已开源。
- **2026/11/16**：收到 TII 小修（Minor Revision）意见。
- **2026/10/13**：向 TII 提交初始版本。
- **2026/09/07**：创建仓库。

## 视频

<div align="center">

<a href="./README/p2calib_video.mp4"><img src="./README/gif_problem.gif" width="92%"></a>

</div>

点击图片播放完整论文视频（89 秒，含英文配音）。

## 方法

<div align="center">

<img src="./README/pipeline.png">

</div>

**半径先验。** 利用强度剔除混合像素，在 24 个方位扇区内对孔边缘采样，并以 CAD 半径 $r$ 和一个共享偏差 $\delta$ 估计每个孔心：

<div align="center">

$$
e_{ik} = d_{ik} - (r - \delta)
$$

</div>

**布局先验。** 用一个刚性 CAD 矩形拟合四个孔心；当所有孔均通过覆盖检验且最大位移不超过 35 mm 时，将孔心投影到该矩形上：

<div align="center">

$$
(\theta^\star, \mathbf{t}^\star, \sigma^\star) = \arg\min_{\theta,\, \mathbf{t},\, \sigma} \sum_{k=1}^{4} \left\lVert \hat{\mathbf{c}}_k - \mathbf{R}(\theta)\,\mathbf{c}^{\mathcal{B}}_{\sigma(k)} - \mathbf{t} \right\rVert^2
$$

</div>

| <img src="./README/gif_radius.gif"> | <img src="./README/gif_layout.gif"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

**约束分析。** 边界测量保持不变，而未知量数目减少：

<div align="center">

$$
\underbrace{4 \times 3}_{12} \ \xrightarrow{\text{radius prior}}\ \underbrace{4 \times 2 + 1}_{9} \ \xrightarrow{\text{layout prior}}\ \underbrace{3 + 1}_{4}
$$

</div>

<div align="center">

<img src="./README/analysis.png">

</div>

## 实验结果

**仿真。** P²Calib 在所有距离组中均取得最小的孔心误差；在单帧数据上，相比 FAST-Calib，旋转和平移误差分别降低 72% 和 79%。

<div align="center">

<img src="./README/simulation.png">

</div>

| <img src="./README/tab_simulation.png"> | <img src="./README/tab_extrinsic.png"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

**真实数据。** 在 FS-B 和 FS-C 上，P²Calib 将 FAST-Calib 的联合残差分别降低 90% 和 82%。在 FS-B 上，由某一天数据求得的外参，在另一天数据上的重投影误差不超过 3.5 px。

<div align="center">

<img src="./README/gif_real.gif" width="92%">

</div>

| <img src="./README/tab_real.png"> | <img src="./README/projection.png"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

**其他类型激光雷达。** P²Calib 也可扩展至扫描式激光雷达，下图为 FAST-Calib 提供的 Livox Avia 与 Mid-360 场景，定量结果见 [arXiv 版本（v2）](https://arxiv.org/abs/2609.07516v2)。

<div align="center">

<img src="./README/gif_other.gif" width="92%">

</div>

## 快速开始

P²Calib 使用 Python 3.10 实现，依赖 Open3D 0.19、OpenCV 和 PySide6，在 Ubuntu 上测试。

```bash
git clone https://github.com/JokerJohn/P2Calib.git
cd P2Calib
scripts/setup_p2calib_env.sh          # conda environment "p2calib"
conda activate p2calib
python scripts/run_detection.py data/synthetic_demo --solve
scripts/run_p2calib_gui.sh            # interactive calibration tool
```

<div align="center">

<a href="./README/p2calib_gui.mp4"><img src="./README/p2calib_gui.gif" width="92%"></a>

</div>

- [教程](./docs/TUTORIAL.md)：安装、数据格式、交互式工具、命令行检测和仿真器。

## 待办

- [x] 发布标定工具和四孔板仿真器
- [ ] 发布 FS-B 和 FS-C 数据集

## 引用

```bibtex
@article{hu2026p2calib,
  title         = {P$^2$Calib: Utilizing Pattern Priors for LiDAR-Camera Extrinsic Calibration},
  author        = {Hu, Xiangcheng},
  journal       = {IEEE Transactions on Industrial Informatics},
  note          = {Accepted},
  eprint        = {2609.07516},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  year          = {2026}
}
```

相关工作：[VeriCalib](https://github.com/JokerJohn/VeriCalib) 和 [IntrinsicCalib](https://github.com/JokerJohn/IntrinsicCalib)。

## 致谢

感谢深圳阜时科技有限公司（Shenzhen Fortsense Technology Co., Ltd.）提供实验设备和数据，感谢自变量机器人（X Square Robot）的 Shiyang Chen 的有益讨论。标定板和基线方法参考了 [FAST-Calib](https://github.com/hku-mars/FAST-Calib)、[velo2cam_calibration](https://github.com/beltransen/velo2cam_calibration) 和 [multi_sensor_calibration](https://github.com/tudelft-iv/multi_sensor_calibration)。

## 许可证

P²Calib 采用 [MIT 许可证](./LICENSE)，另见 [NOTICE](./NOTICE)。

## 贡献者

<a href="https://github.com/JokerJohn/P2Calib/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=JokerJohn/P2Calib" />
</a>
