<div align="center">

<h1>P²Calib: Utilizing Pattern Priors for LiDAR-Camera Extrinsic Calibration</h1>

<p><a href="https://github.com/JokerJohn"><b>Xiangcheng Hu</b></a></p>

<p><a href="README.md"><b>English</b></a> | <a href="README.zh.md">中文</a></p>

<img src="./README/hero.png" width="92%">

<a href="https://arxiv.org/abs/2609.07516"><img src="https://img.shields.io/badge/arXiv-P%C2%B2Calib-b31b1b" alt="arXiv"></a><a><img src="https://img.shields.io/badge/IEEE%20TII-Accepted-00629B" alt="IEEE TII"></a><a href="./README/p2calib_video.mp4"><img src="https://img.shields.io/badge/Video-Paper%20Video-blue" alt="Video"></a><a><img alt="PRs-Welcome" src="https://img.shields.io/badge/PRs-Welcome-white" /></a>[![GitHub Stars](https://img.shields.io/github/stars/JokerJohn/P2Calib.svg)](https://github.com/JokerJohn/P2Calib/stargazers)<a href="https://github.com/JokerJohn/P2Calib/network/members"><img alt="FORK" src="https://img.shields.io/github/forks/JokerJohn/P2Calib?color=white" /></a>[![GitHub Issues](https://img.shields.io/github/issues/JokerJohn/P2Calib.svg)](https://github.com/JokerJohn/P2Calib/issues)[![License](https://img.shields.io/badge/license-MIT-blue.svg)](./LICENSE)

</div>

## Introduction

The accuracy of LiDAR-camera calibration with a four-hole board is limited by hole-center extraction in the LiDAR part, where sparse angular coverage and mixed-pixel measurements bias the estimated centers.

**Key insight.** The CAD model of the board already specifies the hole radius and the hole layout. **P²Calib** uses both as pattern priors, which reduce the unknowns of hole-center extraction from twelve to four.

- **Pattern priors.** The radius prior fixes each hole to its designed size and removes the hole fitting degeneracy; the layout prior enforces the global consistency of the four centers.
- **Constraint analysis.** The radius prior reduces the rate of conditioning loss from quartic to quadratic order as the measured arc narrows.
- **Interactive tool.** Both priors are integrated into an open-source calibration tool.

| <img src="./README/teaser.png"> | <img src="./README/setup.png"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

## News

- **2026/12/25**: P²Calib is accepted by *IEEE Transactions on Industrial Informatics* (TII). The code, the calibration tool and the board simulator are released.
- **2026/11/16**: Minor revision decision received from TII.
- **2026/10/13**: Initial manuscript submitted to TII.
- **2026/09/07**: Repository created.

## Video

<div align="center">

<a href="./README/p2calib_video.mp4"><img src="./README/gif_problem.gif" width="92%"></a>

</div>

Click the image to play the full paper video (89 s, with narration).

## Method

<div align="center">

<img src="./README/pipeline.png">

</div>

**Radius prior.** Mixed pixels are removed by intensity, the rim is sampled in 24 azimuth sectors, and each center is estimated at the CAD radius $r$ with one shared bias $\delta$:

<div align="center">

$$
e_{ik} = d_{ik} - (r - \delta)
$$

</div>

**Layout prior.** One rigid CAD rectangle is fitted to the four centers. The centers are projected onto it when all holes pass the coverage test and the largest displacement is at most 35 mm:

<div align="center">

$$
(\theta^\star, \mathbf{t}^\star, \sigma^\star) = \arg\min_{\theta,\, \mathbf{t},\, \sigma} \sum_{k=1}^{4} \left\lVert \hat{\mathbf{c}}_k - \mathbf{R}(\theta)\,\mathbf{c}^{\mathcal{B}}_{\sigma(k)} - \mathbf{t} \right\rVert^2
$$

</div>

| <img src="./README/gif_radius.gif"> | <img src="./README/gif_layout.gif"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

**Constraint analysis.** The boundary measurements are unchanged, while the number of unknowns decreases:

<div align="center">

$$
\underbrace{4 \times 3}_{12} \ \xrightarrow{\text{radius prior}}\ \underbrace{4 \times 2 + 1}_{9} \ \xrightarrow{\text{layout prior}}\ \underbrace{3 + 1}_{4}
$$

</div>

<div align="center">

<img src="./README/analysis.png">

</div>

## Results

**Simulation.** P²Calib attains the smallest hole-center error in every standoff group and reduces the rotation and translation errors of FAST-Calib by 72% and 79% on single frames.

<div align="center">

<img src="./README/simulation.png">

</div>

| <img src="./README/tab_simulation.png"> | <img src="./README/tab_extrinsic.png"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

**Real data.** On FS-B and FS-C, P²Calib reduces the joint residual of FAST-Calib by 90% and 82%. On FS-B, the extrinsic fitted on one acquisition day reprojects the board of the other day within 3.5 px.

<div align="center">

<img src="./README/gif_real.gif" width="92%">

</div>

| <img src="./README/tab_real.png"> | <img src="./README/projection.png"> |
| ------------------------------------------------------------ | ------------------------------------------------------------ |

**Other LiDAR types.** P²Calib also extends to scanning LiDARs, shown here on the Livox Avia and Mid-360 scenes provided by FAST-Calib. Quantitative results on these datasets are given in the [arXiv version (v2)](https://arxiv.org/abs/2609.07516v2).

<div align="center">

<img src="./README/gif_other.gif" width="92%">

</div>

## Getting Started

P²Calib is implemented in Python 3.10 with Open3D 0.19, OpenCV and PySide6, and is tested on Ubuntu.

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

- [Tutorial](./docs/TUTORIAL.md): installation, dataset layout, interactive tool, headless detection and simulator.

## TODO

- [x] Release the calibration tool and the four-hole simulator
- [ ] Release the FS-B and FS-C datasets

## Citation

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

Related work: [VeriCalib](https://github.com/JokerJohn/VeriCalib) and [IntrinsicCalib](https://github.com/JokerJohn/IntrinsicCalib).

## Acknowledgment

We thank Shenzhen Fortsense Technology Co., Ltd. for providing the experimental equipment and data, and Shiyang Chen of X Square Robot for productive discussions. The board and the baselines follow [FAST-Calib](https://github.com/hku-mars/FAST-Calib), [velo2cam_calibration](https://github.com/beltransen/velo2cam_calibration) and [multi_sensor_calibration](https://github.com/tudelft-iv/multi_sensor_calibration).

## License

P²Calib is released under the [MIT license](./LICENSE); see also [NOTICE](./NOTICE).

## Contributors

<a href="https://github.com/JokerJohn/P2Calib/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=JokerJohn/P2Calib" />
</a>
