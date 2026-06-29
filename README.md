# MSANet: Multi-Scale and Multi-Modal Selective Fusion for RGB-D Video Salient Object Detection

[![Conference](https://img.shields.io/badge/ICASSP-2026-blue)]([https://ieeexplore.ieee.org/document/xxxxx](https://ieeexplore.ieee.org/document/11461712))
[![Pytorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> Official PyTorch implementation of **"Multi-Scale and Multi-Modal Selective Fusion for RGB-D Video Salient Object Detection"**  
> *Yinsuo Liu, Jiahao He, Keren Fu, Qijun Zhao*  
> College of Computer Science, Sichuan University  
> Accepted at **ICASSP 2026**

---

## 📌 Overview

RGB‑D Video Salient Object Detection (RGB‑D VSOD) aims to segment the most attention‑grabbing objects in video sequences using RGB, depth, and optical flow cues. However, RGB features are often corrupted by illumination changes, shadows, and cluttered backgrounds, while depth and optical flow are not always reliable. Existing methods either treat RGB as dominant or perform unselective fusion, failing to adaptively exploit multi‑scale and multi‑modal information.

We propose **MSANet** (Modality and Scale Adaptive Network), which introduces two novel modules:

- **Multi‑Scale Adaptive Modulator (MSAM)** – adaptively weights features at different scales *within* each modality to suppress noise and enhance salient object representation.
- **Multi‑Modal Adaptive Modulator (MMAM)** – selects the most contributive information *across* RGB, depth, and optical flow via pixel‑wise confidence weighting.

Our method achieves **state‑of‑the‑art** performance on RDVS, DVIsal, and ViDSOD‑100 datasets, and also generalizes well to VSOD benchmarks (DAVIS, DAVSOD).

---

## 🧠 Method Highlights

![Framework](figs/framework.png) <!-- Replace with actual figure path -->

### 1. Multi‑Scale Adaptive Modulator (MSAM)
- Aggregates features from all five encoder levels using a UNet‑like structure with skip connections.
- Generates scale‑specific weight maps (via global average pooling) to emphasize informative features and suppress noise within each modality.
- Outputs intra‑modality enhanced features \(Y_i^x\).

### 2. Multi‑Modal Adaptive Modulator (MMAM)
- Fuses RGB with depth and RGB with optical flow separately to produce pixel‑wise confidence maps.
- Assigns adaptive weights to each modality, highlighting the most reliable cues at each spatial location.
- Outputs inter‑modality fused features \(Z_i^{rdf}\) with the most accurate representation.

### 3. Progressive Feature Fusion
- Three stages of features (direct backbone fusion \(X\), MSAM‑refined \(Y\), MMAM‑refined \(Z\)) are jointly modeled via **RFM** (Residual Fusion Module) to capture progressive enhancement, yielding the final prediction.

---

## 📊 Results

### Quantitative Comparison on RGB‑D VSOD Datasets

![Quantitative_Comparison](figs/Quantitative_Comparison_dvsod.png)

> Best results in **bold**. Full comparison with RGB‑D SOD, VSOD, and RGB‑D VSOD methods is available in the paper.

### Performance on VSOD Benchmarks

![Quantitative_Comparison](figs/Quantitative_Comparison_vsod.png)

### Visual Comparison

![Visual results](figs/visual.png) <!-- Replace with actual figure -->

---

## 📌 Dataset

### 1. VSOD
For VSOD, we employ the training sets of **DAVIS**, **DAVSOD** to train and test our model [[baidu](https://pan.baidu.com/s/1zQ-vuDnSfRzJ1T_T-hh7sA)，提取码：kcmu]

### 2. RGB-D VSOD
For RGB-D VSOD, we employ the training sets of **RDVS**, **DVisal**, **Vidsod_100** to train and testour model [[baidu](https://pan.baidu.com/s/1VRL3jk7AsQCkL26hwg1rZA)，提取码：q9ty]


## 🛠️ Installation

`PyTorch 1.13.1 + CUDA 11.7`. Please install corresponding PyTorch and CUDA versions.
```bash
git clone https://github.com/Sa5uke/MSANet.git
cd MSANet
conda create -n msanet python=3.8
conda activate msanet
python train.py
```

## ✈ Citation
If you use MSANet in your research or wish to refer our work, please use the following BibTeX entry.
```
@INPROCEEDINGS{11461712,
  author={Liu, Yinsuo and He, Jiahao and Fu, Keren and Zhao, Qijun},
  booktitle={ICASSP 2026 - 2026 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)}, 
  title={Multi-Scale and Multi-Modal Selective Fusion for RGB-D Video Salient Object Detection}, 
  year={2026},
  volume={},
  number={},
  pages={9987-9991},
  keywords={Feeds;Antennas;Filtering;Filters;Circuits and systems;Resource description framework;Videos;Modulation;Radio frequency;Semantic Web;Salient object detection;RGB-D videos;optical flow;Multi-modal selection;Multi-scale selection},
  doi={10.1109/ICASSP55912.2026.11461712}}

```