# Real-Time Neural Style Transfer with Perceptual Losses

**Reproduction, Multi-Style Study, and a Wavelet High-Frequency Skip Connection Variant of Johnson et al.**

This repository contains the "Johnson method" part of our Deep Learning course project on neural style transfer. Building on the [PyTorch official `fast_neural_style` example](https://github.com/pytorch/examples/tree/main/fast_neural_style), we:

1. **Tune the loss weights** – systematically vary the content/style loss ratio and analyse the trade-off between stylisation strength and content fidelity.
2. **Train multiple single-style networks** – Chinese ink-wash painting, Van Gogh, stained glass, palette-knife impasto, modern abstract art and cyberpunk – and compare where a feed-forward network succeeds or struggles.
3. **Propose a wavelet high-frequency skip connection** – a U-Net-style decoder that receives *only* the high-frequency wavelet sub-bands (LH / HL / HH) of shallow encoder features, aiming to recover edges without re-injecting low-frequency content.

<p align="center">
  <img src="assets/wavelet_hf_skip_architecture.png" width="95%" alt="Wavelet high-frequency skip connection architecture">
</p>
<p align="center"><em>The proposed transform network with wavelet high-frequency skip connections (Experiment 3).</em></p>

---

## Table of Contents

- [Repository Structure](#repository-structure)
- [Method Overview](#method-overview)
- [Experiment 1: Loss-Weight Tuning](#experiment-1-loss-weight-tuning)
- [Experiment 2: Multi-Style Training](#experiment-2-multi-style-training)
- [Experiment 3: Wavelet High-Frequency Skip Connections](#experiment-3-wavelet-high-frequency-skip-connections)
- [Getting Started](#getting-started)
- [References](#references)

---

## Repository Structure

```
.
├── experiment_1_and_2/            # Baseline reproduction (Exp. 1 & 2)
│   ├── neural_style/
│   │   ├── neural_style.py        # train / eval entry point, logging + loss curves
│   │   ├── transformer_net.py     # image transform network
│   │   ├── vgg.py                 # VGG-16 loss network
│   │   └── utils.py
│   ├── saved_models/              # pretrained weights (candy, mosaic, udnie, rain_princess)
│   └── logs/                      # training logs & loss curves for each run
│
├── experiment_3/                  # Architecture exploration (Exp. 3)
│   ├── transformer_net.py         # TransformerNet + WaveletHighFreq / CBAM / ConvNeXt blocks
│   ├── util/wavelet.py            # fixed 2D DWT filters built from PyWavelets
│   ├── neural_style.py            # train / eval / batch stylisation
│   ├── run_all.py                 # one-click ablation runner (experiment matrix, resume)
│   ├── eval_objective.py          # quantitative objective evaluation (Johnson et al. §4.1)
│   ├── logger.py                  # experiment logger + loss curve plotting
│   ├── utils.py                   # image I/O, Gram matrix, TV loss
│   ├── img/                       # content images used for inference
│   └── runs/                      # trained model, logs and stylised outputs
│
└── assets/                        # figures used in this README
```

---

## Method Overview

<p align="center">
  <img src="assets/johnson_pipeline.png" width="85%" alt="Johnson et al. pipeline">
</p>
<p align="center"><em>Perceptual-loss training pipeline (figure from Johnson et al., 2016).</em></p>

Gatys et al. showed that deep features can drive style transfer, but their per-image optimisation is slow. Johnson et al. replace it with a **feed-forward image transform network** trained with **perceptual losses** computed by a fixed, pretrained VGG-16, enabling real-time stylisation.

**Image transform network.** A fully convolutional encoder–decoder:

- **Downsampling** with stride-2 convolutions (no pooling).
- **Bottleneck** of 5 residual blocks (two 3×3 convs each).
- **Upsampling** via *resize-convolution* (nearest-neighbour upsampling + 3×3 conv) instead of transposed convolution, which avoids checkerboard artifacts ([Odena et al., 2016](http://distill.pub/2016/deconv-checkerboard/)). Because of this, the TV regulariser is no longer necessary.
- **Instance Normalization** instead of Batch Normalization. IN normalises each image and channel independently, removing the contrast/brightness of the input so that the network can repaint it in the target style, and it is independent of the (usually small) batch size.

**Perceptual losses.**

- *Content loss* — feature reconstruction error at `relu2_2`:

$$\ell_{\text{feat}}^{\phi,j}(\hat{y}, y) = \frac{1}{C_j H_j W_j}\left\lVert \phi_j(\hat{y}) - \phi_j(y) \right\rVert_2^2$$

- *Style loss* — Gram-matrix difference at `relu1_2`, `relu2_2`, `relu3_3`, `relu4_3`:

$$G_j^{\phi}(x)_{c,c'} = \frac{1}{C_j H_j W_j}\sum_{h,w}\phi_j(x)_{h,w,c}\,\phi_j(x)_{h,w,c'}, \qquad \ell_{\text{style}}^{\phi,j}(\hat{y}, y_s) = \left\lVert G_j^{\phi}(\hat{y}) - G_j^{\phi}(y_s)\right\rVert_F^2$$

- *Total variation loss* — implemented in `experiment_3/utils.py` for completeness, but disabled (weight = 0) in our experiments.

---

## Experiment 1: Loss-Weight Tuning

The official PyTorch implementation averages the Gram-matrix MSE, which implicitly divides the style loss by an extra $C_j^2$ and is compensated by a very large style weight. We apply the same normalisation to the content loss so that the **weight ratio truly reflects the relative contribution** of the two terms. Since Adam is invariant to the absolute scale of the loss, only the ratio matters.

| Run | Content weight | Style weight | Ratio (C : S) |
|:---:|:---:|:---:|:---:|
| 1 | $1\times10^5$ | $1\times10^6$ | 1 : 10 |
| 2 | $1\times10^5$ | $2\times10^6$ | 1 : 20 |
| 3 | $1\times10^5$ | $5\times10^6$ | 1 : 50 |

<p align="center">
  <img src="assets/exp1_weight_tuning.png" width="85%" alt="Loss weight tuning results">
</p>
<p align="center"><em>Top: style and content images. Bottom (left → right): C:S = 1:10, 1:20, 1:50.</em></p>

As the style weight increases, brush strokes become stronger and more prominent while content details become increasingly blurred — a clear illustration of the inherent **style–content trade-off**. Since style transfer has no ground truth, the raw loss values are not a reliable proxy for perceptual quality.

---

## Experiment 2: Multi-Style Training

We trained an independent network for each style below to examine how the style type affects what a feed-forward network can learn.

| Style | Result |
|:---|:---:|
| **Chinese ink-wash landscape** — ink diffusion and blank space | <img src="assets/exp2_ink_wash.png" width="560"> |
| **Van Gogh (Post-Impressionism)** — distinctive brush-stroke texture | <img src="assets/exp2_van_gogh.png" width="560"> |
| **Stained glass** — fine-grained, recognisable patterns | <img src="assets/exp2_stained_glass.png" width="560"> |
| **Palette-knife impasto** — thick paint with strong directional strokes | <img src="assets/exp2_palette_knife.png" width="560"> |
| **Modern abstract art** — colour blocks and geometric composition | <img src="assets/exp2_abstract.png" width="560"> |
| **Cyberpunk** — neon colour clashes, few brush-stroke cues | <img src="assets/exp2_cyberpunk.png" width="560"> |

Styles with **clear brush strokes and fine-grained texture** (Van Gogh, stained glass, palette knife) transfer convincingly. Styles whose appearance is dominated by **large-scale colour contrast and lighting** (cyberpunk, graffiti, abstract art) are much harder: the network struggles to balance stylisation strength and content fidelity. This observation motivates Experiment 3.

---

## Experiment 3: Wavelet High-Frequency Skip Connections

### Motivation

We first trained a graffiti-style network with increasing style weights:

| Run | Content weight | Style weight |
|:---:|:---:|:---:|
| 1 | $1\times10^5$ | $1\times10^9$ |
| 2 | $1\times10^5$ | $5\times10^9$ |
| 3 | $1\times10^5$ | $1\times10^{10}$ |

<p align="center">
  <img src="assets/exp3_graffiti_sw1e9.png" width="85%" alt="Graffiti style, style weight 1e9"><br>
  <em>Graffiti style image and result with style weight 1e9.</em>
</p>
<p align="center">
  <img src="assets/exp3_graffiti_sw5e9_1e10.png" width="85%" alt="Graffiti style, style weight 5e9 and 1e10"><br>
  <em>Results with style weight 5e9 (left) and 1e10 (right).</em>
</p>

A low style weight barely changes the image, while a high one starts to destroy object contours. A natural remedy is a **U-Net-style skip connection** that feeds encoder features to the decoder. However, a standard skip connection passes *both* low- and high-frequency information: the low-frequency semantic content would be "re-injected" into the decoder and overwrite the stylisation already performed by the residual blocks.

### Idea: pass only the high frequencies

We decompose shallow encoder features with a **2D discrete wavelet transform (DWT)** and forward **only the high-frequency sub-bands** to the decoder:

| Sub-band | Meaning | Image content |
|:---:|:---|:---|
| LL | low-frequency approximation | global structure, colour blocks, semantics — **discarded** |
| LH | horizontal detail | horizontal edges — **kept** |
| HL | vertical detail | vertical edges — **kept** |
| HH | diagonal detail | diagonal edges, fine texture — **kept** |

Intuitively this creates a *"colourist + line artist"* division of labour: the residual blocks restyle the image in the low-frequency domain (filling colours and internal style), while the high-frequency skip connections restore object contours (line work) in the decoder.

<p align="center">
  <img src="assets/wavelet_hf_skip_architecture.png" width="95%" alt="Wavelet high-frequency skip connection architecture">
</p>

**Implementation details** (`experiment_3/transformer_net.py`, `WaveletHighFreq`):

- **Fixed wavelet filters.** The DWT is implemented as a grouped stride-2 convolution whose kernels are built from PyWavelets and registered as non-trainable buffers, preserving their exact mathematical meaning.
- **Wavelet choice.** Haar is used for the shallowest features (E1): it has the shortest support and the most precise edge localisation for near-pixel-level features. db2 is used for the mid-level features (E2): its higher number of vanishing moments yields sparser coefficients in smooth regions and therefore cleaner high-frequency responses on more abstract features.
- **Sub-band compression.** LH/HL/HH are concatenated (3C channels) and compressed back to C channels with a learnable 1×1 conv + InstanceNorm + ReLU, then upsampled to the encoder resolution.
- **HF fusion.** In the decoder, the high-frequency features are concatenated with the decoder features of the same resolution and fused by two 3×3 conv + IN + ReLU layers (`hf_fuse1`, `hf_fuse2`).

The code additionally provides **CBAM attention** (inside or after residual blocks), **ConvNeXt blocks** as a drop-in replacement for residual blocks, and a **TV loss**, so that further ablations can be run directly via the experiment matrix in `run_all.py`.

### Results

| | Baseline | + Wavelet HF skip |
|:---|:---:|:---:|
| Content weight | $1\times10^5$ | $1\times10^5$ |
| Style weight | $1\times10^{10}$ | $1\times10^{10}$ |

<p align="center">
  <img src="assets/exp3_baseline_vs_wavelet.png" width="90%" alt="Baseline vs wavelet skip">
</p>
<p align="center"><em>Left: baseline. Right: + wavelet high-frequency skip connections.</em></p>

**Training curves**

<p align="center">
  <img src="assets/exp3_loss_baseline.png" width="90%" alt="Baseline loss curves"><br>
  <em>Baseline.</em>
</p>
<p align="center">
  <img src="assets/exp3_loss_wavelet.png" width="90%" alt="Wavelet skip loss curves"><br>
  <em>+ Wavelet HF skip.</em>
</p>

Both models converge similarly — a rapid drop followed by a plateau. With the wavelet skip connections, both the quantitative losses and the overall visual quality are close to the baseline; some local regions (e.g. the brick texture on the walls) show sharper contours, but the overall improvement is limited.

### Analysis

- **Training objective is not aligned with the design goal.** Content and style losses are computed in VGG feature space and are insensitive to pixel-level edge sharpness, so the network receives no gradient signal that says "edges must be sharp" and has little incentive to use the new pathway. *Architectural capacity must be paired with a matching training objective.*
- **Degenerate solution in the fusion layers.** The fusion layers can trivially learn to suppress the high-frequency branch and fall back to the standard decoder. Under the current loss this solution has a loss value similar to one that fully exploits the high frequencies, so gradients cannot distinguish them and the simpler solution is preferred.
- **High-frequency sub-bands are not pure edges.** They also carry content texture, which partially overlaps with what the style loss is trying to change.

### Future Work

- **Edge-aware loss.** Add a loss on the wavelet high-frequency sub-bands to explicitly reward sharp contours and push the network to use the skip connections.
- **Enforced frequency separation at the bottleneck.** Apply the DWT to the deepest encoder features (E3) and let the residual blocks process only the LL sub-band, enforcing the "colourist vs. line artist" split architecturally instead of hoping the network learns it.

---

## Getting Started

### Requirements

```bash
pip install torch torchvision numpy pillow matplotlib PyWavelets
```

Training uses the [MS-COCO 2017](https://cocodataset.org/#download) `train2017` images. The dataset is loaded with `torchvision.datasets.ImageFolder`, so `--dataset` must point to a directory that contains at least one sub-folder of images. `--accel` enables CUDA training/inference.

### Experiments 1 & 2 (baseline)

Run from `experiment_1_and_2/`:

```bash
# Train
python neural_style/neural_style.py train \
    --dataset /path/to/coco2017 \
    --style-image /path/to/style.png \
    --save-model-dir models \
    --epochs 2 --accel \
    --content-weight 1e5 --style-weight 1e10

# Stylise
python neural_style/neural_style.py eval \
    --content-image /path/to/content.png \
    --model /path/to/model.pth \
    --output-image /path/to/output.png \
    --accel
```

### Experiment 3 (wavelet HF skip & ablations)

Run from `experiment_3/`. Edit `EXPERIMENT_MATRIX` in `run_all.py` to choose which variants to train (baseline, CBAM, ConvNeXt, HF skip, TV loss, …). After each run the trained model is applied to every image in `--content-dir`.

```bash
# Train all experiments in the matrix (with resume support)
python run_all.py \
    --dataset /path/to/coco2017 \
    --style-image /path/to/style.png \
    --content-dir img \
    --epochs 2 --accel

# Stylise a single image with the wavelet model
python neural_style.py eval \
    --content-image img/SJTU_1.png \
    --model runs/hf_skip_haar_db2_ty1/models/<model_file>.model \
    --output-image output.png \
    --use-hf-skip --accel

# Quantitative evaluation of all trained experiments
python eval_objective.py \
    --style-image /path/to/style.png \
    --content-dir img \
    --runs-dir runs \
    --accel
```

Each run directory under `runs/<exp_name>/` contains `config.json`, `train.log`, `loss_curve.png`, the final model and the stylised images.

---

## References

1. J. Johnson, A. Alahi, L. Fei-Fei. *Perceptual Losses for Real-Time Style Transfer and Super-Resolution.* ECCV, 2016.
2. D. Ulyanov, A. Vedaldi, V. Lempitsky. *Instance Normalization: The Missing Ingredient for Fast Stylization.* arXiv:1607.08022, 2016.
3. A. Odena, V. Dumoulin, C. Olah. *Deconvolution and Checkerboard Artifacts.* Distill, 2016.
4. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI, 2015.
5. PyTorch Examples — [fast_neural_style](https://github.com/pytorch/examples/tree/main/fast_neural_style).
