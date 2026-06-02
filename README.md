# STEvs — Spatial Transcriptomics Expression via Multi-Modal VAE

A deep learning framework for predicting spatial transcriptomics gene expression by fusing histology images and spatial coordinates through a Multi-Modal Variational Autoencoder (VAE).

## Overview

STEvs jointly models two modalities:
- **Histology images** (H&E stained tissue slides) — encoded via a **Swin Transformer** backbone
- **Spatial coordinates** (x,y positions of spots/cells) — encoded via an **MLP**

The two modalities are fused via a **Product of Experts (PoE)** mechanism in the latent space, then decoded into reconstructed images and RNA expression distributions modeled as **Negative Binomial** (for count data).

A key feature is the **alignment loss** that forces the image-only and spatial-only latent representations to be close to each other, improving cross-modality consistency.

## Architecture

```
Histology Image --> Swin Transformer --> mu_img, sigma_img -+
                                                            +--> PoE Fusion --> z --> Decoders --> Image + RNA
Spatial Coords  --> MLP Encoder -------> mu_sp, sigma_sp  -+
```

- **Encoder**: Swin Transformer (timm `swin_tiny_patch4_window7_224`) + MLP spatial encoder
- **Fusion**: Product of Experts (PoE) in latent space
- **Decoder**: Transposed convolution for images + MLP with Negative Binomial output for RNA
- **Loss**: MSE (image) + NLL (RNA) + KL divergence + Alignment loss
- **KL Annealing**: Dynamic KL weight scheduling during training

## Project Structure

```
STEvs/
+-- code/
|   +-- model.py                # Core model architecture, loss functions, training loop
|   +-- main.py                 # Main execution: inner-slice + cross-slice experiments
|   +-- main_time_cross.py      # Cross-slice experiments with timing instrumentation
|   +-- main_time_inner.py      # Inner-slice experiments with timing instrumentation
+-- basemodel/
|   +-- todownload.txt          # Placeholder for pretrained model weights
+-- run_model.ipynb             # Jupyter notebook for interactive workflow
+-- log_and_image/
+-- LICENSE                     # Apache 2.0
+-- README.md
```

## Installation

```bash
conda create -n stevs python=3.10 -y
conda activate stevs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install scanpy scipy scikit-learn timm safetensors matplotlib umap-learn seaborn
```

## Usage

### Download Pretrained Weights

Download the Swin Transformer pretrained weights and place them as `model.safetensors` in the project root.

### Quick Start (Inner-Slice)

```bash
cd code
python main.py
```

### Cross-Slice Evaluation

Modify `datasets_groups` in `main.py` to specify sample groups for leave-one-out cross-validation.

### Jupyter Notebook

Open `run_model.ipynb` for an interactive workflow including spatial visualization of predicted gene expression.

## Datasets

Tested on **10x Visium spatial transcriptomics** data (human DLPFC: 151507-151676, plus custom samples). Data is expected in `.h5ad` (AnnData) format.

Update paths in `main.py`:
```python
H5AD_PATH = './data/adata_slice{sample_id}.h5ad'
Himg_PATH = './data/adata_h_img_{sample_id}.h5ad'
```

### Data Availability

If you need preprocessed data, feel free to contact **stuyinboliu@qq.com**. Please note that the image-containing `.h5ad` files are very large; processing from raw data is recommended when possible. Links to the original public datasets can also be provided upon request.

## Evaluation Metrics

- **Median Pearson correlation** — per-gene Pearson correlation
- **Median Spearman correlation** — rank-based correlation, robust to outliers
- **Per-gene MSE** — mean squared error after log-normalization

## Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `LATENT_DIM` | 128 | Latent space dimension |
| `BATCH_SIZE` | 128 | Training batch size |
| `LEARNING_RATE` | 1e-4 | AdamW learning rate |
| `EPOCHS` | 100 | Training epochs |
| `kld_weight` | 0.5 | KL divergence weight (with annealing) |
| `alignment_weight` | 0.5 | Latent space alignment loss weight |

## License

Apache 2.0.

## LLM Usage

This repository's code comments, docstrings, and documentation were refined with the assistance of **Claude Code** (Anthropic). All modifications are limited to formatting and translation of comments/docstrings to English; no source code logic, model architecture, or algorithm implementation was altered.

## Citation

```bibtex
@software{STEvs2025,
  author = {Yinbo Liu},
  title = {STEvs: Spatial Transcriptomics Expression via Multi-Modal VAE},
  year = {2025},
  url = {https://github.com/yinboliu-git/STEvs}
}
```
