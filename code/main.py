import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import scanpy as sc
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from scipy.sparse import issparse
from scipy.stats import spearmanr
from scipy.stats import pearsonr
from typing import Literal
import os
# --- Dependencies (timm is new) ---
from timm.models.vision_transformer import VisionTransformer
import timm # *** NEW ***
from timm.layers import DropPath

from safetensors.torch import load_file # *** NEW: Import safetensors loading function ***


def calculate_median_pearson_evaluate(y_pred, y_true):
    """
    Compute the Pearson correlation coefficient for all genes (NaN values replaced with 0),
    and return the full correlation list along with the median.

    Args:
        y_pred: Predicted RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        y_true: True RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.

    Returns:
        correlations: Pearson correlation list for all genes (NaN replaced with 0, shape: [n_genes,]).
        median_corr: Median of the correlations (computed on replaced data, for quick overall assessment).
    """
    # 1. Convert input format: if torch tensor, move to CPU numpy array
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()

    # 2. Validate input matrix shapes (ensure consistent cell and gene counts)
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Predicted and true matrix shapes do not match! "
                         f"y_pred: {y_pred.shape}, y_true: {y_true.shape}")

    # 3. Compute Pearson correlation per gene (column-wise)
    correlations = []
    n_genes = y_pred.shape[1]  # Total number of genes (matrix columns)
    for i in range(n_genes):
        # Extract predicted and true values for the i-th gene
        pred_gene = y_pred[:, i]
        true_gene = y_true[:, i]
        # Compute Pearson correlation (pearsonr returns: (corr, p-value), take element 0)
        corr, _ = pearsonr(pred_gene, true_gene)
        correlations.append(corr)

    # 4. Convert list to numpy array, replace NaN values with 0
    correlations = np.array(correlations)
    median_corr = np.median(correlations[~np.isnan(correlations)])
    correlations[np.isnan(correlations)] = 0  # Core change: NaN -> 0

    # 5. Return full correlation list + median
    return correlations, median_corr

import numpy as np
import torch
from scipy.stats import spearmanr  # Ensure spearmanr is imported
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error
import warnings


def calculate_spearman_correlation_evaluate(pred_matrix, raw_matrix):
    """
    Compute the Spearman correlation coefficient for all genes (NaN values replaced with 0),
    and return the full coefficient list along with the median.

    Args:
        pred_matrix: Predicted RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        raw_matrix: True RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.

    Returns:
        all_correlations: Spearman correlation list for all genes (NaN replaced with 0, shape: [n_genes,]).
        median_corr: Median of the correlations (based on replaced data, reflects overall correlation level).
    """
    # 1. Convert input format: torch tensor -> CPU numpy array
    if isinstance(pred_matrix, torch.Tensor):
        pred_matrix = pred_matrix.cpu().numpy()
    if isinstance(raw_matrix, torch.Tensor):
        raw_matrix = raw_matrix.cpu().numpy()

    # 2. Validate input validity: if matrix is empty (no cells), return all-zero list and 0 median
    if pred_matrix.shape[0] == 0 or raw_matrix.shape[0] == 0:
        warnings.warn("Input matrix is empty (no cells), returning all-zero correlations")
        n_genes = max(pred_matrix.shape[1], raw_matrix.shape[1]) if (pred_matrix.ndim >= 2 and raw_matrix.ndim >= 2) else 0
        all_correlations = np.zeros(n_genes)
        return all_correlations, 0.0

    # 3. Validate matrix shapes: ensure consistent cell and gene counts
    if pred_matrix.shape != raw_matrix.shape:
        raise ValueError(f"Predicted and true matrix shapes do not match! "
                         f"pred: {pred_matrix.shape}, raw: {raw_matrix.shape}")

    # 4. Compute Spearman correlation per gene (column-wise)
    all_correlations = []
    n_genes = pred_matrix.shape[1]  # Total number of genes (matrix columns)
    for i in range(n_genes):
        pred_gene = pred_matrix[:, i]
        raw_gene = raw_matrix[:, i]
        # Compute Spearman correlation (returns: (corr, p-value), take element 0)
        corr, _ = spearmanr(pred_gene, raw_gene)
        all_correlations.append(corr)

    # 5. Handle NaN values: replace NaN with 0 (e.g. when gene expression is constant across all cells)
    all_correlations = np.array(all_correlations)
    median_corr = np.median(all_correlations[~np.isnan(all_correlations)])
    all_correlations[np.isnan(all_correlations)] = 0  # Core change: NaN -> 0

    return all_correlations, median_corr



def calculate_mse_checked_evaluate(y_pred, y_true, target_sum=1e4, is_normalized=False):
    """
    Compute the MSE between predicted and true matrices (with preprocessing support),
    returning per-gene MSE list and overall average MSE.

    Args:
        y_pred: Predicted RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        y_true: True RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        target_sum: Row sum target after normalization (only used when is_normalized=False).
        is_normalized: Whether input matrices have already been normalized + log1p transformed (True skips preprocessing).

    Returns:
        per_gene_mse: Per-gene MSE list (shape: [n_genes,], reflects single-gene prediction error).
        overall_mse: Overall MSE (mean error across all cell-gene pairs, i.e. the original function return, reflects global error).
    """
    # 1. Convert input format: torch tensor -> CPU numpy array (detach to avoid graph retention)
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()

    # 2. Validate input shapes: ensure predicted and true matrix dimensions match
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Predicted and true matrix shapes do not match! "
                         f"y_pred: {y_pred.shape}, y_true: {y_true.shape}")

    # 3. Copy arrays: avoid modifying the original input data
    y_pred_processed = y_pred.copy()
    y_true_processed = y_true.copy()

    # 4. Preprocessing (only when not already normalized: L1 normalization -> scale to target_sum -> log1p transform)
    if not is_normalized:
        # L1 normalization (each row sums to 1) -> scale to target_sum (simulates single-cell library size)
        y_true_processed = normalize(y_true_processed, norm='l1', axis=1) * target_sum
        y_pred_processed = normalize(y_pred_processed, norm='l1', axis=1) * target_sum
        # log1p transform (reduces impact of zero values on MSE, compresses value range)
        y_true_processed = np.log1p(y_true_processed)
        y_pred_processed = np.log1p(y_pred_processed)

    # 5. Compute per-gene MSE (column-wise: all cells for each gene)
    per_gene_mse = []
    n_genes = y_pred_processed.shape[1]
    for i in range(n_genes):
        pred_gene = y_pred_processed[:, i]
        true_gene = y_true_processed[:, i]
        gene_mse = mean_squared_error(true_gene, pred_gene)
        per_gene_mse.append(gene_mse)

    # 6. Compute overall MSE (mean error across all cell-gene pairs, consistent with original function)
    overall_mse = mean_squared_error(y_true_processed, y_pred_processed)

    # Convert to numpy array for convenient indexing and computation
    per_gene_mse = np.array(per_gene_mse)

    return per_gene_mse, overall_mse


local_weights_path = './model.safetensors'
from model import *

# ======================================================================
# --- 5. Main Execution ---
# ======================================================================
if __name__ == '__main__':
    # --- Hyperparameters ---
    DEVICE = "cuda:4" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 128 # Swin Transformer is large; reduce if GPU memory is insufficient
    LATENT_DIM = 128
    LEARNING_RATE = 1e-4
    EPOCHS = 100

    # *** MODIFIED: Loss function weights, added alignment_weight ***
    LOSS_WEIGHTS = {
        "image_weight": 1.0,        # Image reconstruction loss weight
        "rna_weight": 10.0,         # RNA reconstruction loss weight (NLL values are usually larger, used as baseline)
        "kld_weight": 0.5,          # VAE regularization term; KL annealing recommended, initial beta can be small
        "alignment_weight": 0.5     # New latent space alignment loss weight
    }

    print(f"Using device: {DEVICE}")

    method = 'STevs'
    # # datasets = [151507, 151508, 151509, 151510, 151669,151670, 151671, 151672, 151673, 151674, 151675, 151676,'a1', 'a2', 'p1','p2']
    # datasets = ['H1', 'H2', 'H3','rep1', 'rep2', 'rep3' ]
    datasets = ['E15', 'E18']

    for dataset in datasets:

        H5AD_PATH = f'/home/liuyinbo/qq/data/adata_slice{dataset}.h5ad'
        Himg_PATH = f'/home/liuyinbo/qq/data/adata_h_img_{dataset}.h5ad'

        adata_h5 = sc.read_h5ad(H5AD_PATH)
        adata_img = sc.read_h5ad(Himg_PATH)
        adata_rna = adata_h5[:, adata_h5.var['mode'] == 'RNA'].copy()

        # 1. Prepare data
        train_loader, val_loader, test_loader, img_shape, rna_dim, spatial_dim, train_indices, val_dataset, test_indices = prepare_adata_loader(
            adata_img=adata_img, adata_rna=adata_rna,
            layer_key_img='rawX', shape_key_img='IMG_Shape',
            layer_key_rna='rawX', spatial_key='spatial',
            batch_size=BATCH_SIZE
        )

        C, H, W = img_shape

        # 2. Initialize model
        model = MultiModalVAE(
            input_channels=C, spatial_dim=spatial_dim,
            latent_dim=LATENT_DIM, img_size=H, rna_dim=rna_dim
        ).float()

        # 3. Train model
        # Note: KL annealing logic is implemented inside the training function
        trained_model = train_multi_modal_vae(
            model=model, train_loader=train_loader, val_loader=val_loader,
            epochs=EPOCHS, learning_rate=LEARNING_RATE, device=DEVICE, **LOSS_WEIGHTS
        )

        # 4. Evaluate on test set
        print("\n--- Evaluating RNA predictions on test set ---")
        trained_model.eval()
        predicted_rna_list, true_rna_list = [], []
        with torch.no_grad():
            for (img_data, spatial_data, rna_data) in test_loader:
                img_data, spatial_data = img_data.to(DEVICE), spatial_data.to(DEVICE)
                _, recon_rna_params, _, _, _, _ = trained_model(img_data, spatial_data)
                predicted_rna_list.append(recon_rna_params['mu'].cpu().numpy())
                true_rna_list.append(rna_data.numpy())

        predicted_rna_matrix_inner = np.vstack(predicted_rna_list)
        true_rna_matrix_inner = np.vstack(true_rna_list)
        all_pearson, median_pearson = calculate_median_pearson_evaluate(predicted_rna_matrix_inner, true_rna_matrix_inner)
        all_spearman, median_spearman = calculate_spearman_correlation_evaluate(predicted_rna_matrix_inner, true_rna_matrix_inner)
        all_mse, median_mse = calculate_mse_checked_evaluate(predicted_rna_matrix_inner, true_rna_matrix_inner, is_normalized=True)

        print(f"Final test set evaluation results: \n"
              f"  - Median Pearson correlation: {median_pearson:.4f}\n"
              f"  - Median Spearman correlation: {median_spearman:.4f}")


        adata_inner = sc.AnnData(X=predicted_rna_matrix_inner)

        test_data = adata_rna[test_indices].copy()
        adata_inner.var = test_data.var
        # 1. Add true RNA matrix to layers
        adata_inner.layers['true_rna'] = true_rna_matrix_inner
        adata_inner.var['Pearson'] = all_pearson
        adata_inner.var['Spearman'] = all_spearman
        adata_inner.var['MSE'] = all_mse

        adata_inner.obs = test_data.obs[['cell_type']].copy()

        adata_inner.obsm['spatial'] = test_data.obsm['spatial'].copy()


        adata_inner.uns['metrics'] = {
            'median_pearson': median_pearson,
            'median_spearman': median_spearman,
            'median_mse': median_mse
        }
        adata_inner.obs_names = test_data.obs_names
        # Save AnnData object

        save_path = f"../../save_data/{dataset}/{method}/inner/adata_slice_{dataset}.h5ad"
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)

        adata_inner.write(save_path)
        print(f"AnnData object successfully saved to {save_path}")




    # ========= Cross-Slice =========
    # datasets_groups = [
            # [151507, 151508, 151509, 151510],  # Group 1
            # [151669, 151670, 151671, 151672],  # Group 2
            # [151673, 151674, 151675, 151676],  # Group 3
    #         ['a1', 'a2'],  # Group 1
    #         ['p1','p2'],   # Group 2
            # ["151673_0.0", "151673_0.1", "151673_0.2", "151673_0.3", "151673_0.4", "151673_0.5","151673_0.4", "151673_0.5","151673_0.6", "151673_0.7","151673_0.8", "151673_0.9","151673_1.0"],
            # ["151674_0.0", "151674_0.1", "151674_0.2", "151674_0.3", "151674_0.4", "151674_0.5","151674_0.4", "151674_0.5","151674_0.6", "151674_0.7","151674_0.8", "151674_0.9","151674_1.0"]
            # ['E15', 'E18']
        # ]
    # # datasets_groups = [
    # #         # ['H1', 'H2', 'H3'],
    # #         # ['rep1', 'rep2', 'rep3']
    #         ["151673_0.0", "151673_0.1", "151673_0.2", "151673_0.3", "151673_0.4", "151673_0.5","151673_0.4", "151673_0.5","151673_0.6", "151673_0.7","151673_0.8", "151673_0.9","151673_1.0"],
    #         ["151674_0.0", "151674_0.1", "151674_0.2", "151674_0.3", "151674_0.4", "151674_0.5","151674_0.4", "151674_0.5","151674_0.6", "151674_0.7","151674_0.8", "151674_0.9","151674_1.0"]
    #         [151673, 151674, 151675, 151676],   # Group 3
    # #     ]


    h5ad_path_template = '/home/liuyinbo/qq/data/adata_slice{sample_id}.h5ad'  # Assumes file naming like adata_151507.h5ad
    h5ad_img_template = '/home/liuyinbo/qq/data/adata_h_img_{sample_id}.h5ad'
    for group_idx, group_samples in enumerate(datasets_groups):
        print(f"Start processing dataset group {group_idx + 1}: {group_samples}")
        # Inner loop: leave-one-out cross-validation (each sample serves as test set in turn, rest as training)
        for train_sample in group_samples:
            # if train_sample != group_samples[0]:
            #     break
            H5AD_PAT_train = h5ad_path_template.format(sample_id=train_sample)
            H5AD_img_train = h5ad_img_template.format(sample_id=train_sample)
            adata_h5_train = sc.read_h5ad(H5AD_PAT_train)
            adata_img_train = sc.read_h5ad(H5AD_img_train)
            adata_rna = adata_h5_train[:, adata_h5_train.var['mode'] == 'RNA'].copy()

            train_loader, val_loader, test_loader, img_shape, rna_dim, spatial_dim, train_indices, val_dataset, test_indices = prepare_adata_loader(
                adata_img=adata_img_train, adata_rna=adata_rna,
                layer_key_img='rawX', shape_key_img='IMG_Shape',
                layer_key_rna='rawX', spatial_key='spatial',
                batch_size=BATCH_SIZE,
                ratio=(0.9, 0.1, 0.0)
            )
            C, H, W = img_shape

            model = MultiModalVAE(
                input_channels=C, spatial_dim=spatial_dim,
                latent_dim=LATENT_DIM, img_size=H, rna_dim=rna_dim
            ).float()
            trained_model = train_multi_modal_vae(
                model=model, train_loader=train_loader, val_loader=val_loader,
                epochs=EPOCHS, learning_rate=LEARNING_RATE, device=DEVICE, **LOSS_WEIGHTS
            )
            for test_sample in group_samples:
                if test_sample != train_sample:
                    print(f"Current pairing: train={train_sample} test={test_sample}")

                    H5AD_PAT_test = h5ad_path_template.format(sample_id=test_sample)
                    H5AD_img_test = h5ad_img_template.format(sample_id=test_sample)

                    adata_h5_test = sc.read_h5ad(H5AD_PAT_test)
                    adata_img_test = sc.read_h5ad(H5AD_img_test)


                    adata_rna_other = adata_h5_test[:, adata_h5_test.var['mode'] == 'RNA'].copy()


                    other_data_loader, _, _, _, _, _, train_index, _, _ = prepare_adata_loader(
                        adata_img=adata_img_test, adata_rna=adata_rna_other,
                        layer_key_img='rawX', shape_key_img='IMG_Shape',
                        layer_key_rna='rawX', spatial_key='spatial',
                        batch_size=BATCH_SIZE, ratio=(1.0, 0.0, 0.0), Train_shuffle=False
                    )
                    adata_rna_other_index = adata_rna_other[train_index]
                    predicted_rna_list, true_rna_list = [], []
                    with torch.no_grad():
                        for (img_data, spatial_data, rna_data) in other_data_loader:
                            img_data, spatial_data = img_data.to(DEVICE), spatial_data.to(DEVICE)
                            _, recon_rna_params, _, _, _, _ = trained_model(img_data, spatial_data)

                            predicted_rna_list.append(recon_rna_params['mu'].cpu().numpy())
                            true_rna_list.append(rna_data.numpy())

                    predicted_rna_matrix_cross = np.vstack(predicted_rna_list)
                    true_rna_matrix_cross = np.vstack(true_rna_list)


                    all_pearson, median_pearson = calculate_median_pearson_evaluate(predicted_rna_matrix_cross, true_rna_matrix_cross)
                    all_spearman, median_spearman = calculate_spearman_correlation_evaluate(predicted_rna_matrix_cross, true_rna_matrix_cross)
                    all_mse, median_mse = calculate_mse_checked_evaluate(predicted_rna_matrix_cross, true_rna_matrix_cross, is_normalized=True)

                    print(f"Final test set evaluation results: \n"
                          f"  - Median Pearson correlation: {median_pearson:.4f}\n"
                          f"  - Median Spearman correlation: {median_spearman:.4f}")



                    adata_cross = sc.AnnData(X=predicted_rna_matrix_cross)


                    test_data = adata_rna_other_index.copy()
                    adata_cross.var = test_data.var
                    # 1. Add true RNA matrix to layers
                    adata_cross.layers['true_rna'] = true_rna_matrix_cross
                    adata_cross.var['Pearson'] = all_pearson
                    adata_cross.var['Spearman'] = all_spearman
                    adata_cross.var['MSE'] = all_mse

                    adata_cross.obs = test_data.obs[['cell_type']].copy()

                    adata_cross.obsm['spatial'] = test_data.obsm['spatial'].copy()


                    adata_cross.uns['metrics'] = {
                        'median_pearson': median_pearson,
                        'median_spearman': median_spearman,
                        'median_mse': median_mse
                    }
                    adata_cross.obs_names = test_data.obs_names

                    save_path = f"../../save_data/{train_sample}/{method}/cross/adata_slice_{test_sample}.h5ad"

                    # 6. Auto-create directory if it does not exist
                    save_dir = os.path.dirname(save_path)
                    os.makedirs(save_dir, exist_ok=True)

                    # 7. Save AnnData
                    adata_cross.write(save_path)
                    print(f"AnnData saved to: {save_path}")

                    # -------------------------- 3.9 Clean up memory (avoid OOM across multiple experiments) --------------------------

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()  # Clear GPU cache
                    print(f"--- Experiment complete (test set={test_sample}), memory cleared ---")
