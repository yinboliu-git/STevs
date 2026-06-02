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
    Compute the Pearson correlation coefficient for all genes (NaN values replaced with 0), and return the full correlation list along with the median.
    
    Args:
        y_pred: Predicted RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        y_true: True RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
    
    Returns:
        correlations: Pearson correlation list for all genes (NaN replaced with 0, shape: [n_genes,]).
        median_corr: Median of the correlations (computed on replaced data, for quick overall assessment).
    """
    # 1. Convert input format: if torch tensor, move to CPU numpy array.
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    
    # 2. Validate input matrix shapes (ensure consistent cell and gene counts).
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Predicted and true matrix shapes do not match!y_pred: {y_pred.shape}, y_true: {y_true.shape}")
    
    # 3. Compute Pearson correlation per gene (column-wise).
    correlations = []
    n_genes = y_pred.shape[1]  # Total number of genes (matrix columns).
    for i in range(n_genes):
        # Extract predicted and true values for the i-th gene (column-wise, all cell expression for a single gene).
        pred_gene = y_pred[:, i]
        true_gene = y_true[:, i]
        
        # Compute Pearson correlation (pearsonr returns: (corr, p-value), take element 0 for correlation).
        corr, _ = pearsonr(pred_gene, true_gene)
        correlations.append(corr)
    
    # 4. Convert list to numpy array, replace NaN values with 0.
    correlations = np.array(correlations)
    median_corr = np.median(correlations[~np.isnan(correlations)])
    correlations[np.isnan(correlations)] = 0  # Core change: NaN -> 0.
    
    # 5. Compute median of replaced correlations (retained for quick assessment).
    median_corr = np.median(correlations)
    
    # 6. Return full correlation list + median.
    return correlations, median_corr

import numpy as np
import torch
from scipy.stats import spearmanr  # Ensure spearmanr is imported
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error
import warnings


def calculate_spearman_correlation_evaluate(pred_matrix, raw_matrix):
    """
    Compute the Spearman correlation coefficient for all genes (NaN values replaced with 0), and return the full coefficient list along with the median.
    
    Args:
        pred_matrix: Predicted RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        raw_matrix: True RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
    
    Returns:
        all_correlations: Spearman correlation list for all genes (NaN replaced with 0, shape: [n_genes,]).
        median_corr: Median of the correlations (based on replaced data, reflects overall correlation level).
    """
    # 1. Convert input format: torch tensor -> CPU numpy array.
    if isinstance(pred_matrix, torch.Tensor):
        pred_matrix = pred_matrix.cpu().numpy()
    if isinstance(raw_matrix, torch.Tensor):
        raw_matrix = raw_matrix.cpu().numpy()

    # 2. Validate input validity: if matrix is empty (no cells), return all-zero list and 0 median.
    if pred_matrix.shape[0] == 0 or raw_matrix.shape[0] == 0:
        warnings.warn("Input matrix is empty (no cells), returning all-zero correlations.")
        # If matrix has no genes, return empty list; otherwise return all-zero list matching gene count.
        n_genes = max(pred_matrix.shape[1], raw_matrix.shape[1]) if (pred_matrix.ndim >=2 and raw_matrix.ndim >=2) else 0
        all_correlations = np.zeros(n_genes)
        return all_correlations, 0.0
    
    # 3. Validate matrix shapes: ensure consistent cell and gene counts.
    if pred_matrix.shape != raw_matrix.shape:
        raise ValueError(f"Predicted and true matrix shapes do not match!pred: {pred_matrix.shape}, raw: {raw_matrix.shape}")

    # 4. Compute Spearman correlation per gene (column-wise).
    all_correlations = []
    n_genes = pred_matrix.shape[1]  # Total number of genes (matrix columns).
    for i in range(n_genes):
        # Extract expression values for the i-th gene across all cells (predicted + true).
        pred_gene = pred_matrix[:, i]
        raw_gene = raw_matrix[:, i]
        
        # Compute Spearman correlation (returns: (corr, p-value), take element 0).
        corr, _ = spearmanr(pred_gene, raw_gene)
        all_correlations.append(corr)
    
    # 5. Handle NaN values: replace NaN with 0 (e.g. gene expression is constant, making correlation undefined).
    all_correlations = np.array(all_correlations)
    median_corr = np.median(all_correlations[~np.isnan(all_correlations)])
    all_correlations[np.isnan(all_correlations)] = 0  # Core change: NaN -> 0
    
    # 6. Compute median of the replaced correlations
    median_corr = np.median(all_correlations)
    
    return all_correlations, median_corr




def calculate_mse_checked_evaluate(y_pred, y_true, target_sum=1e4, is_normalized=False):
    """
    Compute the MSE between predicted and true matrices (with preprocessing support), returning per-gene MSE list and overall average MSE.
    
    Args:
        y_pred: Predicted RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        y_true: True RNA matrix (shape: [n_cells, n_genes]), supports torch.Tensor or numpy.ndarray.
        target_sum: Row sum target after normalization (only used when is_normalized=False).
        is_normalized: Whether input matrices have already been normalized + log1p transformed (True skips preprocessing).
    
    Returns:
        per_gene_mse: Per-gene MSE list (shape: [n_genes,], reflects single-gene prediction error).
        overall_mse: Overall MSE (mean error across all cell-gene pairs, i.e. the original function return, reflects global error).
    """
    # 1. Convert input format: torch tensor -> CPU numpy array.(detach to avoid graph retention)
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()

    # 2. Validate input shapes: ensure predicted and true matrix dimensions match.
    if y_pred.shape != y_true.shape:
        raise ValueError(f"Predicted and true matrix shapes do not match!y_pred: {y_pred.shape}, y_true: {y_true.shape}")
    
    # 3. Copy arrays: avoid modifying the original input data.
    y_pred_processed = y_pred.copy()
    y_true_processed = y_true.copy()

    # 4. Preprocessing (only when not already normalized: L1 normalization -> scale to target_sum -> log1p transform).
    if not is_normalized:
        # L1 normalization (each row sums to 1) -> scale to target_sum (simulates single-cell library size).
        y_true_processed = normalize(y_true_processed, norm='l1', axis=1) * target_sum
        y_pred_processed = normalize(y_pred_processed, norm='l1', axis=1) * target_sum
        # log1p transform (reduces impact of zero values on MSE, compresses value range).
        y_true_processed = np.log1p(y_true_processed)
        y_pred_processed = np.log1p(y_pred_processed)

    # 5. Compute per-gene MSE (column-wise: all cells for each gene).
    per_gene_mse = []
    n_genes = y_pred_processed.shape[1]
    for i in range(n_genes):
        # Extract preprocessed expression for the i-th gene (predicted + true).
        pred_gene = y_pred_processed[:, i]
        true_gene = y_true_processed[:, i]
        # Compute per-gene MSE.
        gene_mse = mean_squared_error(true_gene, pred_gene)
        per_gene_mse.append(gene_mse)
    
    # 6. Compute overall MSE (mean error across all cell-gene pairs, consistent with original function).
    overall_mse = mean_squared_error(y_true_processed, y_pred_processed)
    
    # Convert to numpy array for convenient indexing and computation.
    per_gene_mse = np.array(per_gene_mse)
    
    return per_gene_mse,overall_mse


local_weights_path = './model.safetensors' 
from model import *
import time 
import pandas as pd
# ======================================================================
# --- 5. Main Execution ---
# ======================================================================
if __name__ == '__main__':
    # --- Hyperparameters ---
    DEVICE = "cuda:2" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 128 # Swin Transformer is large; reduce if GPU memory is insufficient
    LATENT_DIM = 128
    LEARNING_RATE = 1e-4
    EPOCHS = 1 #100 
    all_epochs = 100
    # *** MODIFIED: Loss function weights, added alignment_weight ***
    LOSS_WEIGHTS = {
        "kld_weight": 0.5,         # VAE regularization term; KL annealing recommended, initial beta can be small
        "image_weight": 1.0,      # Image reconstruction loss weight
        "rna_weight": 1.0,         # RNA reconstruction loss weight (NLL values are usually larger, used as baseline)
        "alignment_weight": 0.5    # New latent space alignment loss weight
    }

    print(f"Using device: {DEVICE}")
    
    results_df = pd.DataFrame(columns=['Dataset', 'Method', 'TrainingTime(s)'])
    method = 'STevs'
    save_path = "/home/liuyinbo/qq/save_data/cross/"
    
    # ========= cross slice=========
    datasets_groups = [
            [151507, 151508, 151509, 151510],  # Group 1
            [151669, 151670, 151671, 151672],  # Group 2
            [151673, 151674, 151675, 151676],  # Group 3
            ['a1', 'a2'],  # Group 1
            ['p1','p2'],  # Group 2
        ]

  
    h5ad_path_template = '/home/liuyinbo/qq/data/adata_slice{sample_id}.h5ad'  # Assumes file naming like adata_151507.h5ad‘
    h5ad_img_template = '/home/liuyinbo/qq/data/adata_h_img_{sample_id}.h5ad'
    for group_idx, group_samples in enumerate(datasets_groups):

        print(f"Start processing dataset group {group_idx + 1}: {group_samples}")
        
        # Inner loop: leave-one-out cross-validation (each sample serves as test set in turn, rest as training)
        for train_sample in group_samples:
            
            H5AD_PAT_train = h5ad_path_template.format(sample_id=train_sample)
            H5AD_img_train = h5ad_img_template.format(sample_id=train_sample)
            
            adata_h5_train = sc.read_h5ad(H5AD_PAT_train)
            adata_img_train = sc.read_h5ad(H5AD_img_train)
            adata_rna = adata_h5_train[:, adata_h5_train.var['mode'] == 'RNA'].copy()
       
            train_loader, val_loader, test_loader, img_shape, rna_dim, spatial_dim,train_indices,val_dataset,test_indices = prepare_adata_loader(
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
            
            for test_sample in group_samples:
            
                if test_sample != train_sample:
                    
                    print(f"Current pairing: train={train_sample} test={test_sample}")
                    trained_model = train_multi_modal_vae(
                        model=model, train_loader=train_loader, val_loader=val_loader,
                        epochs=EPOCHS, learning_rate=LEARNING_RATE, device=DEVICE, **LOSS_WEIGHTS
                    )
                    H5AD_PAT_test = h5ad_path_template.format(sample_id=test_sample)
                    H5AD_img_test = h5ad_img_template.format(sample_id=test_sample)
                    
                    adata_h5_test = sc.read_h5ad(H5AD_PAT_test)
                    adata_img_test = sc.read_h5ad(H5AD_img_test)
                    

                    adata_rna_other = adata_h5_test[:, adata_h5_test.var['mode'] == 'RNA'].copy()

                    
                    other_data_loader, _, _, _, _, _,train_index, _, _ = prepare_adata_loader(
                        adata_img=adata_img_test, adata_rna=adata_rna_other,
                        layer_key_img='rawX', shape_key_img='IMG_Shape', 
                        layer_key_rna='rawX', spatial_key='spatial',
                        batch_size=BATCH_SIZE, ratio=(1.0, 0.0, 0.0),Train_shuffle=False
                    )
                    adata_rna_other_index = adata_rna_other[train_index]
                    predicted_rna_list, true_rna_list = [], []
                    start_time = time.time()
                    with torch.no_grad():
                        for (img_data, spatial_data, rna_data) in other_data_loader:
                            img_data, spatial_data = img_data.to(DEVICE), spatial_data.to(DEVICE)
                            _, recon_rna_params, _, _, _, _  = trained_model(img_data, spatial_data)
                            
                        
                            
                
                    end_time = time.time()
                    total_time = end_time - start_time
                    
                    print(f"Training complete! Total training time: {total_time:.2f} seconds")
                    
                    # Add results to DataFrame
                    new_row = pd.DataFrame([{
                        'Dataset': f"Train:{train_sample}_Test:{test_sample}",
                        'Method': method,
                        'TrainingTime(s)': round(total_time*all_epochs, 2),
                    }])
                    results_df = pd.concat([results_df, new_row], ignore_index=True)


    # Save results to CSV file
    output_csv_path = os.path.join(save_path, f'{method}_training_time.csv')
    results_df.to_csv(output_csv_path, index=False)
    print(f"\nAll training times saved to: {output_csv_path}")