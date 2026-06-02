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
# --- 依赖库 (timm是新增的) ---
from timm.models.vision_transformer import VisionTransformer
import timm # *** NEW ***
from timm.layers import DropPath
import time
from safetensors.torch import load_file # *** NEW: 导入safetensors的加载函数 ***


def calculate_median_pearson_evaluate(y_pred, y_true):
    """
    计算所有基因的Pearson相关系数（NaN值替换为0），并返回完整相关系数列表与其中位数
    
    参数:
        y_pred: 预测的RNA矩阵（shape: [n_cells, n_genes]），支持torch.Tensor或numpy.ndarray
        y_true: 真实的RNA矩阵（shape: [n_cells, n_genes]），支持torch.Tensor或numpy.ndarray
    
    返回:
        correlations: 所有基因的Pearson相关系数列表（NaN已替换为0，shape: [n_genes,]）
        median_corr: 相关系数的中位数（基于替换后的数据计算，方便快速评估整体性能）
    """
    # 1. 处理输入格式：若为torch张量，转为CPU上的numpy数组
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    
    # 2. 校验输入矩阵形状（确保细胞数、基因数一致，避免计算错误）
    if y_pred.shape != y_true.shape:
        raise ValueError(f"预测矩阵与真实矩阵形状不匹配！y_pred: {y_pred.shape}, y_true: {y_true.shape}")
    
    # 3. 逐个基因（按列）计算Pearson相关系数
    correlations = []
    n_genes = y_pred.shape[1]  # 基因总数（矩阵列数）
    for i in range(n_genes):
        # 提取第i个基因的预测值和真实值（按列取，对应单个基因的所有细胞表达量）
        pred_gene = y_pred[:, i]
        true_gene = y_true[:, i]
        
        # 计算Pearson相关系数（pearsonr返回值为：(相关系数, p值)，取第0个元素即相关系数）
        corr, _ = pearsonr(pred_gene, true_gene)
        correlations.append(corr)
    
    # 4. 将列表转为numpy数组，并将NaN值替换为0
    correlations = np.array(correlations)
    median_corr = np.median(correlations[~np.isnan(correlations)])
    correlations[np.isnan(correlations)] = 0  # 核心修改：NaN -> 0
    
    # 5. 计算替换后相关系数的中位数（保留原功能，方便快速评估）
    median_corr = np.median(correlations)
    
    # 6. 返回完整相关系数列表 + 中位数（主需为correlations，中位数作为辅助）
    return correlations, median_corr

import numpy as np
import torch
from scipy.stats import spearmanr  # 确保导入spearmanr
from sklearn.preprocessing import normalize
from sklearn.metrics import mean_squared_error
import warnings


def calculate_spearman_correlation_evaluate(pred_matrix, raw_matrix):
    """
    计算所有基因的Spearman相关系数（NaN值替换为0），并返回完整系数列表与其中位数
    
    参数:
        pred_matrix: 预测的RNA矩阵（shape: [n_cells, n_genes]），支持torch.Tensor或numpy.ndarray
        raw_matrix: 真实的RNA矩阵（shape: [n_cells, n_genes]），支持torch.Tensor或numpy.ndarray
    
    返回:
        all_correlations: 所有基因的Spearman相关系数列表（NaN已替换为0，shape: [n_genes,]）
        median_corr: 相关系数的中位数（基于替换后的数据计算，反映整体相关性水平）
    """
    # 1. 处理输入格式：torch张量 → CPU上的numpy数组
    if isinstance(pred_matrix, torch.Tensor):
        pred_matrix = pred_matrix.cpu().numpy()
    if isinstance(raw_matrix, torch.Tensor):
        raw_matrix = raw_matrix.cpu().numpy()

    # 2. 校验输入有效性：若矩阵为空（无细胞），返回全0列表和0中位数
    if pred_matrix.shape[0] == 0 or raw_matrix.shape[0] == 0:
        warnings.warn("输入矩阵为空（无细胞），返回全0相关系数")
        # 若矩阵无基因，返回空列表；否则返回与基因数匹配的全0列表
        n_genes = max(pred_matrix.shape[1], raw_matrix.shape[1]) if (pred_matrix.ndim >=2 and raw_matrix.ndim >=2) else 0
        all_correlations = np.zeros(n_genes)
        return all_correlations, 0.0
    
    # 3. 校验矩阵形状：确保细胞数、基因数一致（避免按列计算时错位）
    if pred_matrix.shape != raw_matrix.shape:
        raise ValueError(f"预测矩阵与真实矩阵形状不匹配！pred: {pred_matrix.shape}, raw: {raw_matrix.shape}")

    # 4. 逐个基因（按列）计算Spearman相关系数
    all_correlations = []
    n_genes = pred_matrix.shape[1]  # 基因总数（矩阵列数）
    for i in range(n_genes):
        # 提取第i个基因的所有细胞表达量（预测值+真实值）
        pred_gene = pred_matrix[:, i]
        raw_gene = raw_matrix[:, i]
        
        # 计算Spearman相关系数（返回：(相关系数, p值)，取第0个元素）
        corr, _ = spearmanr(pred_gene, raw_gene)
        all_correlations.append(corr)
    
    # 5. 处理NaN值：将NaN替换为0（如基因表达量全相同导致无法计算相关系数的情况）
    all_correlations = np.array(all_correlations)
    median_corr = np.median(all_correlations[~np.isnan(all_correlations)])
    all_correlations[np.isnan(all_correlations)] = 0  # 核心修改：NaN → 0
    
    # 6. 计算替换后相关系数的中位数
    median_corr = np.median(all_correlations)
    
    return all_correlations, median_corr




def calculate_mse_checked_evaluate(y_pred, y_true, target_sum=1e4, is_normalized=False):
    """
    计算预测矩阵与真实矩阵的MSE（支持预处理），返回每个基因的MSE列表和整体平均MSE
    
    参数:
        y_pred: 预测的RNA矩阵（shape: [n_cells, n_genes]），支持torch.Tensor或numpy.ndarray
        y_true: 真实的RNA矩阵（shape: [n_cells, n_genes]），支持torch.Tensor或numpy.ndarray
        target_sum: 归一化后的每行总和（仅当is_normalized=False时生效）
        is_normalized: 是否已对输入矩阵做过归一化+log1p预处理（True则跳过预处理）
    
    返回:
        per_gene_mse: 每个基因的MSE列表（shape: [n_genes,]，反映单个基因的预测误差）
        overall_mse: 整体MSE（所有细胞-基因对的平均误差，即原函数返回值，反映全局误差）
    """
    # 1. 处理输入格式：torch张量 → CPU上的numpy数组（detach避免计算图残留）
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()

    # 2. 校验输入形状：确保预测矩阵与真实矩阵维度一致
    if y_pred.shape != y_true.shape:
        raise ValueError(f"预测矩阵与真实矩阵形状不匹配！y_pred: {y_pred.shape}, y_true: {y_true.shape}")
    
    # 3. 复制数组：避免修改原始输入数据
    y_pred_processed = y_pred.copy()
    y_true_processed = y_true.copy()

    # 4. 预处理（仅当未归一化时执行：L1归一化→缩放至target_sum→log1p转换，减少数值偏差）
    if not is_normalized:
        # L1归一化（每行和为1）→ 缩放至target_sum（模拟单细胞数据的文库大小）
        y_true_processed = normalize(y_true_processed, norm='l1', axis=1) * target_sum
        y_pred_processed = normalize(y_pred_processed, norm='l1', axis=1) * target_sum
        # log1p转换（避免0值对MSE的影响，同时压缩数值范围）
        y_true_processed = np.log1p(y_true_processed)
        y_pred_processed = np.log1p(y_pred_processed)

    # 5. 计算每个基因的MSE（按列计算：每个基因的所有细胞误差）
    per_gene_mse = []
    n_genes = y_pred_processed.shape[1]
    for i in range(n_genes):
        # 提取第i个基因的预处理后表达量（预测值+真实值）
        pred_gene = y_pred_processed[:, i]
        true_gene = y_true_processed[:, i]
        # 计算单个基因的MSE
        gene_mse = mean_squared_error(true_gene, pred_gene)
        per_gene_mse.append(gene_mse)
    
    # 6. 计算整体MSE（所有细胞-基因对的平均误差，与原函数返回值一致）
    overall_mse = mean_squared_error(y_true_processed, y_pred_processed)
    
    # 转换为numpy数组（方便后续索引和计算）
    per_gene_mse = np.array(per_gene_mse)
    
    return per_gene_mse,overall_mse


local_weights_path = './model.safetensors' 
from model import *

# ======================================================================
# --- 5. 主执行程序 ---
# ======================================================================
import pandas as pd
if __name__ == '__main__':
    # --- 超参数 ---
    DEVICE = "cuda:2" if torch.cuda.is_available() else "cpu"
    BATCH_SIZE = 128 # Swin Transformer较大，如果显存不足可以适当减小
    LATENT_DIM = 128
    LEARNING_RATE = 1e-4
    EPOCHS = 1 #100 
    all_epochs = 100
    save_path = "/home/liuyinbo/qq/save_data/inner/"
    results_df = pd.DataFrame(columns=['Dataset', 'Method', 'TrainingTime(s)'])
    # *** MODIFIED: 损失函数权重，增加了 alignment_weight ***
    LOSS_WEIGHTS = {
        "kld_weight": 0.5,         # VAE的正则化项，建议使用KL退火，初始beta可以小一些
        "image_weight": 1.0,      # 图像重建损失权重
        "rna_weight": 1.0,         # RNA重建损失权重 (通常NLL值较大，作为基准)
        "alignment_weight": 0.5    # 新增的潜在空间对齐损失权重
    }

    print(f"Using device: {DEVICE}")
    
    method = 'STevs'

    datasets = [151507, 151508, 151509, 151510, 151669,151670, 151671, 151672, 151673, 151674, 151675, 151676,'a1', 'a2', 'p1','p2']
    # datasets = ['a1', 'a2', 'p1','p2']
    for dataset in datasets:
        
        H5AD_PATH = f'/home/liuyinbo/qq/data/adata_slice{dataset}.h5ad'
        Himg_PATH = f'/home/liuyinbo/qq/data/adata_h_img_{dataset}.h5ad'
        
        adata_h5 = sc.read_h5ad(H5AD_PATH)
        adata_img = sc.read_h5ad(Himg_PATH)
        adata_rna = adata_h5[:, adata_h5.var['mode'] == 'RNA'].copy()

        # 1. 准备数据
        train_loader, val_loader, test_loader, img_shape, rna_dim, spatial_dim,train_indices,val_dataset,test_indices= prepare_adata_loader(
            adata_img=adata_img, adata_rna=adata_rna,
            layer_key_img='rawX', shape_key_img='IMG_Shape', 
            layer_key_rna='rawX', spatial_key='spatial',
            batch_size=BATCH_SIZE
        )
        
        C, H, W = img_shape
        start_time = time.time() # 开始计时
        # 2. 初始化模型
        model = MultiModalVAE(
            input_channels=C, spatial_dim=spatial_dim,
            latent_dim=LATENT_DIM, img_size=H, rna_dim=rna_dim
        ).float()

        # 3. 训练模型
        # 注意: KL退火逻辑已在训练函数内部实现
        trained_model = train_multi_modal_vae(
            model=model, train_loader=train_loader, val_loader=val_loader,
            epochs=EPOCHS, learning_rate=LEARNING_RATE, device=DEVICE, **LOSS_WEIGHTS
        )
        end_time = time.time() # 结束计时
        total_time = end_time - start_time

        print(f"Total Training Time for {dataset}: {total_time:.2f} seconds")

        # 将结果添加到 DataFrame
        new_row = pd.DataFrame([{
            'Dataset': dataset,
            'Method': method,
            'TrainingTime(s)': round(total_time*all_epochs, 2),
        }])
        results_df = pd.concat([results_df, new_row], ignore_index=True)
    
    # 将结果保存到CSV文件
    output_csv_path = os.path.join(save_path, f'{method}_training_time.csv')
    results_df.to_csv(output_csv_path, index=False)
    print(f"All results saved to {output_csv_path}")
       