import os
import logging
import numpy as np
import pandas as pd
import torch
import networkx as nx
from tqdm import tqdm
import time
from statsmodels.tsa.stattools import grangercausalitytests
from joblib import Parallel, delayed
from config import *
import pickle
import gc
import warnings

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'dependency_graph.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 忽略 statsmodels 的特定警告
warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")

def get_top_correlations_batched(data_values, top_n, min_corr, batch_size=500):
    """
    分批次计算相关性矩阵，并提取每个变量的 Top-N 相关变量。
    使用矩阵乘法代替 np.corrcoef，避免生成巨大的稠密矩阵。
    """
    n_samples, n_series = data_values.shape
    potential_pairs = []
    
    logger.info(f"开始分批计算全局相关性 (Batch Size={batch_size}, Series={n_series})...")
    
    # 分块遍历所有变量作为 Source
    for start_idx in tqdm(range(0, n_series, batch_size), desc="Correlation Batch"):
        end_idx = min(start_idx + batch_size, n_series)
        
        # 取出当前批次的变量数据 (Time, Batch) -> 转置为 (Batch, Time)
        batch_data = data_values[:, start_idx:end_idx].T 
        
        # 矩阵乘法计算相关性: (Batch, Time) @ (Time, All_Series) -> (Batch, All_Series)
        # 结果是当前批次变量与所有变量的相关系数
        corr_batch = np.matmul(batch_data, data_values) / (n_samples - 1 if n_samples > 1 else 1)
        corr_batch = np.abs(corr_batch)
        
        # 处理当前批次中的每一行
        for i in range(end_idx - start_idx):
            global_row_idx = start_idx + i # 当前作为 Target 的变量索引
            
            # 将自身的相关性设为0，避免选自己
            corr_batch[i, global_row_idx] = 0
            
            row_corrs = corr_batch[i]
            
            # 1. 筛选大于阈值的索引
            valid_mask = row_corrs >= min_corr
            if not np.any(valid_mask):
                continue
                
            valid_indices = np.where(valid_mask)[0]
            valid_values = row_corrs[valid_indices]
            
            # 2. 如果满足条件的数量超过 Top-N，则取前 N 个
            if len(valid_values) > top_n:
                # 使用 argpartition 进行非完全排序，速度比 sort 快
                top_k_local_idx = np.argpartition(valid_values, -top_n)[-top_n:]
                final_indices = valid_indices[top_k_local_idx]
                final_values = valid_values[top_k_local_idx]
            else:
                final_indices = valid_indices
                final_values = valid_values
            
            # 3. 添加到候选列表
            for src_idx, val in zip(final_indices, final_values):
                potential_pairs.append((src_idx, global_row_idx, val))
        
        # 显式释放内存
        del batch_data, corr_batch
        # 定期 GC
        if start_idx % (batch_size * 5) == 0:
            gc.collect()
            
    return potential_pairs

def build_granger_network(data, maxlag=GRANGER_MAX_LAG, p_threshold=GRANGER_P_THRESHOLD, 
                         min_corr=MIN_CORRELATION, n_jobs=CAUSAL_N_JOBS, top_n_neighbors=20):
    """
    构建格兰杰因果网络
    """
    start_time = time.time()
    logger.info(f"开始构建格兰杰因果网络，数据形状: {data.shape}")
    
    # 创建有向图
    G = nx.DiGraph()
    
    # 获取时间序列数据的列
    columns = data.columns.tolist()
    num_series = len(columns)
    
    # 检查时间序列长度是否足够
    if len(data) < maxlag + 2:
        logger.warning(f"时间序列长度({len(data)})不足，无法进行Granger因果检验")
        return G
    
    # 重命名特殊变量列
    renamed_columns = {}
    for col in columns:
        if col.startswith('lai_hv_'):
            new_name = col.replace('lai_hv_', 'lai-hv_')
            renamed_columns[col] = new_name
        elif col.startswith('lai_lv_'):
            new_name = col.replace('lai_lv_', 'lai-lv_')
            renamed_columns[col] = new_name
    
    if renamed_columns:
        logger.info(f"重命名 {len(renamed_columns)} 个列以使用连字符替代下划线")
        data = data.rename(columns=renamed_columns)
        columns = data.columns.tolist()
        
    # 提取变量名
    var_names = set()
    for col in columns:
        parts = col.split('_')
        if len(parts) >= 2:
            var_name = parts[0]
            var_names.add(var_name)
    
    logger.info(f"识别到的变量类型: {var_names}")

    # --- 全局归一化 ---
    normalized_data = {}
    zero_std_cols = []

    for var in var_names:
        var_cols = [col for col in columns if col.split('_')[0] == var]
        if var_cols:
            var_all_data = np.concatenate([data[col].values for col in var_cols])
            var_mean = np.mean(var_all_data)
            var_std = np.std(var_all_data)
            
            if var_std == 0:
                zero_std_cols.extend(var_cols)
                for col in var_cols:
                    normalized_data[col] = data[col].values
            else:
                for col in var_cols:
                    normalized_data[col] = (data[col].values - var_mean) / var_std

    for col in columns:
        if col not in normalized_data:
            mean_val = np.mean(data[col])
            std_val = np.std(data[col])
            if std_val == 0:
                zero_std_cols.append(col)
                normalized_data[col] = data[col].values
            else:
                normalized_data[col] = (data[col].values - mean_val) / std_val

    data_normalized = pd.DataFrame(normalized_data, index=data.index)

    # 剔除标准差为零的列
    valid_cols = [c for c in columns if c not in zero_std_cols]
    if len(valid_cols) < 2:
        logger.warning("有效列少于2个，无法构建网络")
        return G
        
    if zero_std_cols:
        logger.warning(f"发现 {len(zero_std_cols)} 个列的标准差为零，这些列将不参与因果分析")

    # 获取纯数值矩阵 (Time, Features)
    data_values = data_normalized[valid_cols].values
    valid_col_indices = [columns.index(c) for c in valid_cols] 

    # --- 批次计算 Top-K 相关性 ---
    raw_potential_pairs = get_top_correlations_batched(
        data_values, 
        top_n=top_n_neighbors, 
        min_corr=min_corr, 
        batch_size=500
    )
    
    # 映射回原始列索引
    potential_pairs = []
    for src_local, tgt_local, corr in raw_potential_pairs:
        src_global = valid_col_indices[src_local]
        tgt_global = valid_col_indices[tgt_local]
        potential_pairs.append((src_global, tgt_global, corr))
    
    logger.info(f"筛选出 {len(potential_pairs)} 对潜在因果关系 (相关系数>={min_corr})")
    
    # 定义单个Granger测试函数
    def test_single_granger(source_idx, target_idx, correlation):
        source = columns[source_idx]
        target = columns[target_idx]
        try:
            pair_data = data[[target, source]]
            
            # 【修改】移除了 verbose=False 以消除 Warning
            # 如果 statsmodels 版本极老且仍输出信息，可以考虑使用 contextlib.redirect_stdout
            test_result = grangercausalitytests(pair_data, maxlag=maxlag)
            
            min_p = min(test_result[i][0]['ssr_ftest'][1] for i in range(1, maxlag+1))
            optimal_lag = min(range(1, maxlag+1), key=lambda i: test_result[i][0]['ssr_ftest'][1])
            
            if min_p < p_threshold:
                return (source, target, correlation, min_p, optimal_lag)
            return None
        except Exception:
            return None
    
    # 并行执行Granger因果检验
    logger.info(f"开始执行Granger因果检验，使用{n_jobs}个线程...")
    
    # 为避免并行中的输出混乱，有时也可以在这里做一些处理，但主要逻辑不变
    results = Parallel(n_jobs=n_jobs)(
        delayed(test_single_granger)(i, j, corr) 
        for i, j, corr in tqdm(potential_pairs, desc="Granger检验进度")
    )
    
    significant_edges = [edge for edge in results if edge is not None]
    
    for source, target, correlation, p_value, lag in significant_edges:
        G.add_edge(
            source, target, 
            weight=correlation, 
            p_value=p_value,
            lag=lag
        )
    
    elapsed_time = time.time() - start_time
    logger.info(f"Granger因果分析完成，用时:{elapsed_time:.1f}秒，发现{len(G.edges())}条显著因果边")
    
    return G

def build_multi_scale_causal_networks(time_series_data, basin_ids_dict, variables, n_jobs=CAUSAL_N_JOBS):
    """
    为不同尺度的流域构建因果网络
    """
    logger.info("开始构建多尺度因果网络...")
    
    causal_edges_dict = {}
    scales = ['fine', 'medium', 'coarse']
    
    for scale in scales:
        logger.info(f"处理{scale}尺度因果网络...")
        
        # 【修改】新增：检查该尺度是否存在于字典中
        if scale not in basin_ids_dict:
            logger.warning(f"警告: basin_ids_dict 中不存在 '{scale}' 尺度。将为该尺度创建空网络。")
            causal_edges_dict[scale] = (
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros((0,), dtype=torch.float)
            )
            continue

        basin_ids = basin_ids_dict[scale]
        
        # 提取该尺度的时间序列数据
        scale_data = time_series_data[time_series_data['watershed_id'].isin(basin_ids)]
        
        # 重塑数据
        pivoted_data = []
        for var in variables:
            for basin_id in basin_ids:
                basin_data = scale_data[scale_data['watershed_id'] == basin_id]
                if not basin_data.empty:
                    col_name = f"{var}_{basin_id}"
                    basin_var_series = basin_data.sort_values('time')[var]
                    if len(basin_var_series) > GRANGER_MAX_LAG + 2:
                        pivoted_data.append((col_name, basin_var_series.values))
        
        if pivoted_data:
            df = pd.DataFrame(dict(pivoted_data))
            if df.isnull().values.any():
                logger.warning(f"{scale}尺度数据存在NaN值，可能影响因果分析结果")
            
            G = build_granger_network(
                df, maxlag=GRANGER_MAX_LAG, 
                p_threshold=GRANGER_P_THRESHOLD,
                min_corr=MIN_CORRELATION,
                n_jobs=n_jobs
            )
            
            edge_index, edge_weight = network_to_edge_index_weight(G, variables, basin_ids)
            causal_edges_dict[scale] = (edge_index, edge_weight)
            logger.info(f"{scale}尺度因果网络: {edge_index.shape[1]}条边")
            
            with open(os.path.join(CAUSAL_NETWORK_DIR, f'{scale}_causal_network.gpickle'), 'wb') as f:
                pickle.dump(G, f)
        else:
            logger.warning(f"{scale}尺度数据为空或不足，创建空因果网络")
            causal_edges_dict[scale] = (
                torch.zeros((2, 0), dtype=torch.long),
                torch.zeros((0,), dtype=torch.float)
            )
    
    return causal_edges_dict

def network_to_edge_index_weight(G, variables, basin_ids):
    """
    将NetworkX图转换为PyTorch Geometric兼容的边索引和权重
    """
    # 创建映射字典
    var_basin_to_idx = {}
    for basin_idx, basin_id in enumerate(basin_ids):
        for var_idx, var in enumerate(variables):
            node_idx = basin_idx * len(variables) + var_idx
            var_basin_to_idx[f"{var}_{basin_id}"] = node_idx
    
    edge_index_list = []
    edge_weight_list = []
    
    for u, v, data in G.edges(data=True):
        if u in var_basin_to_idx and v in var_basin_to_idx:
            source_idx = var_basin_to_idx[u]
            target_idx = var_basin_to_idx[v]
            
            edge_index_list.append([source_idx, target_idx])
            edge_weight_list.append(data.get('weight', 0.5))
    
    if edge_index_list:
        edge_index = torch.tensor(edge_index_list, dtype=torch.long).t()
        edge_weight = torch.tensor(edge_weight_list, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_weight = torch.zeros((0,), dtype=torch.float)
    
    return edge_index, edge_weight

def visualize_causal_network(G, scale, output_dir=CAUSAL_NETWORK_DIR):
    """可视化因果网络"""
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 10))
        
        node_colors = []
        node_labels = {}
        
        for node in G.nodes():
            parts = node.split('_')
            var = parts[0]
            basin = '_'.join(parts[1:])
            
            if 'streamflow' in var: node_colors.append('blue')
            elif 'precipitation' in var: node_colors.append('green')
            elif 'temperature' in var: node_colors.append('red')
            elif 'humidity' in var: node_colors.append('purple')
            else: node_colors.append('gray')
            
            node_labels[node] = f"{var[:4]}_{basin}"
        
        edge_weights = [G[u][v]['weight'] * 2 for u, v in G.edges()]
        
        pos = nx.spring_layout(G, k=0.5, seed=42)
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=100, alpha=0.8)
        nx.draw_networkx_edges(G, pos, width=edge_weights, alpha=0.5, arrowsize=10)
        nx.draw_networkx_labels(G, pos, labels=node_labels, font_size=8)
        
        plt.title(f"{scale.capitalize()}尺度因果网络")
        plt.axis('off')
        
        output_path = os.path.join(output_dir, f'{scale}_causal_network.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"{scale}尺度因果网络可视化已保存至: {output_path}")
    
    except ImportError:
        logger.warning("缺少matplotlib库，无法生成因果网络可视化")
    except Exception as e:
        logger.error(f"生成因果网络可视化时出错: {str(e)}")