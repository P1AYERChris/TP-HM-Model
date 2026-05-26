import os
import logging
import numpy as np
import pandas as pd
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast  # 混合精度训练
from torch.cuda.amp import GradScaler
import time
import json
import sys
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from torchsummary import summary
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from config import *
from dataset import WatershedDataset, get_dataloaders
import gc
import ctypes
import functools
import psutil
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, record_function, ProfilerActivity
# 必须导入具体的层类用于指定切分策略
from model import GraphUNetDualTransformer, count_parameters, init_weights, HydrologicalLoss
# --- 【新增】：防止底層 C++ 分配器產生無限增長的內存碎片 ---
os.environ["MALLOC_ARENA_MAX"] = "1"
# --- 【新增】：防止 DDP 训练时的 CPU 线程爆炸导致心跳超时 ---
torch.set_num_threads(4)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'train.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 内存优化配置
def setup_memory_optimization():
    """设置内存优化"""
    if torch.cuda.is_available():
        # 启用内存缓存分配器
        torch.backends.cudnn.benchmark = True
        # 设置内存分配策略
        torch.cuda.empty_cache()
        logger.info("GPU内存优化已启用")

def log_gpu_cpu_mem(tag=""):
    pid = os.getpid()
    p = psutil.Process(pid)
    rss_gb = p.memory_info().rss / (1024**3)
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        alloc = torch.cuda.memory_allocated(dev) / (1024**3)
        reserv = torch.cuda.memory_reserved(dev) / (1024**3)
        peak = torch.cuda.max_memory_allocated(dev) / (1024**3)
        logger.info(f"[MEM {tag}] CPU RSS={rss_gb:.2f}GB | GPU alloc={alloc:.2f}GB, reserved={reserv:.2f}GB, peak={peak:.2f}GB")
    else:
        logger.info(f"[MEM {tag}] CPU RSS={rss_gb:.2f}GB (no CUDA)")

# 在工具函数区域新增分布式辅助函数（INSERT）
def ddp_is_enabled():
    return bool(globals().get('USE_DDP', True)) or getattr(__import__('config'), 'USE_DDP', True)

def ddp_world_size():
    try:
        return dist.get_world_size()
    except Exception:
        return 1

def ddp_rank():
    try:
        return dist.get_rank()
    except Exception:
        return 0

def ddp_local_rank():
    # torchrun 会提供 LOCAL_RANK
    return int(os.environ.get("LOCAL_RANK", 0))

def ddp_is_main():
    return ddp_rank() == 0

def ddp_init():
    if not ddp_is_enabled():
        return False
    if dist.is_available() and not dist.is_initialized():
        backend = getattr(__import__('config'), 'DDP_BACKEND', 'nccl')
        dist.init_process_group(backend=backend, init_method="env://")
        torch.cuda.set_device(ddp_local_rank())
        logger.info(f"[DDP] 初始化完成: rank={ddp_rank()}/{ddp_world_size()}, local_rank={ddp_local_rank()}")
        return True
    return False

def ddp_cleanup():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
        logger.info("[DDP] 已清理进程组")

def filter_network_data(edge_index, edge_attr, valid_node_indices, total_nodes):
    """
    根据有效节点索引过滤网络数据
    
    参数:
        edge_index: [2, num_edges] 边索引
        edge_attr: [num_edges, attr_dim] 边属性  
        valid_node_indices: 有效节点索引列表
        total_nodes: 原始总节点数
        
    返回:
        filtered_edge_index: 过滤后的边索引
        filtered_edge_attr: 过滤后的边属性
        node_mapping: 新旧索引映射字典
    """
    if edge_index.size(1) == 0:
        return edge_index, edge_attr, {}
    
    # 创建旧索引到新索引的映射
    node_mapping = {old_idx: new_idx for new_idx, old_idx in enumerate(valid_node_indices)}
    
    # 过滤边：只保留两端都是有效节点的边
    valid_edges = []
    valid_attrs = []
    
    for i in range(edge_index.size(1)):
        source = edge_index[0, i].item()
        target = edge_index[1, i].item()
        
        if source in node_mapping and target in node_mapping:
            new_source = node_mapping[source]
            new_target = node_mapping[target]
            valid_edges.append([new_source, new_target])
            if edge_attr.size(0) > 0:
                valid_attrs.append(edge_attr[i])
    
    # 转换为张量
    if valid_edges:
        filtered_edge_index = torch.tensor(valid_edges, dtype=torch.long).t()
        if valid_attrs:
            filtered_edge_attr = torch.stack(valid_attrs)
        else:
            filtered_edge_attr = torch.zeros((len(valid_edges), edge_attr.size(1)), dtype=torch.float)
    else:
        filtered_edge_index = torch.zeros((2, 0), dtype=torch.long)
        filtered_edge_attr = torch.zeros((0, edge_attr.size(1) if edge_attr.size(0) > 0 else 1), dtype=torch.float)
    
    logger.info(f"网络过滤: {edge_index.size(1)} -> {filtered_edge_index.size(1)} 条边")
    return filtered_edge_index, filtered_edge_attr, node_mapping

# [修改] 引入 Top-K 剪枝逻辑的过滤函数
def filter_causal_network_data(edge_index, edge_weight, valid_basin_ids, all_basin_ids, variables):
    """
    根据有效流域ID过滤因果网络数据，并执行 Top-K 剪枝
    """
    if edge_index.size(1) == 0:
        return edge_index, edge_weight
    
    logger.info(f"原始因果边数量: {edge_index.size(1)}")

    # 1. 获取 Top-K 参数
    top_k = getattr(__import__('config'), 'CAUSAL_TOP_K', 15)
    
    # 2. 创建有效节点映射
    valid_nodes = set()
    for basin_id in valid_basin_ids:
        if basin_id in all_basin_ids:
            original_basin_idx = all_basin_ids.index(basin_id)
            for var_idx, var in enumerate(variables):
                node_idx = original_basin_idx * len(variables) + var_idx
                valid_nodes.add(node_idx)
    
    # 3. 第一轮过滤：只保留有效节点之间的边
    # 为了速度，转为 numpy 处理
    src_np = edge_index[0].numpy()
    dst_np = edge_index[1].numpy()
    w_np = edge_weight.numpy()
    
    # 制作掩码
    # 注意：如果节点数非常多，这里可以用 dict 优化，或者假设 indices 是连续的
    # 这里采用 set 查找，速度尚可
    mask = np.array([s in valid_nodes and t in valid_nodes for s, t in zip(src_np, dst_np)])
    
    src_filtered = src_np[mask]
    dst_filtered = dst_np[mask]
    w_filtered = w_np[mask]
    
    logger.info(f"有效节点过滤后边数量: {len(w_filtered)}")

    # 4. 第二轮过滤：Top-K 剪枝 (解决计算图过大问题的核心)
    # 我们需要对每个目标节点 (dst)，只保留权重最大的 K 条入边
    
    # 构建 DataFrame 方便排序
    df_edges = pd.DataFrame({'src': src_filtered, 'dst': dst_filtered, 'w': w_filtered})
    
    # 按 dst 分组，按 w 降序排列，取前 K 个
    # 注意：因果图通常是有向的。如果是 GNN 聚合，通常看入边。
    df_topk = df_edges.sort_values(['dst', 'w'], ascending=[True, False]).groupby('dst').head(top_k)
    
    logger.info(f"Top-{top_k} 剪枝后边数量: {len(df_topk)} (大幅减少计算量)")
    
    # 转换为 Tensor
    final_src = torch.from_numpy(df_topk['src'].values).long()
    final_dst = torch.from_numpy(df_topk['dst'].values).long()
    final_w = torch.from_numpy(df_topk['w'].values).float()
    
    filtered_edge_index = torch.stack([final_src, final_dst], dim=0)
    
    return filtered_edge_index, final_w

def load_and_filter_data():
    """
    加载所有预处理数据并进行网络清洗
    
    返回:
        scale_data: 包含三个尺度清洗后数据的字典
        time_series_data: 时序数据字典
        variables: 变量列表
    """
    logger.info("开始加载和清洗数据...")
    
    scale_data = {}
    time_series_data = {}
    
    # 加载变量列表
    variables = VARIABLES
    
    for scale in SCALES:
        logger.info(f"处理{scale}尺度数据...")
        
        try:
            # 1. 加载有效流域ID
            valid_basin_ids_path = os.path.join(PROCESSED_DATA_DIR, f'{scale}_valid_basin_ids.json')
            with open(valid_basin_ids_path, 'r') as f:
                valid_basin_ids = json.load(f)
            
            # 2. 加载原始流域ID和索引映射
            basin_ids_path = os.path.join(PROCESSED_DATA_DIR, f'{scale}_basin_ids.json')
            with open(basin_ids_path, 'r') as f:
                all_basin_ids = json.load(f)
            
            # 3. 创建有效节点索引列表
            valid_node_indices = []
            for basin_id in valid_basin_ids:
                if basin_id in all_basin_ids:
                    valid_node_indices.append(all_basin_ids.index(basin_id))
            
            logger.info(f"{scale}尺度: {len(valid_basin_ids)}/{len(all_basin_ids)} 个有效流域")
            
            # 4. 加载和过滤河流网络
            river_edge_index = torch.load(os.path.join(RIVER_NETWORK_DIR, f'{scale}_river_edge_index.pt'),weights_only=True)
            river_edge_attr = torch.load(os.path.join(RIVER_NETWORK_DIR, f'{scale}_river_edge_attr.pt'),weights_only=True)
            
            filtered_river_edge_index, filtered_river_edge_attr, node_mapping = filter_network_data(
                river_edge_index, river_edge_attr, valid_node_indices, len(all_basin_ids)
            )
            
            # 5. 加载和过滤因果网络
            causal_edge_index_path = os.path.join(CAUSAL_NETWORK_DIR, f'{scale}_causal_edge_index.pt')
            causal_edge_weight_path = os.path.join(CAUSAL_NETWORK_DIR, f'{scale}_causal_edge_weight.pt')
            
            if os.path.exists(causal_edge_index_path) and os.path.exists(causal_edge_weight_path):
                causal_edge_index = torch.load(causal_edge_index_path,weights_only=True)
                causal_edge_weight = torch.load(causal_edge_weight_path,weights_only=True)
                
                filtered_causal_edge_index, filtered_causal_edge_weight = filter_causal_network_data(
                    causal_edge_index, causal_edge_weight, valid_basin_ids, all_basin_ids,variables
                )
            else:
                logger.warning(f"{scale}尺度因果网络文件不存在，创建空网络")
                filtered_causal_edge_index = torch.zeros((2, 0), dtype=torch.long)
                filtered_causal_edge_weight = torch.zeros((0,), dtype=torch.float)
            
            # 6. 加载时序数据
            if scale == 'fine':
                logger.info(f"{scale} 尺度: 正在将 Memmap 数据全量读入内存并重构为 DataFrame...")
                memmap_meta_path = os.path.join(PROCESSED_DATA_DIR, 'fine_matrix_meta.pt')
                
                # 加载元数据
                meta = torch.load(memmap_meta_path)
                
                # 【修复】忽略元数据中的旧路径，使用当前环境的路径
                # 假设 npy 文件就在 PROCESSED_DATA_DIR 下，且文件名就是 fine_data_matrix.npy
                current_npy_path = os.path.join(PROCESSED_DATA_DIR, 'fine_data_matrix.npy')
                
                # 双重保险：如果上面找不到，尝试用 meta 里记录的文件名拼接
                if not os.path.exists(current_npy_path):
                    current_npy_path = os.path.join(PROCESSED_DATA_DIR, os.path.basename(meta['path']))
                    logger.info(f"修正 Memmap 读取路径: {current_npy_path}")

                # 读取数据到内存
                raw_data = np.array(np.memmap(current_npy_path, dtype=meta['dtype'], mode='r', shape=meta['shape']))
                
                # 重构 DataFrame (T, N, V) -> Long Format
                n_times, n_nodes, n_vars = raw_data.shape
                # 构建索引
                ids_tiled = np.tile(meta['sorted_fine_ids'], n_times)
                # 展平数据
                df_reconstructed = pd.DataFrame(raw_data.reshape(-1, n_vars), columns=meta['variables'])
                
                # 【神级优化：将8分钟缩短到1秒】先解析少量的唯一时间，再进行复制！
                unique_times_dt = pd.to_datetime(meta['sorted_times']) 
                df_reconstructed['time'] = np.repeat(unique_times_dt, n_nodes)
                
                df_reconstructed['watershed_id'] = ids_tiled
                
                time_series_data[scale] = df_reconstructed
                del raw_data
                gc.collect()
            else:
                # Medium / Coarse 依然读取 CSV
                time_series_path = os.path.join(PROCESSED_DATA_DIR, f'{scale}_time_series.csv')
                time_series_data[scale] = pd.read_csv(time_series_path)
            
            # 7. 保存清洗后的数据
            scale_data[scale] = {
                'valid_basin_ids': valid_basin_ids,
                'river_edge_index': filtered_river_edge_index,
                'river_edge_attr': filtered_river_edge_attr,
                'causal_edge_index': filtered_causal_edge_index,
                'causal_edge_weight': filtered_causal_edge_weight,
                'num_nodes': len(valid_basin_ids)
            }
            
            logger.info(f"{scale}尺度数据加载完成: {len(valid_basin_ids)}个节点, "
                       f"{filtered_river_edge_index.size(1)}条河流边, "
                       f"{filtered_causal_edge_index.size(1)}条因果边")
                       
        except Exception as e:
            logger.error(f"处理{scale}尺度数据时出错: {str(e)}")
            raise
    
    return scale_data, time_series_data, variables

def create_multi_scale_dataloaders(time_series_data, scale_data, variables):
    """
    为三个尺度创建数据加载器 (兼容 Memmap)
    """
    logger.info("创建多尺度数据加载器...")
    
    dataloaders = {}
    
    for scale in SCALES:
        logger.info(f"创建{scale}尺度数据加载器...")
        
        basin_ids = scale_data[scale]['valid_basin_ids']
        
        # 关键修改：判断是否使用 Memmap
        df = time_series_data.get(scale)
        memmap_path = None 
        
        if scale == 'fine':
            logger.info(f"Fine 尺度使用内存中已归一化的数据 (Rows: {len(df)})")
        
        if df is None and memmap_path is None:
            logger.warning(f"{scale} 尺度无数据，跳过 DataLoader 创建")
            continue

        train_loader, val_loader, test_loader = get_dataloaders(
            data_df=df,
            basin_ids=basin_ids,
            variables=variables, 
            input_time_steps=INPUT_TIME_STEPS, 
            forecast_horizon=FORECAST_HORIZON,
            batch_size=BATCH_SIZE,
            num_workers=4,
            stride=1,
            memmap_meta_path=memmap_path # 传入元数据路径
        )
        
        dataloaders[scale] = {
            'train': train_loader,
            'val': val_loader,
            'test': test_loader
        }
    
    return dataloaders

def filter_watershed_hierarchy(watershed_hierarchy, scale_data):
    """
    根据有效流域过滤流域层次结构
    
    参数:
        watershed_hierarchy: 原始层次结构映射列表
        scale_data: 包含各尺度有效流域数据的字典
    
    返回:
        filtered_hierarchy: 过滤后的层次结构映射列表
    """
    filtered_hierarchy = []
    
    # 为每个层次映射创建索引转换
    for level_idx, hierarchy_mapping in enumerate(watershed_hierarchy):
        # 确定当前层级的尺度名称
        if level_idx == 0:  # fine -> medium
            fine_scale, coarse_scale = 'fine', 'medium'
        else:  # medium -> coarse  
            fine_scale, coarse_scale = 'medium', 'coarse'
        
        # 获取有效流域数量
        num_fine_nodes = scale_data[fine_scale]['num_nodes']
        num_coarse_nodes = scale_data[coarse_scale]['num_nodes']
        
        # 创建过滤后的映射
        filtered_mapping = {}
        
        for coarse_idx, fine_indices in hierarchy_mapping.items():
            # 只保留在有效范围内的索引
            if coarse_idx < num_coarse_nodes:
                valid_fine_indices = [idx for idx in fine_indices if idx < num_fine_nodes]
                if valid_fine_indices:  # 只保留非空映射
                    filtered_mapping[coarse_idx] = valid_fine_indices
        
        filtered_hierarchy.append(filtered_mapping)
        logger.info(f"层次{level_idx}: 过滤前{len(hierarchy_mapping)}个映射, 过滤后{len(filtered_mapping)}个映射")
    
    return filtered_hierarchy

# ========== 新增：变量变换的前向/逆向工具 ==========
def _forward_transform(arr: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log1p":
        # 安全处理：小于0的值先截断到0（降水等应为非负）
        return np.log1p(np.clip(arr, a_min=0.0, a_max=None))
    elif transform == "sqrt":
        return np.sqrt(np.clip(arr, a_min=0.0, a_max=None))
    elif transform == "none" or transform is None:
        return arr
    else:
        # 未知策略，回退不变换
        return arr

def _inverse_transform(arr: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log1p":
        out = np.expm1(arr)
        # 逆变换后再做一次非负截断，避免数值误差导致的极小负值
        return np.clip(out, a_min=0.0, a_max=None)
    elif transform == "sqrt":
        out = arr ** 2
        return np.clip(out, a_min=0.0, a_max=None)
    elif transform == "none" or transform is None:
        return arr
    else:
        return arr
    
def create_scalers_and_normalize_data(time_series_data, variables):
    """
    创建数据MinMax归一化器并归一化数据（支持每变量可逆变换）
    返回:
        normalized_data: 各尺度归一化后的 DataFrame 字典
        scalers: 包含每变量的变换类型、min、max 的字典
    """
    logger.info("开始数据变换 + MinMax 归一化...")

    normalized_data = {}
    scalers = {}

    # 变换策略表（如变量不在表中，默认 none）
    var2tfm = {v: VARIABLE_TRANSFORMS.get(v, "none") for v in variables}

    for scale in SCALES:
        logger.info(f"{scale} 尺度：按变量应用变换并拟合 MinMax（仅训练段）...")
        df = time_series_data[scale]
        scalers[scale] = {}
        normalized_df = df

        # 获取训练段索引（沿用你现有逻辑：前 TRAIN_RATIO 的时间行）
        total_len = len(df)
        train_len = int(total_len * TRAIN_RATIO)
        # 注意：这里的切分是按行；如果你希望按时间唯一值切分，可改成按 unique time 切
        df_train = df.iloc[:train_len]

        for var in variables:
            if var not in df.columns:
                logger.warning(f"{scale} 尺度 {var}: 列不存在，跳过")
                continue

            tfm = var2tfm[var]

            # 前向变换（全量数据都要变换，以便后续统一用同一套 min/max 归一化）
            col_all = df[var].to_numpy(dtype=np.float64)
            col_all_t = _forward_transform(col_all, tfm)

            # 仅在训练段拟合 Min/Max（在变换空间）
            col_train = df_train[var].to_numpy(dtype=np.float64)
            col_train_t = _forward_transform(col_train, tfm)

            # 处理全常数/无效情况
            valid_train = col_train_t[~np.isnan(col_train_t) & ~np.isinf(col_train_t)]
            if valid_train.size == 0:
                min_val, max_val = 0.0, 1.0
                logger.warning(f"{scale} 尺度 {var}: 训练段无有效值，使用默认 min/max=0/1")
            else:
                min_val = float(np.nanmin(valid_train))
                max_val = float(np.nanmax(valid_train))
                if not np.isfinite(min_val) or not np.isfinite(max_val) or max_val <= min_val:
                    # 退化为单位范围
                    max_val = min_val + 1.0
                    logger.warning(f"{scale} 尺度 {var}: 训练段范围退化，调整为 [min, min+1]")

            # MinMax 到 [0,1]，可选 clip
            denom = (max_val - min_val)
            norm_all = (col_all_t - min_val) / denom
            # 建议剪裁，避免极端值穿出太多
            norm_all = np.clip(norm_all, 0.0, 1.0)

            normalized_df[var] = norm_all.astype(np.float32)

            # 保存 scaler 元信息（供反变换）
            scalers[scale][var] = {
                "transform": tfm,
                "min": min_val,
                "max": max_val
            }

            # 记录统计
            logger.info(f"{scale} 尺度 {var}: transform={tfm}, "
                        f"train_min={min_val:.4f}, train_max={max_val:.4f}")

        normalized_data[scale] = normalized_df

    # 保存归一化器（含变换类型）
    scalers_path = os.path.join(PROCESSED_DATA_DIR, 'data_scalers.json')
    with open(scalers_path, 'w') as f:
        json.dump(scalers, f, indent=2, default=str)

    logger.info("数据变换 + MinMax 归一化完成")
    return normalized_data, scalers

def inverse_transform_predictions(predictions, scalers, variables, basin_ids=None, scale='fine'):
    """
    将模型输出反变换回原始物理量尺度。
    支持全局(global)和分组(grouped)归一化器。
    
    参数:
        basin_ids: (可选) 流域ID列表，当存在分组归一化变量时必需。
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()

    preds = np.array(predictions, dtype=np.float64, copy=True)
    preds = np.clip(np.nan_to_num(preds), 0.0, 1.0)
    out = preds.copy()
    
    num_basins = preds.shape[1]
    if basin_ids is not None and num_basins != len(basin_ids):
        # 考虑到DDP下数据可能会不均匀，将此处的致命错误改为警告
        logger.warning(f"预测结果的流域数量({num_basins})与提供的basin_ids列表长度({len(basin_ids)})不匹配。")

    for i_var, var in enumerate(variables):
        scaler_info = scalers.get(scale, {}).get(var)
        if not scaler_info: continue

        tfm = scaler_info.get("transform", "none")
        scaler_type = scaler_info.get("type", "global") # 默认为全局

        if scaler_type == "grouped":
            if basin_ids is None:
                raise ValueError(f"变量 '{var}' 使用了分组归一化, 但未提供 'basin_ids' 用于反变换。")
            
            for i_basin in range(num_basins):
                basin_id = basin_ids[i_basin]
                basin_params = scaler_info["params"].get(str(basin_id)) or scaler_info["params"].get(int(basin_id))
                
                if basin_params:
                    min_val, max_val = basin_params['min'], basin_params['max']
                    denom = max_val - min_val if max_val > min_val else 1.0
                    tspace = out[:, i_basin, i_var, :] * denom + min_val
                    out[:, i_basin, i_var, :] = _inverse_transform(tspace, tfm)
                else:
                    logger.warning(f"无法为流域 {basin_id} 找到分组归一化参数，变量 {var} 反变换可能不准确。")
        
        else: # 全局归一化
            min_val = scaler_info.get('min', 0.0)
            max_val = scaler_info.get('max', 1.0)
            denom = max_val - min_val if max_val > min_val else 1.0
            tspace = out[:, :, i_var, :] * denom + min_val
            out[:, :, i_var, :] = _inverse_transform(tspace, tfm)

    return np.nan_to_num(out, nan=0.0, posinf=1e9, neginf=-1e9)

def calculate_metrics_all_features_denormalized(predictions, targets, scalers, variables, basin_ids=None, scale='fine'):
    """
    计算反归一化后的评估指标。
    
    参数:
        basin_ids: (可选) 流域ID列表，传递给反变换函数。
    """
    # 反归一化预测和目标，并将 basin_ids 传递下去
    denorm_predictions = inverse_transform_predictions(predictions, scalers, variables, basin_ids, scale)
    denorm_targets = inverse_transform_predictions(targets, scalers, variables, basin_ids, scale)
    
    num_features = denorm_predictions.shape[2]
    feature_metrics = {}
    
    # 计算整体指标（反归一化后）
    y_true_flat = denorm_targets.flatten()
    y_pred_flat = denorm_predictions.flatten()
    
    mask = ~(np.isnan(y_true_flat) | np.isnan(y_pred_flat))
    y_true_clean = y_true_flat[mask]
    y_pred_clean = y_pred_flat[mask]
    
    if len(y_true_clean) == 0:
        overall_metrics = {'mse': float('inf'), 'mae': float('inf'), 'r2': 0.0}
    else:
        overall_metrics = {
            'mse': mean_squared_error(y_true_clean, y_pred_clean),
            'mae': mean_absolute_error(y_true_clean, y_pred_clean),
            'r2': r2_score(y_true_clean, y_pred_clean)
        }
    
    # 计算每个特征的指标（反归一化后）
    for i in range(num_features):
        feature_pred = denorm_predictions[:, :, i, :].flatten()
        feature_target = denorm_targets[:, :, i, :].flatten()
        
        mask = ~(np.isnan(feature_target) | np.isnan(feature_pred))
        feature_target_clean = feature_target[mask]
        feature_pred_clean = feature_pred[mask]
        
        if len(feature_target_clean) == 0:
            feature_metrics[f'feature_{i}'] = {'mse': float('inf'), 'mae': float('inf'), 'r2': 0.0}
        else:
            feature_metrics[f'feature_{i}'] = {
                'mse': mean_squared_error(feature_target_clean, feature_pred_clean),
                'mae': mean_absolute_error(feature_target_clean, feature_pred_clean),
                'r2': r2_score(feature_target_clean, feature_pred_clean)
            }
    
    return {
        'overall': overall_metrics,
        'features': feature_metrics
    }

def calculate_metrics_normalized(predictions, targets):
    """
    在归一化空间计算评估指标
    
    参数:
        predictions: 归一化的预测结果 [num_samples, num_basins, num_features, forecast_horizon]
        targets: 归一化的目标结果 [num_samples, num_basins, num_features, forecast_horizon]
        
    返回:
        metrics: 包含整体和分特征指标的字典
    """
    num_features = predictions.shape[2]
    feature_metrics = {}
    
    # 计算整体指标（归一化空间）
    y_true_flat = targets.flatten()
    y_pred_flat = predictions.flatten()
    
    # 移除NaN值
    mask = ~(np.isnan(y_true_flat) | np.isnan(y_pred_flat))
    y_true_clean = y_true_flat[mask]
    y_pred_clean = y_pred_flat[mask]
    
    if len(y_true_clean) == 0:
        overall_metrics = {'mse': float('inf'), 'mae': float('inf'), 'r2': 0.0}
    else:
        overall_metrics = {
            'mse': mean_squared_error(y_true_clean, y_pred_clean),
            'mae': mean_absolute_error(y_true_clean, y_pred_clean),
            'r2': r2_score(y_true_clean, y_pred_clean)
        }
    
    # 计算每个特征的指标（归一化空间）
    for i in range(num_features):
        feature_pred = predictions[:, :, i, :].flatten()
        feature_target = targets[:, :, i, :].flatten()
        
        # 移除NaN值
        mask = ~(np.isnan(feature_target) | np.isnan(feature_pred))
        feature_target_clean = feature_target[mask]
        feature_pred_clean = feature_pred[mask]
        
        if len(feature_target_clean) == 0:
            feature_metrics[f'feature_{i}'] = {'mse': float('inf'), 'mae': float('inf'), 'r2': 0.0}
        else:
            feature_metrics[f'feature_{i}'] = {
                'mse': mean_squared_error(feature_target_clean, feature_pred_clean),
                'mae': mean_absolute_error(feature_target_clean, feature_pred_clean),
                'r2': r2_score(feature_target_clean, feature_pred_clean)
            }
    
    return {
        'overall': overall_metrics,
        'features': feature_metrics
    }

def check_and_fix_nan_in_model(model, device):
    """
    检查模型参数中是否有NaN值并尝试修复
    """
    logger.info("检查模型参数中的NaN值...")
    nan_found = False
    
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            logger.error(f"参数 {name} 包含NaN值")
            nan_found = True
            # 尝试修复：将NaN替换为0
            param.data[torch.isnan(param.data)] = 0.0
            logger.info(f"已将参数 {name} 中的NaN值替换为0")
    
    if not nan_found:
        logger.info("模型参数中没有发现NaN值")
    
    return nan_found

def check_gradients_detailed(model, batch_idx, stage="training"):
    """
    详细检查模型梯度，定位NaN/Inf的来源
    
    参数:
        model: 模型
        batch_idx: 批次索引
        stage: 检查阶段（"training" 或 "validation"）
    """
    logger.info(f"=== {stage}阶段 - Batch {batch_idx} 梯度检查 ===")
    
    total_params = 0
    nan_grads = 0
    inf_grads = 0
    large_grads = 0
    
    for name, param in model.named_parameters():
        total_params += 1
        
        if param.grad is not None:
            grad = param.grad.data
            
            # 检查NaN
            if torch.isnan(grad).any():
                nan_grads += 1
                nan_indices = torch.where(torch.isnan(grad))
                #logger.error(f"参数 {name} 的梯度包含NaN，位置: {nan_indices}")
                logger.error(f"参数形状: {grad.shape}, 参数范数: {param.data.norm().item():.6f}")
                
                # 检查对应的参数值
                param_data = param.data
                if torch.isnan(param_data).any():
                    logger.error(f"参数 {name} 本身也包含NaN值!")
                
            # 检查Inf
            elif torch.isinf(grad).any():
                inf_grads += 1
                inf_indices = torch.where(torch.isinf(grad))
                #logger.error(f"参数 {name} 的梯度包含Inf，位置: {inf_indices}")
                logger.error(f"参数形状: {grad.shape}, 参数范数: {param.data.norm().item():.6f}")
                
            # 检查过大的梯度
            elif grad.norm().item() > 100.0:
                large_grads += 1
                #logger.warning(f"参数 {name} 的梯度范数过大: {grad.norm().item():.6f}")
                
            # 记录正常梯度的统计信息
            else:
                grad_norm = grad.norm().item()
                if grad_norm > 10.0:  # 记录较大的梯度
                    logger.info(f"参数 {name} 梯度范数: {grad_norm:.6f}")
        else:
            logger.warning(f"参数 {name} 没有梯度")
    
    logger.info(f"梯度检查结果: 总参数={total_params}, NaN梯度={nan_grads}, Inf梯度={inf_grads}, 过大梯度={large_grads}")
    
    return nan_grads > 0 or inf_grads > 0

def check_tensor_stability(tensor, name, stage="", batch_idx=0):
    """
    检查张量的数值稳定性
    
    参数:
        tensor: 要检查的张量
        name: 张量名称
        stage: 检查阶段
        batch_idx: 批次索引
    """
    if tensor is None:
        logger.warning(f"{stage} - {name}: 张量为None")
        return False
    
    if torch.isnan(tensor).any():
        nan_count = torch.isnan(tensor).sum().item()
        nan_ratio = nan_count / tensor.numel()
        logger.error(f"{stage} - {name}: 包含NaN值! 数量: {nan_count}/{tensor.numel()} ({nan_ratio:.2%})")
        return False
    
    if torch.isinf(tensor).any():
        inf_count = torch.isinf(tensor).sum().item()
        inf_ratio = inf_count / tensor.numel()
        logger.error(f"{stage} - {name}: 包含Inf值! 数量: {inf_count}/{tensor.numel()} ({inf_ratio:.2%})")
        return False
    
    # 检查数值范围
    tensor_min = tensor.min().item()
    tensor_max = tensor.max().item()
    tensor_mean = tensor.mean().item()
    tensor_std = tensor.std().item()
    
    if abs(tensor_max) > 1000 or abs(tensor_min) > 1000:
        logger.warning(f"{stage} - {name}: 数值范围过大 [{tensor_min:.6f}, {tensor_max:.6f}]")
    
    if tensor_std > 100:
        logger.warning(f"{stage} - {name}: 标准差过大 {tensor_std:.6f}")
    
    logger.info(f"{stage} - {name}: 形状={tensor.shape}, 范围=[{tensor_min:.6f}, {tensor_max:.6f}], 均值={tensor_mean:.6f}, 标准差={tensor_std:.6f}")
    
    return True

def debug_model_outputs(model, batch_x, multi_scale_graph_data, device):
    """
    调试模型各层的输出，找出NaN的来源
    """
    logger.info("开始调试模型输出...")
    
    # 检查输入数据
    logger.info(f"输入数据形状: {batch_x.shape}")
    logger.info(f"输入数据范围: [{batch_x.min().item():.6f}, {batch_x.max().item():.6f}]")
    
    # 检查图数据
    for scale_name, graph_data in multi_scale_graph_data.items():
        logger.info(f"{scale_name}尺度图数据:")
        for key, value in graph_data.items():
            if isinstance(value, torch.Tensor):
                logger.info(f"  {key}: 形状={value.shape}, 范围=[{value.min().item():.6f}, {value.max().item():.6f}]")
                if torch.isnan(value).any():
                    logger.error(f"  {key} 包含NaN值!")
                if torch.isinf(value).any():
                    logger.error(f"  {key} 包含Inf值!")
    
    # 尝试逐层前向传播来定位问题
    model.eval()
    with torch.no_grad():
        try:
            # 这里可以添加模型内部的调试代码
            # 如果模型有中间层输出，可以在这里检查
            logger.info("模型前向传播完成")
        except Exception as e:
            logger.error(f"模型前向传播出错: {str(e)}")
            raise

def check_input_projection(model, batch_x, device):
    """详细检查输入投影层的数值稳定性"""
    logger.info("=== 输入投影层检查 ===")
    
    # 检查输入
    logger.info(f"输入batch_x: 形状={batch_x.shape}, 范围=[{batch_x.min():.6f}, {batch_x.max():.6f}]")
    
    # 检查投影层结构
    input_projection = model.input_projection
    logger.info(f"输入投影层类型: {type(input_projection)}")
    
    if isinstance(input_projection, nn.Sequential):
        # 如果是Sequential，检查其中的Linear层
        logger.info(f"Sequential包含 {len(input_projection)} 个子模块")
        
        # 找到第一个Linear层
        first_linear = None
        for i, module in enumerate(input_projection):
            if isinstance(module, nn.Linear):
                first_linear = module
                logger.info(f"找到第{i+1}个Linear层: {module}")
                break
        
        if first_linear is not None:
            proj_weight = first_linear.weight
            proj_bias = first_linear.bias
        else:
            logger.error("在Sequential中未找到Linear层")
            return None
    else:
        # 如果是单个Linear层
        proj_weight = input_projection.weight
        proj_bias = input_projection.bias
    
    logger.info(f"投影权重: 形状={proj_weight.shape}, 范围=[{proj_weight.min():.6f}, {proj_weight.max():.6f}]")
    logger.info(f"投影偏置: 形状={proj_bias.shape}, 范围=[{proj_bias.min():.6f}, {proj_bias.max():.6f}]")
    
    # 手动计算投影结果 - 按照模型的实际处理方式
    with torch.no_grad():
        # 按照模型的处理方式：先permute，再投影
        batch_size, num_nodes, num_features, time_steps = batch_x.shape
        
        # 步骤1: permute到 [batch, nodes, time_steps, features]
        x_permuted = batch_x.permute(0, 1, 3, 2)  # [batch_size, num_nodes, time_steps, num_features]
        logger.info(f"permute后: 形状={x_permuted.shape}")
        
        # 步骤2: 使用输入投影层
        projected = input_projection(x_permuted)  # [batch_size, num_nodes, time_steps, hidden_dim]
        logger.info(f"投影后: 形状={projected.shape}")
        
        # 步骤3: 再permute回 [batch, nodes, hidden_dim, time_steps]
        projected_final = projected.permute(0, 1, 3, 2)  # [batch_size, num_nodes, hidden_dim, time_steps]
        logger.info(f"最终形状: 形状={projected_final.shape}")
        
        logger.info(f"投影输出: 范围=[{projected_final.min():.6f}, {projected_final.max():.6f}]")
        logger.info(f"投影输出统计: 均值={projected_final.mean():.6f}, 标准差={projected_final.std():.6f}")
        
        # 检查是否有异常值
        if torch.isnan(projected_final).any():
            logger.error("投影输出包含NaN!")
        if torch.isinf(projected_final).any():
            logger.error("投影输出包含Inf!")
        if projected_final.abs().max() > 100:
            logger.error(f"投影输出数值过大: {projected_final.abs().max():.6f}")
    
    return projected_final

def check_input_projection_gradients(model):
    """检查输入投影层的梯度"""
    input_projection = model.input_projection
    
    if isinstance(input_projection, nn.Sequential):
        # 找到第一个Linear层
        first_linear = None
        for module in input_projection:
            if isinstance(module, nn.Linear):
                first_linear = module
                break
        
        if first_linear is None:
            logger.error("在Sequential中未找到Linear层")
            return
        
        proj_weight = first_linear.weight
        proj_bias = first_linear.bias
    else:
        proj_weight = input_projection.weight
        proj_bias = input_projection.bias
    
    if proj_weight.grad is not None:
        weight_grad = proj_weight.grad
        logger.info(f"输入投影权重梯度: 范围=[{weight_grad.min():.6f}, {weight_grad.max():.6f}]")
        
        if torch.isnan(weight_grad).any():
            logger.error("输入投影权重梯度包含NaN!")
        if torch.isinf(weight_grad).any():
            logger.error("输入投影权重梯度包含Inf!")
    
    if proj_bias.grad is not None:
        bias_grad = proj_bias.grad
        logger.info(f"输入投影偏置梯度: 范围=[{bias_grad.min():.6f}, {bias_grad.max():.6f}]")
        
        if torch.isnan(bias_grad).any():
            logger.error("输入投影偏置梯度包含NaN!")
        if torch.isinf(bias_grad).any():
            logger.error("输入投影偏置梯度包含Inf!")

def check_model_forward_step_by_step(model, batch_x, multi_scale_graph_data, device):
    """逐步检查模型前向传播的每个步骤"""
    logger.info("=== 模型前向传播逐步检查 ===")
    
    # 步骤1: 检查输入投影
    logger.info("步骤1: 输入投影")
    projected = check_input_projection(model, batch_x, device)
    
    if torch.isnan(projected).any() or torch.isinf(projected).any():
        logger.error("输入投影层输出异常，停止检查")
        return False
    
    # 步骤2: 检查图卷积层
    logger.info("步骤2: 图卷积层")
    # 这里需要根据您的模型结构逐步检查
    # 由于模型结构复杂，建议先检查输入投影层
    
    return True
    
def train_epoch_optimized(model, dataloader, criterion, optimizer, device, all_scale_data, scaler):
    model.train()
    total_loss = 0.0
    num_batches = 0
    accum_steps = getattr(__import__('config'), 'GRAD_ACCUM_STEPS', 1)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, (batch_x, batch_y) in enumerate(tqdm(dataloader, desc="训练进度", disable=not ddp_is_main())):
        batch_start_time = time.time()  # 记录当前 batch 开始时间
        
        batch_x = batch_x.to(device, non_blocking=False)
        batch_y = batch_y.to(device, non_blocking=False)
        
        # --- 1. 混合精度前向传播 ---
        with autocast('cuda'):
            pred = model(batch_x, all_scale_data)
            loss = criterion(pred, batch_y) / accum_steps
        
        # --- 2. 缩放梯度并反向传播 ---
        scaler.scale(loss).backward()
        
        current_loss_value = loss.item()
        
        # 【神级防御 2】：极速释放不需要的张量，切断显存泄漏源头
        del pred, loss, batch_x, batch_y

        # --- 3. 梯度累加与优化器更新 ---
        step_boundary = ((batch_idx + 1) % accum_steps == 0) or ((batch_idx + 1) == len(dataloader))
        if step_boundary:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        total_loss += current_loss_value * accum_steps
        num_batches += 1
        
        batch_duration = time.time() - batch_start_time
        
        # 【核心监控雷达】：如果单步耗时异常飙升（> 60s），说明底层极可能正在发生 Swap！立刻打印快照！
        if batch_duration > 60.0 and ddp_is_main():
            logger.warning(f"⚠️ [警告] Batch {batch_idx} 耗时异常飙升至 {batch_duration:.2f}s! 极有可能触发了 PCIe 内存交换。")
            log_gpu_cpu_mem(tag=f"Emergency-Train-Batch-{batch_idx}")
        
        # --- 4. Python 内存清道夫与常规日志 ---
        if batch_idx % 50 == 0:
            if ddp_is_main():
                log_gpu_cpu_mem(tag=f"Normal-Train-Batch-{batch_idx}") # 每 50 步例行体检
            gc.collect()
            try:
                ctypes.CDLL('libc.so.6').malloc_trim(0)
            except Exception:
                pass

    return total_loss / num_batches if num_batches > 0 else 0.0

def validate_epoch_optimized(model, dataloader, criterion, device, all_scale_data, scalers, variables, fine_basin_ids, scale='fine'):
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []
    
    # 【神级防御 3】：进入验证前，强制 PyTorch 释放所有未使用的显存缓存给操作系统！
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if ddp_is_main():
            log_gpu_cpu_mem(tag="Before-Validation-Start")
    
    with torch.no_grad():
        for batch_idx, (batch_x, batch_y) in enumerate(tqdm(dataloader, desc="验证进度", disable=not ddp_is_main())):
            batch_start_time = time.time()
            
            batch_x = batch_x.to(device, non_blocking=False)
            batch_y = batch_y.to(device, non_blocking=False)
            
            with autocast('cuda'):
                outputs = model(batch_x, all_scale_data)
                loss = criterion(outputs, batch_y)
            
            total_loss += loss.item()
            all_predictions.append(outputs.cpu().numpy())
            all_targets.append(batch_y.cpu().numpy())
            
            # 显式删除不再使用的 Tensor
            del outputs, loss, batch_x, batch_y
            
            batch_duration = time.time() - batch_start_time
            
            # 异常耗时雷达（验证集通常更快，设置阈值为 30s）
            if batch_duration > 30.0 and ddp_is_main():
                logger.warning(f"⚠️ [警告] 验证集 Batch {batch_idx} 耗时异常: {batch_duration:.2f}s!")
                log_gpu_cpu_mem(tag=f"Emergency-Val-Batch-{batch_idx}")

            if batch_idx > 0 and batch_idx % 50 == 0:
                gc.collect()
                try:
                    ctypes.CDLL('libc.so.6').malloc_trim(0)
                except Exception:
                    pass
                    
    # ... 后续的反归一化指标计算逻辑保持完全不变 ...
    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    
    # --- 核心修改：在这里计算反归一化指标 ---
    if ddp_is_main() and scalers and variables and fine_basin_ids:
        # 确保只在主进程执行一次指标计算，避免重复和DDP冲突
        try:
            logger.info("开始计算反归一化后的验证指标...")
            predictions_np = np.concatenate(all_predictions, axis=0)
            targets_np = np.concatenate(all_targets, axis=0)

            # 获取验证集实际使用的 basin_ids (因为 DistributedSampler 可能只给当前进程一部分)
            # 最稳妥的方式是使用完整的 fine_basin_ids，因为 WatershedDataset 保证了输出顺序与之一致
            val_basin_ids = fine_basin_ids 
            
            # 使用新的函数计算反归一化指标
            metrics = calculate_metrics_all_features_denormalized(
                predictions=predictions_np, 
                targets=targets_np, 
                scalers=scalers, 
                variables=variables,
                basin_ids=val_basin_ids, # 使用关键字参数
                scale=scale
            )
            logger.info("反归一化指标计算完成。")
        except Exception as e:
            logger.error(f"计算反归一化指标时出错: {e}", exc_info=True)
            # 出错时回退到计算归一化指标，保证流程不中断
            metrics = calculate_metrics_normalized(predictions_np, targets_np)
    else:
        # 如果不是主进程或缺少必要参数，则计算归一化指标作为备用
        predictions_np = np.concatenate(all_predictions, axis=0)
        targets_np = np.concatenate(all_targets, axis=0)
        metrics = calculate_metrics_normalized(predictions_np, targets_np)
        
    return avg_loss, metrics

def normalize_edge_attributes(scale_data):
    """
    对边属性进行归一化
    
    参数:
        scale_data: 包含各尺度数据的字典
        
    返回:
        normalized_scale_data: 归一化后的数据字典
        edge_scalers: 边属性归一化器字典
    """
    logger.info("开始归一化边属性...")
    
    normalized_scale_data = {}
    edge_scalers = {}
    
    for scale in SCALES:
        logger.info(f"归一化{scale}尺度边属性...")
        
        # 获取原始数据
        river_edge_attr = scale_data[scale]['river_edge_attr']
        causal_edge_weight = scale_data[scale]['causal_edge_weight']
        
        # 归一化河流边属性
        if river_edge_attr.size(0) > 0:
            river_min = river_edge_attr.min(dim=0, keepdim=True)[0]
            river_max = river_edge_attr.max(dim=0, keepdim=True)[0]
            river_range = river_max - river_min
            
            # 避免除零
            river_range = torch.where(river_range == 0, torch.ones_like(river_range), river_range)
            
            normalized_river_attr = (river_edge_attr - river_min) / river_range
            
            edge_scalers[scale] = {
                'river_min': river_min,
                'river_max': river_max,
                'river_range': river_range
            }
            
            logger.info(f"{scale}尺度河流边属性归一化: 原始范围=[{river_edge_attr.min().item():.2f}, {river_edge_attr.max().item():.2f}], 归一化后范围=[{normalized_river_attr.min().item():.4f}, {normalized_river_attr.max().item():.4f}]")
        else:
            normalized_river_attr = river_edge_attr
            edge_scalers[scale] = {
                'river_min': torch.zeros(1, river_edge_attr.size(1)),
                'river_max': torch.ones(1, river_edge_attr.size(1)),
                'river_range': torch.ones(1, river_edge_attr.size(1))
            }
        
        # 创建归一化后的数据
        normalized_scale_data[scale] = {
            'valid_basin_ids': scale_data[scale]['valid_basin_ids'],
            'river_edge_index': scale_data[scale]['river_edge_index'],
            'river_edge_attr': normalized_river_attr,
            'causal_edge_index': scale_data[scale]['causal_edge_index'],
            'causal_edge_weight': causal_edge_weight,  # 因果边权重范围正常，不需要归一化
            'num_nodes': scale_data[scale]['num_nodes']
        }
    
    # 保存边属性归一化器
    edge_scalers_path = os.path.join(PROCESSED_DATA_DIR, 'edge_scalers.json')
    with open(edge_scalers_path, 'w') as f:
        # 转换为可序列化的格式
        serializable_scalers = {}
        for scale, scaler in edge_scalers.items():
            serializable_scalers[scale] = {
                'river_min': scaler['river_min'].tolist(),
                'river_max': scaler['river_max'].tolist(),
                'river_range': scaler['river_range'].tolist()
            }
        json.dump(serializable_scalers, f, indent=2)
    
    logger.info("边属性归一化完成")
    return normalized_scale_data, edge_scalers

def compact_scale_graph(scale_entry: dict, active_node_indices: list, num_features: int) -> dict:
    """
    将某一尺度的图裁剪/重映射到“仅包含 active_node_indices 的连续新索引(0..Nc-1)”
    - river_edge_index / river_edge_attr 会被过滤并重映射
    - causal_edge_index / weight 会按 (basin_idx, var_idx) 规则过滤并重映射
    - valid_basin_ids 会重排为 active_node_indices 对应的顺序
    - num_nodes 更新为 Nc
    """

    if active_node_indices is None or len(active_node_indices) == 0:
        return scale_entry  # 无需处理

    device = scale_entry['river_edge_index'].device if torch.is_tensor(scale_entry['river_edge_index']) else torch.device('cpu')

    # 1) 构建 old->new
    active = sorted(set(int(i) for i in active_node_indices))
    old2new = {old: new for new, old in enumerate(active)}
    Nc = len(active)

    # 2) river 图过滤 + 重映射
    rei = scale_entry['river_edge_index'].cpu()
    rea = scale_entry['river_edge_attr'].cpu()
    keep_e = []
    keep_attr = []
    for i in range(rei.size(1)):
        s = int(rei[0, i].item())
        t = int(rei[1, i].item())
        if s in old2new and t in old2new:
            keep_e.append([old2new[s], old2new[t]])
            if rea.size(0) > 0:
                keep_attr.append(rea[i])
    if keep_e:
        new_rei = torch.tensor(keep_e, dtype=torch.long).t().contiguous()
        new_rea = torch.stack(keep_attr) if keep_attr else torch.zeros((len(keep_e), rea.size(1)), dtype=torch.float32)
    else:
        new_rei = torch.zeros((2, 0), dtype=torch.long)
        new_rea = torch.zeros((0, rea.size(1) if rea.size(0) > 0 else 1), dtype=torch.float32)

    # 3) causal 图过滤 + 重映射
    cei = scale_entry['causal_edge_index'].cpu()
    cew = scale_entry['causal_edge_weight'].cpu()
    keep_c = []
    keep_w = []
    F = int(num_features)
    for i in range(cei.size(1)):
        s = int(cei[0, i].item())
        t = int(cei[1, i].item())
        sb = s // F
        sv = s % F
        tb = t // F
        tv = t % F
        if (sb in old2new) and (tb in old2new):
            ns = old2new[sb] * F + sv
            nt = old2new[tb] * F + tv
            keep_c.append([ns, nt])
            keep_w.append(float(cew[i].item()) if cew.numel() > 0 else 1.0)
    if keep_c:
        new_cei = torch.tensor(keep_c, dtype=torch.long).t().contiguous()
        new_cew = torch.tensor(keep_w, dtype=torch.float32).contiguous()
    else:
        new_cei = torch.zeros((2, 0), dtype=torch.long)
        new_cew = torch.zeros((0,), dtype=torch.float32)

    # 4) 生成新条目
    new_entry = {
        'valid_basin_ids': [scale_entry['valid_basin_ids'][i] for i in active],
        'num_nodes': Nc,
        'river_edge_index': new_rei.to(device),
        'river_edge_attr': new_rea.to(device, dtype=torch.float32),
        'causal_edge_index': new_cei.to(device),
        'causal_edge_weight': new_cew.to(device, dtype=torch.float32),
    }
    return new_entry

def remap_hierarchy_and_graphs_strict(normalized_scale_data, watershed_hierarchy, num_features):
    """
    严格按“实际使用到的父节点”裁剪 medium / coarse 图，并重编号使节点索引 0..K-1 连续。
    处理顺序：
      lvl0: medium <- fine
      lvl1: coarse <- medium
    同步修改:
      - 对应尺度 river_edge_index / river_edge_attr
      - 对应尺度 causal_edge_index / causal_edge_weight
      - valid_basin_ids / num_nodes
      - hierarchy 的父节点 key
    """

    def _remap_scale(scale_name, active_parent_old_ids):
        """
        裁剪 scale_name 图到 active_parent_old_ids 子集并重映射。
        """
        entry = normalized_scale_data[scale_name]
        old2new = {old: new for new, old in enumerate(sorted(active_parent_old_ids))}
        Nnew = len(old2new)

        # 1. river
        rei = entry['river_edge_index']
        rea = entry['river_edge_attr']
        if rei.numel() > 0:
            keep_edges, keep_attrs = [], []
            for i in range(rei.size(1)):
                s = int(rei[0, i]); t = int(rei[1, i])
                if s in old2new and t in old2new:
                    keep_edges.append([old2new[s], old2new[t]])
                    if rea.size(0) > 0:
                        keep_attrs.append(rea[i])
            if keep_edges:
                new_rei = torch.tensor(keep_edges, dtype=torch.long, device=rei.device).t().contiguous()
                new_rea = torch.stack(keep_attrs) if keep_attrs else torch.zeros((len(keep_edges), rea.size(1)), dtype=rea.dtype, device=rei.device)
            else:
                new_rei = torch.zeros((2,0), dtype=torch.long, device=rei.device)
                new_rea = torch.zeros((0, rea.size(1) if rea.size(0)>0 else 1), dtype=rea.dtype, device=rei.device)
            entry['river_edge_index'] = new_rei
            entry['river_edge_attr']  = new_rea

        # 2. causal
        cei = entry['causal_edge_index']
        cew = entry['causal_edge_weight']
        if cei.numel() > 0:
            keep_c, keep_w = [], []
            F = num_features
            for i in range(cei.size(1)):
                s = int(cei[0, i]); t = int(cei[1, i])
                sb, sv = divmod(s, F)
                tb, tv = divmod(t, F)
                if sb in old2new and tb in old2new:
                    ns = old2new[sb]*F + sv
                    nt = old2new[tb]*F + tv
                    keep_c.append([ns, nt])
                    keep_w.append(float(cew[i].item()) if cew.numel() > 0 else 1.0)
            if keep_c:
                new_cei = torch.tensor(keep_c, dtype=torch.long, device=cei.device).t().contiguous()
                new_cew = torch.tensor(keep_w, dtype=torch.float32, device=cei.device)
            else:
                new_cei = torch.zeros((2,0), dtype=torch.long, device=cei.device)
                new_cew = torch.zeros((0,), dtype=torch.float32, device=cei.device)
            entry['causal_edge_index'] = new_cei
            entry['causal_edge_weight'] = new_cew

        # 3. basin ids & num_nodes
        old_ids = entry['valid_basin_ids']
        # active_parent_old_ids 是父节点旧索引（整数），需用它们在 old_ids 的顺序生成新列表
        new_valid_basin_ids = [old_ids[i] for i in sorted(active_parent_old_ids) if i < len(old_ids)]
        entry['valid_basin_ids'] = new_valid_basin_ids
        entry['num_nodes'] = Nnew

        return old2new

    # Level 0: medium
    lvl0 = watershed_hierarchy[0]  # dict: medium_parent -> list[fine]
    active_medium = sorted(lvl0.keys())
    if len(active_medium) > 0:
        med_old2new = _remap_scale('medium', active_medium)
        # remap hierarchy[0] parent keys
        new_lvl0 = {}
        for old_m, fine_list in lvl0.items():
            new_lvl0[med_old2new[old_m]] = fine_list
        watershed_hierarchy[0] = new_lvl0

        # Level1 子列表中的 medium 索引也要重映射
        if len(watershed_hierarchy) > 1:
            lvl1 = watershed_hierarchy[1]
            new_lvl1 = {}
            for coarse_old, med_list in lvl1.items():
                remapped_children = [med_old2new[m] for m in med_list if m in med_old2new]
                if remapped_children:
                    new_lvl1[coarse_old] = remapped_children
            watershed_hierarchy[1] = new_lvl1

    # Level 1: coarse
    if len(watershed_hierarchy) > 1:
        lvl1 = watershed_hierarchy[1]  # dict: coarse_parent -> list[medium_new]
        active_coarse = sorted(lvl1.keys())
        if len(active_coarse) > 0:
            coarse_old2new = _remap_scale('coarse', active_coarse)
            new_lvl1 = {}
            for old_c, med_list in lvl1.items():
                new_lvl1[coarse_old2new[old_c]] = med_list  # med_list 已是 remap 后的 medium
            watershed_hierarchy[1] = new_lvl1

    return normalized_scale_data, watershed_hierarchy

def compact_hierarchy_and_graphs(normalized_scale_data: dict, watershed_hierarchy: list, num_features: int):
    """
    基于层次映射“实际使用到的父层节点集合”，裁剪/重映射中尺度、粗尺度的图与层次映射
    - lvl0: medium <- fine，使用 keys() 作为“被使用到的 medium 节点集合”
    - lvl1: coarse <- medium，同理
    同时将层次映射的父键与（在 lvl1 中的）子 medium 索引一起重映射为新索引
    """
    # --- Level 0: fine -> medium ---
    lvl0_map = watershed_hierarchy[0]  # dict: medium_idx -> List[fine_idx]
    active_medium = sorted(lvl0_map.keys())
    if len(active_medium) > 0 and len(active_medium) != normalized_scale_data['medium']['num_nodes']:
        # old->new for medium
        med_old2new = {old: new for new, old in enumerate(active_medium)}
        # 重映射 lvl0 的父键
        new_lvl0 = {}
        for m_old, fine_list in lvl0_map.items():
            if m_old in med_old2new:
                new_lvl0[med_old2new[m_old]] = fine_list  # fine 索引体系保持不变（已是连续 0..Nf-1）
        watershed_hierarchy[0] = new_lvl0
        # 裁剪 medium 图
        normalized_scale_data['medium'] = compact_scale_graph(normalized_scale_data['medium'], active_medium, num_features)

        # --- Level 1 的子列表里包含 medium 索引，需要同步 remap ---
        lvl1_map = watershed_hierarchy[1]  # dict: coarse_idx -> List[medium_idx]
        new_lvl1 = {}
        for c_old, med_list in lvl1_map.items():
            remapped_children = [med_old2new[m] for m in med_list if m in med_old2new]
            if remapped_children:
                new_lvl1[c_old] = remapped_children
        watershed_hierarchy[1] = new_lvl1

    # --- Level 1: medium -> coarse ---
    lvl1_map = watershed_hierarchy[1]  # dict: coarse_idx -> List[medium_idx(new)]
    active_coarse = sorted(lvl1_map.keys())
    if len(active_coarse) > 0 and len(active_coarse) != normalized_scale_data['coarse']['num_nodes']:
        # old->new for coarse
        coarse_old2new = {old: new for new, old in enumerate(active_coarse)}
        new_lvl1 = {}
        for c_old, med_list in lvl1_map.items():
            if c_old in coarse_old2new:
                new_lvl1[coarse_old2new[c_old]] = med_list  # 其子（medium）已在上一步 remap
        watershed_hierarchy[1] = new_lvl1
        # 裁剪 coarse 图
        normalized_scale_data['coarse'] = compact_scale_graph(normalized_scale_data['coarse'], active_coarse, num_features)

    return normalized_scale_data, watershed_hierarchy


def sanity_check_graph(scale_name: str, entry: dict, num_features: int):
    """简单一致性检查：边索引是否落在 [0, num_nodes-1] / [0, num_nodes*num_features-1]"""

    N = entry['num_nodes']
    # river
    ei = entry['river_edge_index']
    if ei.numel() > 0:
        mx = int(ei.max().item()); mn = int(ei.min().item())
        assert mn >= 0 and mx < N, f"[{scale_name}] river_edge_index 越界: min={mn}, max={mx}, N={N}"
    # causal
    cei = entry['causal_edge_index']
    if cei.numel() > 0:
        Nvar = N * num_features
        mx = int(cei.max().item()); mn = int(cei.min().item())
        assert mn >= 0 and mx < Nvar, f"[{scale_name}] causal_edge_index 越界: min={mn}, max={mx}, N*F={Nvar}"

def train_model():
    """主训练函数"""
    logger.info("开始模型训练...")

    # 初始化分布式（如启用）
    ddp_enabled = ddp_init()
    local_rank = ddp_local_rank() if ddp_enabled else 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if ddp_is_main():
        logger.info(f"使用设备: {device} | DDP={'ON' if ddp_enabled else 'OFF'} | world_size={ddp_world_size()}")

    # 设置内存优化
    setup_memory_optimization()

    # 初始化混合精度训练（每进程一个 GradScaler）
    scaler = GradScaler()
    if ddp_is_main():
        logger.info("混合精度训练已启用")

    # ================= 极简并行加载（利用我们刚优化的极速处理） =================
    logger.info(f"========== 🚀 [Rank {local_rank}] 开始独立加载并处理数据 ==========")
    
    scale_data, time_series_data, variables = load_and_filter_data()
    normalized_scale_data, edge_scalers = normalize_edge_attributes(scale_data)
    normalized_time_series_data, data_scalers = create_scalers_and_normalize_data(time_series_data, variables)
    del time_series_data
    gc.collect()

    if ddp_is_main():
        for scale in SCALES:
            df = normalized_time_series_data.get(scale)
            if df is not None:
                logger.info(f"{scale}尺度数据统计 (MinMax归一化后): 变量数={len(df.columns)}")

    watershed_hierarchy = torch.load(WATERSHED_HIERARCHY_PATH, weights_only=True)
    watershed_hierarchy = filter_watershed_hierarchy(watershed_hierarchy, normalized_scale_data)
    normalized_scale_data, watershed_hierarchy = remap_hierarchy_and_graphs_strict(
        normalized_scale_data, watershed_hierarchy, num_features=len(variables)
    )

    fine_basin_ids = normalized_scale_data['fine']['valid_basin_ids']
    """ fine_df = normalized_time_series_data.get('fine')
    if fine_df is not None:
        fine_df = fine_df[fine_df['watershed_id'].isin(fine_basin_ids)]
        normalized_time_series_data['fine'] = fine_df
        gc.collect()
    
    fine_meta_path = os.path.join(PROCESSED_DATA_DIR, 'fine_matrix_meta.pt') if fine_df is None else None """
   
    # ==== 终极显存防御 + 极速复用机制 ====
    train_dataset = None
    val_dataset = None

    # 让 8 个进程依次进行，保证同一秒钟只有 1 个进程在占用内存做 Pivot
    for i in range(ddp_world_size()):
        if local_rank == i:
            logger.info(f"========== ⏳ [Rank {i}] 开始构建训练集 (执行 Pivot) ==========")
            # 【核心修改】：把极度消耗内存的 DataFrame 切片移入锁内！
            # 此时别的进程在挂起，当前进程申请 17.7GB 内存绝对安全（400GB 绰绰有余）
            fine_df = normalized_time_series_data.get('fine')
            if fine_df is not None:
                fine_df = fine_df[fine_df['watershed_id'].isin(fine_basin_ids)]
                 
            fine_meta_path = os.path.join(PROCESSED_DATA_DIR, 'fine_matrix_meta.pt') if fine_df is None else None
            train_dataset = WatershedDataset(
                fine_df, fine_basin_ids, variables,
                INPUT_TIME_STEPS, FORECAST_HORIZON,
                mode='train', stride=getattr(__import__('config'), 'DATA_STRIDE', 1),
                memmap_meta_path=fine_meta_path
            )
            
            # 【极其关键】: Pivot 完后，立刻彻底释放高达十几GB的 DataFrame 内存！
            if fine_df is not None:
                del fine_df
            if 'fine' in normalized_time_series_data:
                del normalized_time_series_data['fine']
            gc.collect()

            logger.info(f"========== ♻️ [Rank {i}] 零内存复用构建验证集 ==========")
            val_dataset = WatershedDataset(
                train_dataset.data, fine_basin_ids, variables, # <--- 直接把刚刚建好的 3D 矩阵传进去！
                INPUT_TIME_STEPS, FORECAST_HORIZON,
                mode='val', stride=getattr(__import__('config'), 'DATA_STRIDE', 1),
                memmap_meta_path=None
            )
            logger.info(f"========== ✅ [Rank {i}] 数据集就绪 ==========")

        # 等待当前进程处理完，清理了内存后，下一个进程再开始
        if ddp_enabled:
            dist.barrier()
    """ train_dataset = WatershedDataset(
        fine_df, fine_basin_ids, variables,
        INPUT_TIME_STEPS, FORECAST_HORIZON,
        mode='train', stride=getattr(__import__('config'), 'DATA_STRIDE', 1),
        memmap_meta_path=fine_meta_path
    )
    val_dataset = WatershedDataset(
        fine_df, fine_basin_ids, variables,
        INPUT_TIME_STEPS, FORECAST_HORIZON,
        mode='val', stride=getattr(__import__('config'), 'DATA_STRIDE', 1),
        memmap_meta_path=fine_meta_path
    ) """
    
    for sc in ['medium', 'coarse']:
        if sc in normalized_time_series_data:
            del normalized_time_series_data[sc]
    gc.collect()
    
    logger.info(f"========== ✅ [Rank {local_rank}] 数据加载完毕！ ==========")
    # ================= 加载结束 =================

    if ddp_enabled:
        train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=False)
        # 验证集：可采用分布式 sampler 或仅主进程评估（此处使用分布式 sampler，简洁起见）
        val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)
        shuffle_flag = False
    else:
        train_sampler = None
        val_sampler = None
        shuffle_flag = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE, shuffle=shuffle_flag,
        num_workers=NUM_DATA_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(PERSISTENT_WORKERS and NUM_DATA_WORKERS > 0),
        sampler=train_sampler
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_DATA_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=(PERSISTENT_WORKERS and NUM_DATA_WORKERS > 0),
        sampler=val_sampler
    )

    # 将图数据搬到当前进程设备（每个进程一份）
    device_graph_data = {}
    for scale in ['fine', 'medium', 'coarse']:
        sd = normalized_scale_data[scale]
        device_graph_data[scale] = {
            'river_edge_index': sd['river_edge_index'].to(device, dtype=torch.long, non_blocking=True),
            'river_edge_attr':  sd['river_edge_attr'].to(device, dtype=torch.float32, non_blocking=True),
            'causal_edge_index':sd['causal_edge_index'].to(device, dtype=torch.long, non_blocking=True),
            'causal_edge_weight':sd['causal_edge_weight'].to(device, dtype=torch.float32, non_blocking=True),
        }
    if ddp_is_main():
        log_gpu_cpu_mem("after-graph-to-device")

    if ddp_is_main():
        for scale in ['fine', 'medium', 'coarse']:
            g = device_graph_data[scale]
            N = normalized_scale_data[scale]['num_nodes']
            F = len(variables)
            if g['causal_edge_index'].numel() > 0:
                max_idx = int(g['causal_edge_index'].max().item())
                expected_max = N * F - 1
                logger.info(f"[SANITY] {scale} causal_edge_index max={max_idx} expected_max={expected_max}")
                assert max_idx < N * F, f"{scale} causal edge index out of range!"
            if g['river_edge_index'].numel() > 0:
                max_r = int(g['river_edge_index'].max().item())
                assert max_r < N, f"{scale} river edge index out of range!"

    # 初始化模型
    model = GraphUNetDualTransformer(
        hidden_dim=HIDDEN_DIM,
        forecast_horizon=FORECAST_HORIZON,
        watershed_hierarchy=watershed_hierarchy,
        num_features=len(variables),
        basin_ids=fine_basin_ids,
        time_steps=INPUT_TIME_STEPS,
        blocks_per_level=BLOCKS_PER_LEVEL,
        edge_attr_dim=normalized_scale_data['fine']['river_edge_attr'].size(1) if normalized_scale_data['fine']['river_edge_attr'].size(0) > 0 else 4,
        debug=False,
        use_checkpointing=True,
        variables=variables
    )
    model.apply(init_weights)
    model.to(device) # DDP 需要先 to(device)

    # 提前定义损失与优化器（为了能够把保存的优化器状态加载进来）
    # 【關鍵修復 1】：必須將 criterion 顯式推入 device，否則其內部的 nn.Parameter 會留在 CPU 報錯
    criterion = HydrologicalLoss(variables=variables, device=device).to(device)
    
    # 【關鍵修復 2】：將模型參數與損失函數中可學習的貝葉斯權重參數 (log_vars) 合併，一起交給優化器！
    optimizer = optim.Adam([
        {'params': model.parameters()},
        {'params': criterion.parameters(), 'weight_decay': 0.0} # Loss 參數不參與正則化衰減
    ], lr=LEARNING_RATE)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    # 训练历史记录初始化
    train_losses, val_losses, val_metrics_history = [], [], []
    best_val_loss = float('inf')
    patience_counter = 0
    start_epoch = 0

    # ==========================================
    # 【新增核心】：断点续训 / 加载预训练模型逻辑
    # ==========================================
    resume_flag = getattr(__import__('config'), 'RESUME_TRAINING', False)
    checkpoint_path = os.path.join(MODEL_DIR, 'best_model.pt')
    
    if resume_flag and os.path.exists(checkpoint_path):
        if ddp_is_main():
            logger.info(f"🔍 发现已有权重文件: {checkpoint_path}，正在准备断点续训...")
        
        # 将权重精确加载到当前进程对应的 GPU 上，防止 CPU/GPU0 显存溢出
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 1. 加载模型权重（必须在 DDP 包装前加载，这样网络层的 key 才能完美匹配）
        model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        
        # 2. 加载优化器状态（保留 Adam 的动量，防止重新训练时 Loss 出现大波动）
        if 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        # 3. 恢复 epoch 和最佳验证损失
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch'] + 1
        if 'val_loss' in checkpoint:
            best_val_loss = checkpoint['val_loss']
            
        if ddp_is_main():
            logger.info(f"✅ 成功从 Epoch {start_epoch-1} 恢复训练！当前最佳验证损失屏障为: {best_val_loss:.6f}")
    else:
        if ddp_is_main():
            logger.info("🆕 未找到预训练权重或未开启续训，将使用随机初始化从头开始训练。")

    # === DDP 包装 ===
    if ddp_enabled:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    
    if ddp_is_main():
        logger.info("[FSDP] Activation Checkpointing applied to SpatioTemporalBlock")
        total_params = sum(p.numel() for p in (model.module.parameters() if hasattr(model, "module") else model.parameters()))
        trainable_params = sum(p.numel() for p in (model.module.parameters() if hasattr(model, "module") else model.parameters()) if p.requires_grad)
        param_mem_mb = total_params * 4 / 1024 / 1024
        logger.info(f"[Model] Total params: {total_params:,} | Trainable: {trainable_params:,} "
                    f"({trainable_params/total_params:.2%}) | ~{param_mem_mb:.2f} MB (fp32 weights)")

    if ddp_is_main():
        logger.info("开始训练循环...")

    # 【重要修改】：让 for 循环从 start_epoch 开始，而不是永远从 0 开始
    for epoch in range(start_epoch, NUM_EPOCHS):
        if ddp_enabled and isinstance(train_loader.sampler, DistributedSampler):
            train_loader.sampler.set_epoch(epoch)

        start_time = time.time()
        train_loss = train_epoch_optimized(model, train_loader, criterion, optimizer, device, device_graph_data,scaler)
       
        # 验证：这里选择“各进程独立评估并做归约”为简单方案
        val_loss_local, val_metrics_local = validate_epoch_optimized(
            model, 
            val_loader, 
            criterion, 
            device, 
            device_graph_data,
            scalers=data_scalers,      # 传入数据归一化器
            variables=variables,       # 传入变量列表
            fine_basin_ids=fine_basin_ids # 传入 fine 尺度的 basin_id 列表
        )

        # 将验证损失在各进程上做平均归约，指标仅主进程保留
        val_loss_tensor = torch.tensor(val_loss_local, device=device)
        if ddp_enabled:
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.SUM)
            val_loss = (val_loss_tensor / ddp_world_size()).item()
        else:
            val_loss = val_loss_local
        val_metrics = val_metrics_local  # 简化：仅主进程使用本地指标
        # 学习率调度基于全局平均的 val_loss
        scheduler.step(val_loss)

        if ddp_is_main():
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_metrics_history.append(val_metrics)
            epoch_time = time.time() - start_time

            logger.info(f"Epoch {epoch+1}/{NUM_EPOCHS}")
            logger.info(f"训练损失: {train_loss:.6f}, 验证损失: {val_loss:.6f}")
            logger.info(f"整体验证指标 (归一化空间) - MSE: {val_metrics['overall']['mse']:.6f}, MAE: {val_metrics['overall']['mae']:.6f}, R²: {val_metrics['overall']['r2']:.6f}")
            for i, var_name in enumerate(VARIABLES):
                fm = val_metrics['features'][f'feature_{i}']
                logger.info(f"{var_name} (归一化空间) - MSE: {fm['mse']:.6f}, MAE: {fm['mae']:.6f}, R²: {fm['r2']:.6f}")
            logger.info(f"学习率: {optimizer.param_groups[0]['lr']:.2e}, 耗时: {epoch_time:.2f}秒")

            # 保存最佳模型（仅主进程）
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                    
                if ddp_is_main():
                    model_save_path = os.path.join(MODEL_DIR, 'best_model.pt')
                    # 获取原始模型 (去除DDP包装)
                    model_to_save = model.module if ddp_enabled else model
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model_to_save.state_dict(), # 使用聚合后的字典
                        'optimizer_state_dict': optimizer.state_dict(), # FSDP 优化器保存较复杂，此处简化，通常只存模型用于推理
                        'train_loss': train_loss,
                        'val_loss': val_loss,
                        'val_metrics': val_metrics,
                        'data_scalers': data_scalers,
                        'edge_scalers': edge_scalers,
                        'model_config': {
                            'hidden_dim': HIDDEN_DIM,
                            'forecast_horizon': FORECAST_HORIZON,
                            'num_features': len(variables),
                            'input_time_steps': INPUT_TIME_STEPS,
                            'blocks_per_level': BLOCKS_PER_LEVEL
                        }
                    }, model_save_path)
                    logger.info(f"保存最佳模型 (验证损失: {val_loss:.6f})")
            else:
                patience_counter += 1

            if patience_counter >= PATIENCE:
                logger.info(f"早停触发 (耐心值: {PATIENCE})")
                break

    # 主进程保存训练历史与曲线
    if ddp_is_main():
        history = {
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_metrics': val_metrics_history
        }
        history_path = os.path.join(OUTPUT_DIR, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        plot_training_curves(train_losses, val_losses, val_metrics_history)
        logger.info("训练完成!")
    else:
        history = None

    ddp_cleanup()
    return (model.module if isinstance(model, DDP) else model), history

def plot_training_curves(train_losses, val_losses, val_metrics_history):
    """绘制训练曲线"""
    try:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes[0, 0].plot(train_losses, label='训练损失')
        axes[0, 0].plot(val_losses, label='验证损失')
        axes[0, 0].set_title('训练和验证损失'); axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend(); axes[0, 0].grid(True)

        # 改：取 overall 下的指标
        mse_values = [m.get('overall', {}).get('mse', float('nan')) for m in val_metrics_history]
        mae_values = [m.get('overall', {}).get('mae', float('nan')) for m in val_metrics_history]
        r2_values  = [m.get('overall', {}).get('r2',  float('nan')) for m in val_metrics_history]

        axes[0, 1].plot(mse_values); axes[0, 1].set_title('验证MSE'); axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('MSE'); axes[0, 1].grid(True)
        axes[1, 0].plot(mae_values); axes[1, 0].set_title('验证MAE'); axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('MAE'); axes[1, 0].grid(True)
        axes[1, 1].plot(r2_values);  axes[1, 1].set_title('验证R²');  axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('R²');  axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'training_curves.png'), dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("训练曲线已保存")
    except Exception as e:
        logger.warning(f"绘制训练曲线时出错: {str(e)}")

if __name__ == "__main__":
    try:
        model, history = train_model()
        logger.info("训练脚本执行完成!")
    except Exception as e:
        logger.error(f"训练过程中出错: {str(e)}", exc_info=True)
        raise
