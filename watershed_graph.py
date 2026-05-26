import os
import logging
import numpy as np
import pandas as pd
import geopandas as gpd
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
from tqdm import tqdm
from joblib import Parallel, delayed
from config import *

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'watershed_network.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SpatialEncoder(nn.Module):
    """空间位置和属性硬编码器 - 将经纬度和流域属性直接编码为固定特征"""
    def __init__(self, output_dim, input_dim):
        super(SpatialEncoder, self).__init__()
        self.output_dim = output_dim
        self.input_dim = input_dim
        
        # 创建固定的线性投影矩阵（不进行训练）
        projection = torch.zeros(input_dim, output_dim)
        # 使用确定性方法初始化投影矩阵
        for i in range(min(input_dim, output_dim)):
            projection[i, i] = 1.0
        
        # 如果输出维度更大，初始化额外的投影元素
        if output_dim > input_dim:
            for i in range(input_dim, output_dim):
                projection[i % input_dim, i] = 0.5
        
        self.projection = nn.Parameter(projection, requires_grad=False)
        
    def forward(self, features):
        """
        features: [num_nodes, feature_dim] - 包含坐标和属性的节点特征
        
        返回:
        spatial_code: [num_nodes, output_dim] - 硬编码的空间特征
        """
        # 使用固定的线性投影
        return torch.matmul(features, self.projection)

def create_edge_attributes(from_row, to_row):
    """创建反映两个流域之间关系的边权重"""
    edge_attrs = []
    
    # 1. 面积比 - 影响汇流特性
    if 'SUB_AREA' in from_row and 'SUB_AREA' in to_row and to_row['SUB_AREA'] > 0:
        area_ratio = from_row['SUB_AREA'] / to_row['SUB_AREA']
        edge_attrs.append(float(area_ratio))
    else:
        edge_attrs.append(1.0)
    
    # 2. 河网序数差 - 反映水系层次变化
    if 'ORDER' in from_row and 'ORDER' in to_row:
        order_diff = to_row['ORDER'] - from_row['ORDER']#下游的等级比上游更高
        edge_attrs.append(float(order_diff))
    else:
        edge_attrs.append(0.0)
    
    # 3. 距离比 - 影响传播时间
    if 'DIST_SINK' in from_row and 'DIST_SINK' in to_row:
        dist_ratio = from_row['DIST_SINK'] / (to_row['DIST_SINK'] + 0.001)
        edge_attrs.append(float(dist_ratio))
    else:
        edge_attrs.append(1.0)
    
    # 4. 计算流域中心点之间的物理距离
    from_centroid = from_row.geometry.centroid
    to_centroid = to_row.geometry.centroid
    distance = from_centroid.distance(to_centroid)
    edge_attrs.append(float(distance))
    
    return edge_attrs

def process_watershed_network(shp_file_path, scale_name):
    """
    从HydroBASINS shapefile提取河网拓扑结构（健壮版）
    - 统一 ID 字段类型，避免 NaN/字符串/float 带来的转换错误
    - 仅在下游存在于当前数据集时创建边；边界/无下游的节点将被跳过（并记录统计）
    - 使用 id -> index 字典进行 O(1) 查询，避免 iloc[0] 越界

    返回:
        river_edge_index: [2, num_edges] LongTensor
        river_edge_attr:  [num_edges, F] FloatTensor
        node_coords:      [num_nodes, 2] FloatTensor
        spatial_features: Tensor
        spatial_encoding: Tensor
        basin_ids:        List[int]
        basin_id_to_idx:  Dict[int, int]
    """
    start_time = time.time()
    logger.info(f"处理{scale_name}尺度流域网络: {shp_file_path}")

    try:
        # 读取流域数据
        watersheds = gpd.read_file(shp_file_path)
        logger.info(f"读取了 {len(watersheds)} 个流域")

        # 检查必要字段
        required_attrs = ['HYBAS_ID', 'NEXT_DOWN']
        for attr in required_attrs:
            if attr not in watersheds.columns:
                logger.error(f"缺少必要的属性: {attr}")
                raise ValueError(f"缺少必要的属性: {attr}")

        # 统一字段类型为可空整型，处理 NaN/字符串/float
        watersheds['HYBAS_ID']  = pd.to_numeric(watersheds['HYBAS_ID'], errors='coerce').astype('Int64')
        watersheds['NEXT_DOWN'] = pd.to_numeric(watersheds['NEXT_DOWN'], errors='coerce').astype('Int64')

        # 丢弃没有 HYBAS_ID 的记录，去重，重置索引
        before_drop = len(watersheds)
        watersheds = (
            watersheds
            .dropna(subset=['HYBAS_ID'])
            .drop_duplicates(subset=['HYBAS_ID'], keep='first')
            .reset_index(drop=True)
        )
        dropped = before_drop - len(watersheds)
        if dropped > 0:
            logger.warning(f"移除了 {dropped} 条缺少或重复 HYBAS_ID 的记录")

        # 构建 basin_id 列表和映射
        basin_ids = [int(v) for v in watersheds['HYBAS_ID'].tolist()]  # Python int 列表
        basin_id_to_idx = {bid: i for i, bid in enumerate(basin_ids)}  # id -> 行索引

        # 提取节点坐标（无效几何容错：centroid 失败则用代表点）
        logger.info("提取流域中心点坐标...")
        try:
            from shapely.validation import make_valid as _make_valid
        except Exception:
            _make_valid = None

        def _safe_xy(geom):
            g = geom
            # 尝试 make_valid 或 buffer(0) 简修
            try:
                g = _make_valid(geom) if _make_valid else geom.buffer(0)
            except Exception:
                g = geom
            try:
                c = g.centroid
                if not c.is_empty:
                    return [float(c.x), float(c.y)]
            except Exception:
                pass
            rp = g.representative_point()
            return [float(rp.x), float(rp.y)]

        node_coords = torch.tensor([_safe_xy(geom) for geom in watersheds.geometry], dtype=torch.float)

        # 构建河网连接关系
        logger.info("构建河网连接关系...")
        edge_index_list = []
        edge_attr_list  = []

        cnt_no_down = 0      # NEXT_DOWN 为 NaN/0/负数
        cnt_outside = 0      # 下游不在当前数据集
        cnt_edges   = 0

        for idx, row in tqdm(watersheds.iterrows(), total=len(watersheds)):
            current_id = int(row['HYBAS_ID'])
            dn_val = row['NEXT_DOWN']

            # 无下游或无效标记（NaN、0、负数） => 跳过（出口/分水岭顶点）
            if pd.isna(dn_val) or int(dn_val) <= 0:
                cnt_no_down += 1
                continue

            downstream_id = int(dn_val)
            to_idx = basin_id_to_idx.get(downstream_id)
            if to_idx is None:
                # 下游落在裁剪区域之外 => 跳过（边界出口）
                cnt_outside += 1
                # 如果你希望把出口连到占位节点（例如 -1），可以改为：
                # from_idx = basin_id_to_idx[current_id]
                # edge_index_list.append([from_idx, from_idx])  # 或者连到一个专门的出口节点索引
                # edge_attr_list.append(create_edge_attributes(row, row))  # 自定义占位属性
                continue

            from_idx = basin_id_to_idx[current_id]
            edge_index_list.append([from_idx, to_idx])

            # 直接用 to_idx 获取下游行，避免筛选+iloc[0] 越界
            downstream_row = watersheds.iloc[to_idx]
            edge_attr_list.append(create_edge_attributes(row, downstream_row))
            cnt_edges += 1

        logger.info(f"边统计: 无下游/无效={cnt_no_down} 条，指向区域外={cnt_outside} 条，有效边={cnt_edges} 条")

        # 转换为张量
        if edge_index_list:
            river_edge_index = torch.tensor(edge_index_list, dtype=torch.long).t().contiguous()
            river_edge_attr  = torch.tensor(edge_attr_list,  dtype=torch.float)
        else:
            logger.warning("没有发现有效的河网连接关系，创建空的边索引和属性")
            river_edge_index = torch.zeros((2, 0), dtype=torch.long)
            river_edge_attr  = torch.zeros((0, len(SPATIAL_FEATURES)), dtype=torch.float)

        # 提取空间特征与编码
        logger.info("提取空间特征...")
        spatial_features = extract_spatial_features(watersheds)

        logger.info("预计算空间编码...")
        spatial_encoder = SpatialEncoder(output_dim=HIDDEN_DIM, input_dim=spatial_features.size(1))
        spatial_encoding = spatial_encoder(spatial_features)

        # 保存编码器
        encoder_save_path = os.path.join(FEATURES_DIR, f'{scale_name}_spatial_encoder.pt')
        torch.save(spatial_encoder.state_dict(), encoder_save_path)
        logger.info(f"空间编码器已保存到: {encoder_save_path}")

        logger.info(f"处理完成: 节点={len(watersheds)}个, 边={river_edge_index.size(1)}条")
        logger.info(f"处理耗时: {time.time() - start_time:.2f}秒")

        return (
            river_edge_index,
            river_edge_attr,
            node_coords,
            spatial_features,
            spatial_encoding,
            basin_ids,
            basin_id_to_idx
        )

    except Exception as e:
        logger.error(f"处理流域网络时出错: {str(e)}", exc_info=True)
        raise

def extract_spatial_features(watersheds_gdf):
    """
    从HydroBASINS提取空间特征和流域属性
    
    参数:
        watersheds_gdf: 流域GeoDataFrame
    
    返回:
        combined_features: [num_nodes, feature_dim] 坐标和流域属性组合的特征张量
    """
    # 选择有用的属性作为特征
    attrs_to_use = [attr for attr in SPATIAL_FEATURES if attr in watersheds_gdf.columns]
    
    # 准备特征列表
    features = []
    for _, row in watersheds_gdf.iterrows():
        # 首先添加中心点坐标，确保空间位置信息一定被包含
        centroid = row.geometry.centroid
        feature = [centroid.x, centroid.y]
        
        # 然后添加流域属性
        for attr in attrs_to_use:
            if pd.notnull(row[attr]):
                feature.append(float(row[attr]))
            else:
                feature.append(0.0)
        
        features.append(feature)
    
    # 转换为张量并标准化
    features_tensor = torch.tensor(features, dtype=torch.float)
    
    # 标准化每个特征
    mean = features_tensor.mean(dim=0, keepdim=True)
    std = features_tensor.std(dim=0, keepdim=True) + 1e-6  # 避免除零
    features_tensor = (features_tensor - mean) / std
    
    logger.info(f"提取了形状为 {features_tensor.shape} 的组合特征 (坐标+流域属性)")
    return features_tensor

def process_watershed_hierarchy(fine_shp_path, medium_shp_path, coarse_shp_path, n_jobs=32):
    """
    基于HydroBASINS的PFAF_ID处理流域层次结构 - 并行优化版本
    
    参数:
        fine_shp_path: 细尺度流域shapefile路径(如Level 9)
        medium_shp_path: 中尺度流域shapefile路径(如Level 6)
        coarse_shp_path: 粗尺度流域shapefile路径(如Level 3)
        n_jobs: 并行作业数，-1表示使用所有CPU
    
    返回:
        watershed_hierarchy: 流域层次映射字典列表
    """
    start_time = time.time()
    logger.info("处理流域层次结构...")
    
    try:
        # 读取不同尺度的流域数据
        fine_watersheds = gpd.read_file(fine_shp_path)
        medium_watersheds = gpd.read_file(medium_shp_path)
        coarse_watersheds = gpd.read_file(coarse_shp_path)
        
        logger.info(f"读取了 {len(fine_watersheds)} 个细尺度流域")
        logger.info(f"读取了 {len(medium_watersheds)} 个中尺度流域")
        logger.info(f"读取了 {len(coarse_watersheds)} 个粗尺度流域")
        
        # 检查PFAF_ID是否存在
        if 'PFAF_ID' not in fine_watersheds.columns or \
           'PFAF_ID' not in medium_watersheds.columns or \
           'PFAF_ID' not in coarse_watersheds.columns:
            logger.error("缺少PFAF_ID属性，无法构建层次结构")
            raise ValueError("缺少PFAF_ID属性")
        
        # 获取索引到ID的映射
        fine_idx_to_id = {idx: int(row['HYBAS_ID']) for idx, row in fine_watersheds.iterrows()}
        medium_idx_to_id = {idx: int(row['HYBAS_ID']) for idx, row in medium_watersheds.iterrows()}
        coarse_idx_to_id = {idx: int(row['HYBAS_ID']) for idx, row in coarse_watersheds.iterrows()}
        
        # 获取ID到索引的映射
        fine_id_to_idx = {int(row['HYBAS_ID']): idx for idx, row in fine_watersheds.iterrows()}
        medium_id_to_idx = {int(row['HYBAS_ID']): idx for idx, row in medium_watersheds.iterrows()}
        coarse_id_to_idx = {int(row['HYBAS_ID']): idx for idx, row in coarse_watersheds.iterrows()}
        
        # 预处理PFAF_ID以提高效率
        fine_pfafs = [str(pfaf).zfill(len(str(fine_watersheds['PFAF_ID'].iloc[0]))) 
                     for pfaf in fine_watersheds['PFAF_ID']]
        medium_pfafs = [str(pfaf).zfill(len(str(medium_watersheds['PFAF_ID'].iloc[0]))) 
                       for pfaf in medium_watersheds['PFAF_ID']]
        coarse_pfafs = [str(pfaf).zfill(len(str(coarse_watersheds['PFAF_ID'].iloc[0]))) 
                       for pfaf in coarse_watersheds['PFAF_ID']]
        
        logger.info(f"PFAF_ID长度: 细尺度={len(fine_pfafs[0])}, 中尺度={len(medium_pfafs[0])}, 粗尺度={len(coarse_pfafs[0])}")
        
        # 定义并行处理任务 - 细尺度到中尺度映射
        def find_fine_to_medium(medium_idx):
            medium_pfaf = medium_pfafs[medium_idx]
            fine_indices = []
            
            for fine_idx, fine_pfaf in enumerate(fine_pfafs):
                if len(fine_pfaf) >= len(medium_pfaf) and fine_pfaf.startswith(medium_pfaf):
                    fine_indices.append(fine_idx)
                    
            return medium_idx, fine_indices
        
        # 并行创建细尺度到中尺度流域的映射
        logger.info("并行构建细尺度到中尺度流域的映射...")
        medium_indices = list(range(len(medium_watersheds)))
        fine_to_medium_results = Parallel(n_jobs=n_jobs)(
            delayed(find_fine_to_medium)(medium_idx) 
            for medium_idx in tqdm(medium_indices, desc="细尺度→中尺度映射")
        )
        
        # 整合结果
        fine_to_medium = {medium_idx: fine_indices for medium_idx, fine_indices in fine_to_medium_results}
        
        # 定义并行处理任务 - 中尺度到粗尺度映射
        def find_medium_to_coarse(coarse_idx):
            coarse_pfaf = coarse_pfafs[coarse_idx]
            medium_indices = []
            
            for medium_idx, medium_pfaf in enumerate(medium_pfafs):
                if len(medium_pfaf) >= len(coarse_pfaf) and medium_pfaf.startswith(coarse_pfaf):
                    medium_indices.append(medium_idx)
                    
            return coarse_idx, medium_indices
        
        # 并行创建中尺度到粗尺度流域的映射
        logger.info("并行构建中尺度到粗尺度流域的映射...")
        coarse_indices = list(range(len(coarse_watersheds)))
        medium_to_coarse_results = Parallel(n_jobs=n_jobs)(
            delayed(find_medium_to_coarse)(coarse_idx)
            for coarse_idx in tqdm(coarse_indices, desc="中尺度→粗尺度映射")
        )
        
        # 整合结果
        medium_to_coarse = {coarse_idx: medium_indices for coarse_idx, medium_indices in medium_to_coarse_results}
        
        # 统计嵌套关系
        fine_mapped = sum(len(v) for v in fine_to_medium.values())
        medium_mapped = sum(len(v) for v in medium_to_coarse.values())
        fine_coverage = fine_mapped / len(fine_watersheds) * 100
        medium_coverage = medium_mapped / len(medium_watersheds) * 100
        
        logger.info(f"层次结构映射:")
        logger.info(f"- 细→中: {fine_mapped}/{len(fine_watersheds)} 细尺度流域已映射 ({fine_coverage:.1f}%)")
        logger.info(f"- 中→粗: {medium_mapped}/{len(medium_watersheds)} 中尺度流域已映射 ({medium_coverage:.1f}%)")
        
        # 构建层次结构
        watershed_hierarchy = [fine_to_medium, medium_to_coarse]
        
        # 保存流域索引关系
        hierarchy_info = {
            'fine_id_to_idx': fine_id_to_idx,
            'medium_id_to_idx': medium_id_to_idx,
            'coarse_id_to_idx': coarse_id_to_idx,
            'fine_idx_to_id': fine_idx_to_id,
            'medium_idx_to_id': medium_idx_to_id,
            'coarse_idx_to_id': coarse_idx_to_id
        }
        
        info_save_path = os.path.join(PROCESSED_DATA_DIR, 'hierarchy_info.pt')
        torch.save(hierarchy_info, info_save_path)
        logger.info(f"层次结构索引信息已保存到: {info_save_path}")
        
        logger.info(f"层次结构处理耗时: {time.time() - start_time:.2f}秒")
        return watershed_hierarchy
        
    except Exception as e:
        logger.error(f"处理流域层次结构时出错: {str(e)}", exc_info=True)
        raise