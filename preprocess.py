import os
# 【新增】必须放在最前面，解决 OpenMP 冲突报错
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import logging
import numpy as np
import pandas as pd
import geopandas as gpd
import torch
import time
import json
from tqdm import tqdm
from config import *
# 【修改】引入新的 loader
from dataset import load_gee_csv_folder 
from watershed_graph import process_watershed_network, process_watershed_hierarchy
from dependency_graph import build_multi_scale_causal_networks
import gc

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'data_preprocessing.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def create_directories():
    dirs = [
        DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, 
        MODEL_DIR, OUTPUT_DIR, LOG_DIR,
        RIVER_NETWORK_DIR, CAUSAL_NETWORK_DIR, FEATURES_DIR
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    logger.info("目录结构已创建")

def process_all_watersheds():
    """处理所有尺度的流域矢量数据 (生成图结构)"""
    watershed_data = {}
    basin_ids_dict = {}
    
    for scale in SCALES:
        logger.info(f"处理{scale}尺度流域数据...")
        if scale == "fine": shp_path = FINE_WATERSHED_PATH
        elif scale == "medium": shp_path = MEDIUM_WATERSHED_PATH
        else: shp_path = COARSE_WATERSHED_PATH
            
        (
            river_edge_index, river_edge_attr, node_coords, 
            spatial_features, spatial_encoding, basin_ids, basin_id_to_idx
        ) = process_watershed_network(shp_path, scale)
        
        basin_ids_dict[scale] = basin_ids
        watershed_data[scale] = {
            'river_edge_index': river_edge_index,
            'river_edge_attr': river_edge_attr
        }
        
        # 保存
        torch.save(river_edge_index, os.path.join(RIVER_NETWORK_DIR, f'{scale}_river_edge_index.pt'))
        torch.save(river_edge_attr, os.path.join(RIVER_NETWORK_DIR, f'{scale}_river_edge_attr.pt'))
        torch.save(node_coords, os.path.join(FEATURES_DIR, f'{scale}_node_coords.pt'))
        torch.save(spatial_features, os.path.join(FEATURES_DIR, f'{scale}_spatial_features.pt'))
        torch.save(spatial_encoding, os.path.join(FEATURES_DIR, f'{scale}_spatial_encoding.pt'))
        
        with open(os.path.join(PROCESSED_DATA_DIR, f'{scale}_basin_ids.json'), 'w') as f:
            json.dump(basin_ids, f)
    
    return watershed_data, basin_ids_dict

# ==========================================
# 【核心新增】聚合工具函数
# ==========================================
def aggregate_data_by_hierarchy(source_df, mapping, target_scale_name):
    """根据 ID 映射关系，将子流域数据聚合为父流域数据"""
    child_to_parent = {}
    for parent, children in mapping.items():
        for child in children:
            child_to_parent[child] = parent
            
    # 筛选有效数据
    df_mapped = source_df[source_df['watershed_id'].isin(child_to_parent.keys())].copy()
    if df_mapped.empty:
        logger.warning(f"警告：{target_scale_name} 聚合时没有匹配到任何子流域数据！")
        return pd.DataFrame()

    df_mapped['parent_id'] = df_mapped['watershed_id'].map(child_to_parent)
    
    logger.info(f"正在执行聚合 ({target_scale_name})... 原始行数: {len(df_mapped)}")
    numeric_cols = [c for c in df_mapped.columns if c not in ['watershed_id', 'time', 'parent_id']]
    
    # 按 [time, parent_id] 取平均
    agg_df = df_mapped.groupby(['time', 'parent_id'])[numeric_cols].mean().reset_index()
    agg_df.rename(columns={'parent_id': 'watershed_id'}, inplace=True)
    
    return agg_df

# ==========================================
# 【核心修改】主数据处理函数
# ==========================================
def process_time_series_data(watershed_hierarchy):
    """读取 GEE CSV 并聚合生成多尺度数据"""
    try:
        # 1. 加载 Fine CSV
        logger.info(f"正在加载 Fine 尺度 GEE CSV 从: {GEE_CSV_DIR}")
        fine_df = load_gee_csv_folder(GEE_CSV_DIR)
        if fine_df is None: return None, None
        
        # 类型转换（int）
        fine_df['watershed_id'] = pd.to_numeric(fine_df['watershed_id'], errors='coerce').astype('Int64')

        # 2. 与本地 Fine SHP 对齐
        fine_gdf = gpd.read_file(FINE_WATERSHED_PATH)
        fine_gdf['HYBAS_ID'] = pd.to_numeric(fine_gdf['HYBAS_ID'], errors='coerce').astype('Int64')
        local_ids = set(fine_gdf['HYBAS_ID'].dropna().values)
        
        fine_df = fine_df[fine_df['watershed_id'].isin(local_ids)].copy()
        if fine_df.empty:
            logger.error("Fine 尺度 CSV 与 SHP 没有重合 ID！")
            return None, None
            
        fine_df.sort_values(['time', 'watershed_id'], inplace=True)
        
        # 保存 Fine
        fine_valid_ids = [int(x) for x in sorted(list(fine_df['watershed_id'].unique()))]
        fine_df.to_csv(os.path.join(PROCESSED_DATA_DIR, 'fine_time_series.csv'), index=False)
        with open(os.path.join(PROCESSED_DATA_DIR, 'fine_valid_basin_ids.json'), 'w') as f:
            json.dump(fine_valid_ids, f)

        aggregated_data = {'fine': fine_df}
        valid_basin_ids_dict = {'fine': fine_valid_ids}
        
        # =======================================================
        # 【新增】加载 ID 转换字典，将索引映射翻译为 ID 映射
        # =======================================================
        hierarchy_info = torch.load(os.path.join(PROCESSED_DATA_DIR, 'hierarchy_info.pt'))
        
        # 辅助函数：将 index-mapping 转为 ID-mapping
        def convert_mapping(idx_mapping, child_idx2id, parent_idx2id):
            id_mapping = {}
            for p_idx, c_indices in idx_mapping.items():
                p_id = parent_idx2id[p_idx]
                c_ids = [child_idx2id[c_idx] for c_idx in c_indices]
                if c_ids: id_mapping[p_id] = c_ids
            return id_mapping

        # 翻译映射表
        fine_id_to_medium_id_map = convert_mapping(
            watershed_hierarchy[0], 
            hierarchy_info['fine_idx_to_id'], 
            hierarchy_info['medium_idx_to_id']
        )
        medium_id_to_coarse_id_map = convert_mapping(
            watershed_hierarchy[1], 
            hierarchy_info['medium_idx_to_id'], 
            hierarchy_info['coarse_idx_to_id']
        )

        # =======================================================
        # 聚合 (使用翻译后的 ID 映射表)
        # =======================================================
        
        # -> Medium
        logger.info("聚合 Fine -> Medium...")
        medium_df = aggregate_data_by_hierarchy(fine_df, fine_id_to_medium_id_map, "medium")
        if not medium_df.empty:
            aggregated_data['medium'] = medium_df
            medium_ids = [int(x) for x in sorted(list(medium_df['watershed_id'].unique()))]
            valid_basin_ids_dict['medium'] = medium_ids
            
            medium_df.to_csv(os.path.join(PROCESSED_DATA_DIR, 'medium_time_series.csv'), index=False)
            with open(os.path.join(PROCESSED_DATA_DIR, 'medium_valid_basin_ids.json'), 'w') as f:
                json.dump(medium_ids, f)
        
        # -> Coarse
        logger.info("聚合 Medium -> Coarse...")
        if not medium_df.empty:
            coarse_df = aggregate_data_by_hierarchy(medium_df, medium_id_to_coarse_id_map, "coarse")
            if not coarse_df.empty:
                aggregated_data['coarse'] = coarse_df
                coarse_ids = [int(x) for x in sorted(list(coarse_df['watershed_id'].unique()))]
                valid_basin_ids_dict['coarse'] = coarse_ids
                
                coarse_df.to_csv(os.path.join(PROCESSED_DATA_DIR, 'coarse_time_series.csv'), index=False)
                with open(os.path.join(PROCESSED_DATA_DIR, 'coarse_valid_basin_ids.json'), 'w') as f:
                    json.dump(coarse_ids, f)

        return aggregated_data, valid_basin_ids_dict

    except Exception as e:
        logger.error(f"处理时序数据出错: {e}", exc_info=True)
        return None, None

def main():
    start_time = time.time()
    logger.info("开始数据预处理 (GEE CSV 模式)...")
    create_directories()
    
    # 1. 处理矢量网络
    process_all_watersheds()
    
    # 2. 处理层次结构 (必须在前)
    logger.info("计算流域层次结构...")
    watershed_hierarchy = process_watershed_hierarchy(
        FINE_WATERSHED_PATH, MEDIUM_WATERSHED_PATH, COARSE_WATERSHED_PATH
    )
    torch.save(watershed_hierarchy, WATERSHED_HIERARCHY_PATH)
    
    # 3. 处理并聚合时序数据
    logger.info("处理并聚合时序数据...")
    time_series_data, valid_basin_ids_dict = process_time_series_data(watershed_hierarchy)
    
    # 4. 构建因果网络
    if time_series_data:
        # 准备 basin_ids 字典 (只包含有数据的 ID)
        basin_ids_dict = {}
        for scale in SCALES:
            if scale in valid_basin_ids_dict:
                basin_ids_dict[scale] = valid_basin_ids_dict[scale]
        
        logger.info("构建多尺度因果网络...")
        all_time_series = pd.concat(list(time_series_data.values()))
        causal_edges_dict = build_multi_scale_causal_networks(
            all_time_series,
            basin_ids_dict,
            VARIABLES,
            n_jobs=CAUSAL_N_JOBS
        )
        
        # 保存因果边
        for scale in SCALES:
            if scale in causal_edges_dict:
                edge_index, edge_weight = causal_edges_dict[scale]
                torch.save(edge_index, os.path.join(CAUSAL_NETWORK_DIR, f'{scale}_causal_edge_index.pt'))
                torch.save(edge_weight, os.path.join(CAUSAL_NETWORK_DIR, f'{scale}_causal_edge_weight.pt'))
                logger.info(f"{scale} 因果边数: {edge_index.shape[1]}")
    
    logger.info(f"预处理完成! 耗时: {(time.time()-start_time)/60:.2f} 分钟")

if __name__ == "__main__":
    main()