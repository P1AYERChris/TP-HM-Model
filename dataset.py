import os
import logging
import numpy as np
import pandas as pd
import xarray as xr
import torch
from torch.utils.data import Dataset, DataLoader
from shapely.geometry import Point
import time
import glob
from tqdm import tqdm
import gc
from config import *

# 配置日志
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, 'data_loader.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def check_nc_files(data_dir):
    """检查目录中的NC文件并返回基本信息"""
    nc_files = sorted(glob.glob(os.path.join(data_dir, "*.nc")))
    
    if not nc_files:
        logger.warning(f"在 {data_dir} 中未找到NC文件")
        return []
    
    file_info = []
    
    for nc_file in nc_files:
        try:
            ds = xr.open_dataset(nc_file)
            info = {
                'file': os.path.basename(nc_file),
                'vars': list(ds.data_vars.keys()),
                'coords': list(ds.coords),
                'dims': {dim: ds.dims[dim] for dim in ds.dims}
            }
            file_info.append(info)
            ds.close()
        except Exception as e:
            logger.error(f"检查文件 {os.path.basename(nc_file)} 时出错: {str(e)}")
    
    return file_info

def load_multi_var_nc_files(data_dir, nc_files=None, 
                           lon_range=LON_RANGE, lat_range=LAT_RANGE,
                           time_range=None):
    """从包含多变量的NC文件中加载数据"""
    if nc_files is None:
        nc_files = sorted(glob.glob(os.path.join(data_dir, "*.nc")))
    else:
        nc_files = [os.path.join(data_dir, f) for f in nc_files]
    
    if not nc_files:
        raise FileNotFoundError(f"在 {data_dir} 中未找到NC文件")
    
    logger.info(f"开始加载 {len(nc_files)} 个NC文件: {[os.path.basename(f) for f in nc_files]}")
    
    all_var_data = []
    all_var_names = []
    coord_info = None
    
    for nc_file in nc_files:
        try:
            logger.info(f"打开文件: {os.path.basename(nc_file)}")
            ds = xr.open_dataset(nc_file)
            
            logger.info(f"文件中的变量: {list(ds.data_vars.keys())}")
            logger.info(f"文件中的坐标: {list(ds.coords)}")
            
            lon_name = next((name for name in ds.coords if name.lower() in ['lon', 'longitude']), None)
            lat_name = next((name for name in ds.coords if name.lower() in ['lat', 'latitude']), None)
            time_name = next((name for name in ds.coords if name.lower() in ['time', 'valid_time']), None)
            
            if not lon_name or not lat_name:
                logger.error(f"无法识别经纬度坐标，跳过文件: {os.path.basename(nc_file)}")
                continue
                
            logger.info(f"使用坐标: 经度={lon_name}, 纬度={lat_name}, 时间={time_name}")
            logger.info(f"应用空间范围筛选: 经度={lon_range}, 纬度={lat_range}")
            
            ds_subset = ds.sel(
                **{lon_name: slice(lon_range[0], lon_range[1]),
                   lat_name: slice(lat_range[1], lat_range[0])}
            )
            
            if time_range and time_name:
                logger.info(f"应用时间范围筛选: {time_range}")
                ds_subset = ds_subset.sel(**{time_name: slice(time_range[0], time_range[1])})
            
            for var_name in ds_subset.data_vars:
                logger.info(f"提取变量: {var_name}")
                var_data = ds_subset[var_name].values
                
                if not np.issubdtype(var_data.dtype, np.floating):
                    var_data = var_data.astype(np.float32)
                
                all_var_data.append(var_data)
                all_var_names.append(var_name)
                
                if coord_info is None:
                    coord_info = {
                        'lon': ds_subset[lon_name].values,
                        'lat': ds_subset[lat_name].values
                    }
                    if time_name:
                        coord_info['time'] = ds_subset[time_name].values
                        if len(coord_info['time']) > 0:
                            try:
                                time_start = pd.to_datetime(coord_info['time'][0])
                                time_end = pd.to_datetime(coord_info['time'][-1])
                                logger.info(f"数据时间范围: {time_start} 到 {time_end}")
                            except:
                                logger.info(f"时间数据不是标准格式，无法格式化显示")
            ds.close()
            
        except Exception as e:
            logger.error(f"处理文件 {os.path.basename(nc_file)} 时出错: {str(e)}")
            continue
    
    if not all_var_data:
        raise ValueError("未能成功加载任何变量，请检查NC文件格式")
    
    shapes = [data.shape for data in all_var_data]
    if len(set(shapes)) > 1:
        logger.warning(f"变量形状不一致: {list(zip(all_var_names, shapes))}")
        common_shape = max(shapes, key=shapes.count)
        logger.info(f"使用最常见形状: {common_shape}")
        
        filtered_data = []
        filtered_names = []
        for i, data in enumerate(all_var_data):
            if data.shape == common_shape:
                filtered_data.append(data)
                filtered_names.append(all_var_names[i])
            else:
                logger.warning(f"跳过形状不一致的变量: {all_var_names[i]}, 形状: {data.shape}")
        
        all_var_data = filtered_data
        all_var_names = filtered_names
    
    reshaped_data = []
    for i, data in enumerate(all_var_data):
        if len(data.shape) == 3:
            reshaped_data.append(data)
        elif len(data.shape) == 2:
            reshaped_data.append(data.reshape(1, *data.shape))
            logger.info(f"为变量 {all_var_names[i]} 添加时间维度")
        else:
            logger.warning(f"变量 {all_var_names[i]} 形状异常: {data.shape}，尝试调整")
            if len(data.shape) == 4 and data.shape[0] == 1:
                reshaped_data.append(data[0])
            else:
                logger.error(f"无法处理变量 {all_var_names[i]} 的形状，跳过")
                continue
    
    if not reshaped_data:
        raise ValueError("处理后没有可用的变量数据")
    
    try:
        combined_data = np.stack(reshaped_data, axis=-1).astype(np.float32)
        logger.info(f"成功创建形状为 {combined_data.shape} 的数据数组，包含变量: {all_var_names}")
        if len(combined_data.shape) == 4:
            time_steps, lat_size, lon_size, var_count = combined_data.shape
            logger.info(f"数据维度: [时间步={time_steps}, 纬度点数={lat_size}, 经度点数={lon_size}, 变量数={var_count}]")
        return combined_data, coord_info, all_var_names
    except Exception as e:
        logger.error(f"创建组合数据数组时出错: {str(e)}")
        raise ValueError(f"无法组合变量数据: {str(e)}")

def rasterized_grid_to_watershed(nc_dataset, watershed_gdf, variables=None, aggregation_method='mean', n_jobs=32, batch_size=10):
    """使用栅格化方法将网格数据聚合到流域尺度"""
    from rasterio import features
    from affine import Affine
    import numpy as np
    import time
    import pandas as pd
    from joblib import Parallel, delayed
    
    start_time = time.time()
    logger.info(f"开始使用高并行栅格化方法将网格数据聚合到{len(watershed_gdf)}个流域...")
    
    lon_name = next((name for name in nc_dataset.coords if name.lower() in ['lon', 'longitude']), 'lon')
    lat_name = next((name for name in nc_dataset.coords if name.lower() in ['lat', 'latitude']), 'lat')
    time_name = next((name for name in nc_dataset.coords if name.lower() in ['time', 'valid_time']), 'time')
    
    lons = nc_dataset[lon_name].values
    lats = nc_dataset[lat_name].values
    times = nc_dataset[time_name].values
    
    if variables is None:
        variables = list(nc_dataset.data_vars.keys())
    else:
        variables = [var for var in variables if var in nc_dataset.data_vars]
        
    logger.info(f"处理变量: {variables}")
    
    res_x = (lons[-1] - lons[0]) / (len(lons) - 1) if len(lons) > 1 else 1.0
    res_y = (lats[-1] - lats[0]) / (len(lats) - 1) if len(lats) > 1 else 1.0
    transform = Affine.translation(lons[0] - res_x/2, lats[0] - res_y/2) * Affine.scale(res_x, res_y)
    
    logger.info("栅格化流域边界...")
    watershed_ids = watershed_gdf['HYBAS_ID'].tolist()
    shapes = [(geom, idx) for idx, geom in enumerate(watershed_gdf.geometry)]
    
    watershed_raster = features.rasterize(
        shapes=shapes,
        out_shape=(len(lats), len(lons)),
        transform=transform,
        fill=-1,
        all_touched=True,
        dtype=np.int32
    )
    
    logger.info(f"创建栅格掩码完成，开始准备流域索引...")
    valid_basin_count = 0
    for idx in range(len(watershed_ids)):
        mask = watershed_raster == idx
        if np.any(mask):
            valid_basin_count += 1
    
    logger.info(f"{valid_basin_count}/{len(watershed_ids)}个流域有对应像素")
    
    def process_time_batch(time_indices):
        results = []
        for t in time_indices:
            time_val = times[t]
            rows = []
            var_data_dict = {}
            for var in variables:
                var_data_dict[var] = nc_dataset[var].isel({time_name: t}).values
            
            for idx, watershed_idx in enumerate(watershed_ids):
                mask = watershed_raster == idx
                if not np.any(mask):
                    values = {var: np.nan for var in variables}
                    values.update({'watershed_id': watershed_idx, 'time': time_val})
                    rows.append(values)
                    continue
                
                values = {'watershed_id': watershed_idx, 'time': time_val}
                for var in variables:
                    var_data = var_data_dict[var]
                    basin_values = var_data[mask]
                    valid_values = basin_values[~np.isnan(basin_values)]
                    
                    if len(valid_values) == 0:
                        values[var] = np.nan
                        continue
                        
                    if aggregation_method == 'mean':
                        values[var] = np.mean(valid_values)
                    elif aggregation_method == 'sum':
                        values[var] = np.sum(valid_values)
                    elif aggregation_method == 'max':
                        values[var] = np.max(valid_values)
                    elif aggregation_method == 'min':
                        values[var] = np.min(valid_values)
                    else:
                        values[var] = np.mean(valid_values)
                rows.append(values)
            
            if rows:
                batch_df = pd.DataFrame(rows)
                results.append(batch_df)
        
        if results:
            return pd.concat(results, ignore_index=True)
        else:
            return None
    
    n_times = len(times)
    batches = []
    for i in range(0, n_times, batch_size):
        batches.append(list(range(i, min(i + batch_size, n_times))))
    
    logger.info(f"将{n_times}个时间步分为{len(batches)}个批次进行并行处理")
    logger.info(f"使用{n_jobs}个并行进程进行处理...")
    
    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(process_time_batch)(batch) for batch in batches
    )
    
    result_dfs = [df for df in results if df is not None]
    if result_dfs:
        result_df = pd.concat(result_dfs, ignore_index=True)
        logger.info(f"聚合完成，结果形状: {result_df.shape}，耗时: {time.time() - start_time:.2f}秒")
        return result_df
    else:
        logger.warning("聚合结果为空!")
        return pd.DataFrame()
    
def log_memory_usage(message=""):
    import psutil
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    rss_gb = mem_info.rss / (1024 * 1024 * 1024)
    vms_gb = mem_info.vms / (1024 * 1024 * 1024)
    logger.info(f"内存使用 ({message}): RSS={rss_gb:.1f}GB, VMS={vms_gb:.1f}GB")

class WatershedDataset(Dataset):
    """通用水文预测数据集"""
    def __init__(self, data_source, basin_ids, variables, input_time_steps, forecast_horizon, 
                 mode='train', train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, stride=1,
                 memmap_meta_path=None):
        super().__init__()
        self.variables = variables
        self.input_time_steps = input_time_steps
        self.forecast_horizon = forecast_horizon
        self.mode = mode
        
        if memmap_meta_path is not None and os.path.exists(memmap_meta_path):
            if mode == 'train': logger.info(f"[{mode}] 使用 Memmap 模式加载数据...")
            meta = torch.load(memmap_meta_path)
            self.data = np.memmap(meta['path'], dtype=meta['dtype'], mode='r', shape=meta['shape'])
            matrix_node_map = {bid: i for i, bid in enumerate(meta['sorted_fine_ids'])}
            self.node_indices = []
            for bid in basin_ids:
                if bid in matrix_node_map:
                    self.node_indices.append(matrix_node_map[bid])
            self.node_indices = np.array(self.node_indices)
            self.num_basins = len(self.node_indices)
            self.total_time_steps = self.data.shape[0]
            
        elif isinstance(data_source, np.ndarray) and len(data_source.shape) == 3:
            # 【神级优化】如果传入的直接是 3D 矩阵，直接零拷贝复用！
            if mode in ['val', 'test']: 
                logger.info(f"[{mode}] ♻️ 零拷贝复用已构建好的 3D 矩阵，跳过 Pivot!")
            self.data = data_source
            self.node_indices = np.arange(len(basin_ids))
            self.num_basins = len(basin_ids)
            self.total_time_steps = self.data.shape[0]

        else:
            if mode == 'train': logger.info(f"[{mode}] 使用 DataFrame 模式加载数据...")
            # 【修改】由于我们在主脚本已经过滤过了，这里直接使用浅拷贝(deep=False)
            # 浅拷贝不仅几乎 0 耗时，而且不占用那 12.3 GB 的物理内存！
            if data_source['watershed_id'].nunique() == len(basin_ids):
                data_df = data_source.copy(deep=False)
            else:
                data_df = data_source[data_source['watershed_id'].isin(basin_ids)].copy()
            unique_ids = sorted(data_df['watershed_id'].unique())
            basin_id_to_idx = {bid: i for i, bid in enumerate(unique_ids)}
            self.num_basins = len(unique_ids)
            data_df['node_idx'] = data_df['watershed_id'].map(basin_id_to_idx)
            data_df = data_df.sort_values(['time', 'node_idx'])
            times = data_df['time'].unique()
            self.total_time_steps = len(times)
            self.data = np.zeros((self.total_time_steps, self.num_basins, len(variables)), dtype=np.float32)
            for i, var in enumerate(variables):
                if var in data_df.columns:
                    val_matrix = data_df.pivot(index='time', columns='node_idx', values=var).values
                    self.data[:, :, i] = val_matrix
            # 【极致内存优化】按变量维度切片，原地替换 NaN 和 Inf
            # 这样每次产生的 bool 掩码只有原来的 1/32 (约 138MB)，8个进程加起来也就 1GB，绝对不会 OOM！
            for i in range(self.data.shape[-1]):
                var_slice = self.data[:, :, i]
                
                # 找到 NaN 和 Inf 的位置并原地赋 0
                nan_mask = np.isnan(var_slice)
                if nan_mask.any():
                    var_slice[nan_mask] = 0.0
                    
                inf_mask = np.isinf(var_slice)
                if inf_mask.any():
                    var_slice[inf_mask] = 0.0
            self.node_indices = np.arange(self.num_basins)

        total_samples = self.total_time_steps - self.input_time_steps - self.forecast_horizon + 1
        indices = np.arange(0, total_samples, stride)
        n_train = int(len(indices) * train_ratio)
        n_val = int(len(indices) * val_ratio)
        
        if mode == 'train':
            self.sample_indices = indices[:n_train]
        elif mode == 'val':
            self.sample_indices = indices[n_train : n_train + n_val]
        else:
            self.sample_indices = indices[n_train + n_val :]

    def __len__(self):
        return len(self.sample_indices)

    def __getitem__(self, idx):
        t_start = self.sample_indices[idx]
        t_end_x = t_start + self.input_time_steps
        t_end_y = t_end_x + self.forecast_horizon
        
        chunk = self.data[t_start:t_end_y] 
        data_slice = chunk[:, self.node_indices, :]
        data_slice = np.nan_to_num(data_slice, nan=0.0)
        
        x = data_slice[:self.input_time_steps]
        y = data_slice[self.input_time_steps:]
        
        x = np.transpose(x, (1, 2, 0))
        y = np.transpose(y, (1, 2, 0))
        
        # [修复] 强制转换为连续的 float32，避免 Tensor 类型错误
        x = np.ascontiguousarray(x, dtype=np.float32)
        y = np.ascontiguousarray(y, dtype=np.float32)
        
        return torch.from_numpy(x), torch.from_numpy(y)

def get_dataloaders(data_df, basin_ids, variables, input_time_steps, forecast_horizon, 
                   batch_size=BATCH_SIZE, num_workers=4, stride=1,
                   pin_memory=False, persistent_workers=False, memmap_meta_path=None, sampler=None):
    
    if data_df is not None and not data_df.empty:
        data_source = data_df
        memmap_meta_path = None 
    else:
        data_source = None if (memmap_meta_path and os.path.exists(memmap_meta_path)) else data_df

    def _create_ds(mode):
        return WatershedDataset(
            data_source, basin_ids, variables, input_time_steps, forecast_horizon, 
            mode=mode, stride=stride, memmap_meta_path=memmap_meta_path
        )

    train_ds = _create_ds('train')
    val_ds = _create_ds('val')
    test_ds = _create_ds('test')

    train_shuffle = (sampler is None)
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=train_shuffle, 
                            num_workers=num_workers, pin_memory=pin_memory, 
                            persistent_workers=persistent_workers, sampler=sampler)
                            
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, 
                          num_workers=num_workers, pin_memory=pin_memory, 
                          persistent_workers=persistent_workers)
                          
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, 
                           num_workers=num_workers, pin_memory=pin_memory, 
                           persistent_workers=persistent_workers)
    
    return train_loader, val_loader, test_loader

def load_gee_csv_folder(csv_dir, file_pattern="*.csv"):
    """读取 GEE 导出的多个 CSV 文件并合并"""
    csv_files = sorted(glob.glob(os.path.join(csv_dir, file_pattern)))
    if not csv_files:
        logger.warning(f"在 {csv_dir} 没有找到 CSV 文件")
        return None

    logger.info(f"开始加载 {len(csv_files)} 个 GEE CSV 文件...")
    dfs = []
    for f in tqdm(csv_files, desc="读取CSV"):
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            logger.error(f"读取 {f} 失败: {e}")
    
    if not dfs:
        return None

    full_df = pd.concat(dfs, ignore_index=True)
    if 'HYBAS_ID' in full_df.columns:
        full_df.rename(columns={'HYBAS_ID': 'watershed_id'}, inplace=True)
    if 'date' in full_df.columns:
        full_df.rename(columns={'date': 'time'}, inplace=True)
    
    full_df['time'] = pd.to_datetime(full_df['time'])
    full_df.sort_values(['watershed_id', 'time'], inplace=True)
    
    numeric_cols = [c for c in full_df.columns if c not in ['watershed_id', 'time', '.geo', 'system:index']]
    full_df[numeric_cols] = full_df[numeric_cols].fillna(0.0)
    
    logger.info(f"GEE 数据加载完成。形状: {full_df.shape}")
    return full_df