import os

# 路径配置
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("TP_HM_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODEL_DIR = os.environ.get("TP_HM_MODEL_DIR", os.path.join(PROJECT_ROOT, "models"))
OUTPUT_DIR = os.environ.get("TP_HM_OUTPUT_DIR", os.path.join(PROJECT_ROOT, "outputs"))
LOG_DIR = os.environ.get("TP_HM_LOG_DIR", os.path.join(PROJECT_ROOT, "logs"))
GEE_CSV_DIR = os.path.join(RAW_DATA_DIR, "gee_exports")
# 确保所有目录存在
for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODEL_DIR, OUTPUT_DIR, LOG_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# HydroBASINS数据路径
WATERSHEDS_DIR = os.path.join(RAW_DATA_DIR, "watersheds")
FINE_WATERSHED_PATH = os.path.join(WATERSHEDS_DIR, "tibet/tibet_09.shp")
MEDIUM_WATERSHED_PATH = os.path.join(WATERSHEDS_DIR, "tibet/tibet_07.shp")
COARSE_WATERSHED_PATH = os.path.join(WATERSHEDS_DIR, "tibet/tibet_05.shp")

# 预处理数据保存路径
RIVER_NETWORK_DIR = os.path.join(PROCESSED_DATA_DIR, "river_networks")
CAUSAL_NETWORK_DIR = os.path.join(PROCESSED_DATA_DIR, "causal_networks")
WATERSHED_HIERARCHY_PATH = os.path.join(PROCESSED_DATA_DIR, "watershed_hierarchy.pt")
FEATURES_DIR = os.path.join(PROCESSED_DATA_DIR, "features")

# 确保预处理数据目录存在
for dir_path in [RIVER_NETWORK_DIR, CAUSAL_NETWORK_DIR, FEATURES_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# 数据参数
INPUT_TIME_STEPS = 15  # 输入时间步长度(历史数据)
FORECAST_HORIZON = 3   # 预测时间步长度
VARIABLES = [
    'temp_c', 
    'pres', 
    'wind_speed', 'rhum',
    'mslp','cape','tcwv',
    'mfc','viwve','viwvn','q500','q850','u500','v500',
    'prec', 'evap', 'sro', 'ssro',
    'snow_depth', 'snow_melt', 'soil_temp',
    'transpiration', 'canopy_water', 'lai_hv', 'lai_lv',
    'srad', 'lrad', 'aod_total', 'aod_bc', 'aod_dust',
    'swvl1', 'swvl2'
]
# 空间范围参数(有shp数据就不需要先划分了)
LON_RANGE = (57, 151)  # 中国地区经度范围
LAT_RANGE = (1, 56)   # 中国地区纬度范围

#时间范围参数
TIME_RANGE = ("1980-01-01", "2019-12-31")  # 例如 ("1980-01-01", "2019-12-31")

# 多尺度参数
SCALES = ["fine", "medium", "coarse"]
SCALE_LEVELS = {"fine": 9, "medium": 6, "coarse": 3}  # HydroBASINS等级

# 可用于空间硬编码的属性列表
SPATIAL_FEATURES = [

    'UP_AREA',    # 上游面积
    'SUB_AREA',   # 流域面积
    'DIST_SINK',  # 到汇水点的距离
    'ENDO',    # 内陆流域标志
    'COAST',  # 海岸线标志
    'ORDER',  # 水系等级
    'SORT',  # 水系排序

]

# 因果分析参数
GRANGER_MAX_LAG = 15    # Granger因果检验最大滞后
GRANGER_P_THRESHOLD = 0.05  # 因果检验p值阈值
MIN_CORRELATION = 0.5  # 最小相关性阈值
CAUSAL_N_JOBS = 20      # 因果分析并行作业数

# 增加每个变量的数值变换策略（可按变量表调整）
VARIABLE_TRANSFORMS = {
    "prec": "log1p",
    "sro": "sqrt",  # 地表径流通常偏态分布，sqrt 可以适度压缩大值
    "ssro": "log1p",
    "evap": "log1p",
    "snow_depth": "log1p",
    "snow_melt": "log1p",
    "srad": "log1p",
    "lrad": "none",
    "wind_speed": "sqrt",  # 对应新变量名
    "temp_c": "none",     # 对应新变量名
    "tcwv": "none",       # 水汽总量
    "mslp": "none",       # 气压
    "aod_total": "log1p", # 气溶胶通常偏态分布，建议log1p
    "aod_bc": "log1p",
    "aod_dust": "log1p",
    "lai_hv": "none",     # 对应新变量名
    "lai_lv": "none",     # 对应新变量名
    "swvl1": "none",
    "swvl2": "none",
    "cape": "log1p",      # 对流可用位能：非负且极度右偏（0到几千），强烈建议 log1p
    "mfc": "none",        # 水汽通量散度：有正有负（辐合为负，辐散为正），必须 none
    "viwve": "none",      # 纬向水汽通量：有正负（东西向），必须 none
    "viwvn": "none",      # 经向水汽通量：有正负（南北向），必须 none
    "u500": "none",       # 纬向风：有正负，必须 none
    "v500": "none",       # 经向风：有正负，必须 none
    "q500": "none",       # 比湿：数值很小（0.00x），本身分布相对均匀，none 即可
    "q850": "none",       # 同上
}

# 模型架构参数
HIDDEN_DIM = 256        # 隐藏层维度
BLOCKS_PER_LEVEL = 2   # 每个尺度层的时空块数量
NUM_HEADS = 4          # 自注意力头数
DROPOUT = 0.1          # Dropout比例

# 训练参数
# 滑动窗口步长（样本间时间间隔），越大样本越少，训练越快
DATA_STRIDE = 3
BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 8
LEARNING_RATE = 1e-4
NUM_EPOCHS = 40
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
PATIENCE = 10          # 早停耐心值

# 单机多卡分布式训练（DDP）配置
USE_DDP = True          # 启用/关闭 DDP
DDP_BACKEND = "nccl"    # GPU 上推荐使用 nccl
NUM_DATA_WORKERS = 0    # 每进程 DataLoader 的工作线程数（总线程≈world_size*NUM_DATA_WORKERS）
PIN_MEMORY = False
PERSISTENT_WORKERS = True  # 仅当 NUM_DATA_WORKERS>0 时生效

# 建议设置为 10-20。这意味着每个节点只保留与它因果关系最强的 15 个输入边。
# 这将把百万级边数减少到 (节点数 * 15)，大幅降低显存和计算量。
CAUSAL_TOP_K = 15 

# [新增 2] 变量权重 - 解决水文变量预测差的问题
# 给难预测的通量变量（降水、径流等）更高的权重，强迫模型关注它们
# 对应 VARIABLES 列表的顺序
VARIABLE_WEIGHTS = {
    """ 'prec': 20.0,       # 降水最难，权重最大
    'sro': 10.0,        # 地表径流
    'ssro': 10.0,       # 地下径流
    'evap': 5.0,        # 蒸发
    'snow_depth': 5.0,
    'snow_melt': 5.0,
    # 其他状态变量保持默认权重 1.0
    'temp_c': 1.0,
    'pres': 1.0, """
    # ... 其他未列出的变量默认为 1.0
}

# 【新增】：断点续训开关
RESUME_TRAINING = False # 设为 True 则自动寻找 best_model.pt 继续训练；设为 False 则强制从头开始
