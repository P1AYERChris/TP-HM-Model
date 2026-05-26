import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
import math
from torch_scatter import scatter_add, scatter_softmax
from torch.utils.checkpoint import checkpoint # [关键] 引入检查点
from torch.amp import autocast
# 尝试导入 logger，如果失败则使用默认
try:
    from dataset import logger
except Exception:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

# =========================
# 显存监控工具
# =========================
class MemoryMonitor:
    def __init__(self, tag="", active=False):
        self.tag = tag
        self.active = active
        
    def __enter__(self):
        if self.active:
            torch.cuda.synchronize()
            self.mem_start = torch.cuda.memory_allocated() / (1024**3)
            
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.active:
            torch.cuda.synchronize()
            mem_end = torch.cuda.memory_allocated() / (1024**3)
            peak = torch.cuda.max_memory_allocated() / (1024**3)
            logger.info(f"[MEM-{self.tag}] Start: {self.mem_start:.2f}GB | End: {mem_end:.2f}GB | Peak: {peak:.2f}GB")

# =========================
# 基础图算子
# =========================
class RiverGraphConv(MessagePassing):
    def __init__(self, hidden_dim, edge_attr_dim=1):
        super().__init__(aggr='add')
        self.lin = nn.Linear(hidden_dim, hidden_dim)
        self.update_lin = nn.Linear(hidden_dim * 2, hidden_dim)
        self.edge_encoder = nn.Linear(edge_attr_dim, 1) if edge_attr_dim > 1 else nn.Identity()
        self.gate = nn.Parameter(torch.ones(1) * 0.3)

    def forward(self, x, edge_index, edge_attr):
        if hasattr(edge_attr, 'size') and len(edge_attr.size()) > 1:
            edge_weight = self.edge_encoder(edge_attr).squeeze(-1)
        else:
            edge_weight = edge_attr
        gate_value = torch.sigmoid(self.gate)
        mixed_weight = torch.clamp(gate_value * edge_weight, 0.0, 1.0)
        mixed_weight = mixed_weight.to(x.dtype)
        
        # 优化：在节点维度完成映射，避开边维度的庞大运算
        x_trans = self.lin(x)
        return self.propagate(edge_index, x=x, x_trans=x_trans, edge_weight=mixed_weight)

    def message(self, x_trans_j, edge_weight):
        return edge_weight.view(-1, 1) * x_trans_j

    def update(self, aggr_out, x):
        out = self.update_lin(torch.cat([aggr_out, x], dim=-1))
        return F.leaky_relu(out, 0.01)

class CausalGraphConv(MessagePassing):
    def __init__(self, hidden_dim):
        super().__init__(aggr='add')
        self.lin = nn.Linear(hidden_dim, hidden_dim)
        self.update_lin = nn.Linear(hidden_dim * 2, hidden_dim)
        self.gate = nn.Parameter(torch.ones(1) * 0.3)

    def forward(self, x, edge_index, edge_weight):
        gate_value = torch.sigmoid(self.gate)
        mixed_weight = torch.clamp(gate_value * edge_weight, 0.0, 1.0)
        mixed_weight = mixed_weight.to(x.dtype)
        
        # 优化：在节点维度完成映射
        x_trans = self.lin(x)
        return self.propagate(edge_index, x=x, x_trans=x_trans, edge_weight=mixed_weight)

    def message(self, x_trans_j, edge_weight):
        return edge_weight.view(-1, 1) * x_trans_j

    def update(self, aggr_out, x):
        out = self.update_lin(torch.cat([aggr_out, x], dim=-1))
        return F.leaky_relu(out, 0.01)

# =========================
# 池化/反池化 (保持不变)
# =========================
class GraphPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.score_layer = nn.Linear(hidden_dim, 1)

    def forward(self, x, hierarchy_mapping):
        B, NF, Fm, H = x.shape
        device = x.device
        if not hierarchy_mapping:
            return torch.zeros(B, 0, Fm, H, device=device, dtype=x.dtype)

        if not hasattr(self, '_pool_src_idx') or id(getattr(self, '_pool_map', None)) != id(hierarchy_mapping):
            self._pool_map = hierarchy_mapping
            src_nodes, dest_nodes = [], []
            for coarse_idx, fine_list in hierarchy_mapping.items():
                valid_fine_nodes = [fn for fn in fine_list if fn < NF]
                if valid_fine_nodes:
                    src_nodes.extend(valid_fine_nodes)
                    dest_nodes.extend([coarse_idx] * len(valid_fine_nodes))
            
            self.register_buffer('_pool_src_idx', torch.tensor(src_nodes, dtype=torch.long, device=device))
            self.register_buffer('_pool_dest_idx', torch.tensor(dest_nodes, dtype=torch.long, device=device))

        if self._pool_src_idx.numel() == 0:
            max_key = max(hierarchy_mapping.keys()) if hierarchy_mapping else -1
            NC = max_key + 1
            return torch.zeros(B, NC, Fm, H, device=device, dtype=x.dtype)
        
        scores = self.score_layer(x.mean(dim=2))
        pooled_feats = x[:, self._pool_src_idx]
        pooled_scores = scores[:, self._pool_src_idx]
        weights = scatter_softmax(pooled_scores, self._pool_dest_idx, dim=1)
        weighted_feats = pooled_feats * weights.unsqueeze(-1)
        num_coarse_nodes = self._pool_dest_idx.max().item() + 1
        dest_idx_expanded = self._pool_dest_idx.unsqueeze(0).expand(B, -1)
        out = torch.zeros(B, num_coarse_nodes, Fm, H, device=device, dtype=x.dtype)
        out.scatter_add_(1, dest_idx_expanded.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, Fm, H), weighted_feats)
        return out

class GraphUnpooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.feature_transform = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )

    def forward(self, x, hierarchy_mapping, num_fine_nodes):
        B, NC, Fm, H = x.shape
        device = x.device
        
        if not hasattr(self, '_unpool_src_idx') or id(getattr(self, '_unpool_map', None)) != id(hierarchy_mapping):
            self._unpool_map = hierarchy_mapping
            src_nodes, dest_nodes = [], []
            for coarse_idx, fine_list in hierarchy_mapping.items():
                if coarse_idx < NC:
                    valid_fine_nodes = [fn for fn in fine_list if fn < num_fine_nodes]
                    if valid_fine_nodes:
                        src_nodes.extend([coarse_idx] * len(valid_fine_nodes))
                        dest_nodes.extend(valid_fine_nodes)
            
            self.register_buffer('_unpool_src_idx', torch.tensor(src_nodes, dtype=torch.long, device=device))
            self.register_buffer('_unpool_dest_idx', torch.tensor(dest_nodes, dtype=torch.long, device=device))

        if self._unpool_src_idx.numel() == 0:
            return torch.zeros(B, num_fine_nodes, Fm, H, device=device, dtype=x.dtype)

        x_tf = self.feature_transform(x.reshape(-1, H)).reshape(B, NC, Fm, H)
        src_feats = torch.index_select(x_tf, 1, self._unpool_src_idx)
        out = torch.zeros(B, num_fine_nodes, Fm, H, device=device, dtype=x.dtype)
        dest_idx_expanded = self._unpool_dest_idx.unsqueeze(0).unsqueeze(-1).unsqueeze(-1).expand(B, -1, Fm, H)
        out.scatter_add_(1, dest_idx_expanded, src_feats)
        return out

# =========================
# SpatioTemporalBlock (核心优化)
# =========================
class SpatioTemporalBlock(nn.Module):
    def __init__(self, hidden_dim, time_steps, num_features,
                 edge_attr_dim=4, debug=False, use_checkpointing=True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_features = num_features
        self.time_steps = time_steps
        self.debug = debug
        self.use_checkpointing = use_checkpointing # DDP中我们也保留这个开关
        
        self.per_feature_norm = nn.LayerNorm(hidden_dim)

        self.time_pos_enc = nn.Parameter(
            self._build_sin_cos(time_steps, hidden_dim),
            requires_grad=False
        )

        # 修改为膨胀卷积，不增加参数量的同时扩大感受野，捕捉更长期的降雨累积效应
        self.temporal_conv = nn.Conv1d(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            kernel_size=3,
            padding=2,
            dilation=2, # 膨胀率
            groups=1
        )

        self.river_conv = RiverGraphConv(hidden_dim, edge_attr_dim)
        self.causal_conv = CausalGraphConv(hidden_dim)

        self.spatial_fuse = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU()
        )

        self.feature_emb = nn.Embedding(num_features, hidden_dim)
        nn.init.normal_(self.feature_emb.weight, mean=0.0, std=0.02)

        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def _build_sin_cos(self, T, H):
        pe = torch.zeros(1, 1, T, H)
        pos = torch.arange(0, T).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, H, 2).float() * -(math.log(10000.0) / H))
        H_even = (H // 2) * 2
        pe[..., 0:H_even:2] = torch.sin(pos * div[:H_even // 2])
        pe[..., 1:H_even:2] = torch.cos(pos * div[:H_even // 2])
        if H % 2 == 1:
            pe[..., -1] = torch.sin(pos * div[-1])
        return pe 

    # [核心修改] 将图扩展（Expand）逻辑放到这里面
    # 【神级修复】：强制重计算过程保持 FP16 混合精度，避免显存翻倍导致 PCIe 堵死！
    @autocast('cuda')
    def _run_single_step(self, x_t_slice, feat_t_slice, emb, 
                         # 传入基础图（未扩展的）
                         base_river_edge_index, base_river_edge_attr,
                         base_causal_edge_index, base_causal_edge_weight):
        
        B, N, H = x_t_slice.shape
        _, _, Fm, _ = feat_t_slice.shape
        device = x_t_slice.device

        # --- 1. 即时扩展 River 图 ---
        # 显存消耗：Batch_Size * Edges，但仅在此函数作用域内存在
        river_offsets = torch.arange(0, B, device=device) * N
        river_edge_index_b = base_river_edge_index.unsqueeze(0) + river_offsets.view(-1, 1, 1)
        river_edge_index_b = river_edge_index_b.transpose(0, 1).reshape(2, -1)
        
        if base_river_edge_attr.numel() > 0:
            river_edge_attr_b = base_river_edge_attr.repeat(B, 1)
        else:
            river_edge_attr_b = base_river_edge_attr

        x_t_flat = x_t_slice.reshape(B * N, H)
        watershed_upd_flat = self.river_conv(x_t_flat, river_edge_index_b, river_edge_attr_b)
        watershed_upd = watershed_upd_flat.reshape(B, N, H)

        # --- 2. 即时扩展 Causal 图 ---
        num_causal_nodes = N * Fm
        causal_offsets = torch.arange(0, B, device=device) * num_causal_nodes
        causal_edge_index_b = base_causal_edge_index.unsqueeze(0) + causal_offsets.view(-1, 1, 1)
        causal_edge_index_b = causal_edge_index_b.transpose(0, 1).reshape(2, -1)
        
        if base_causal_edge_weight.numel() > 0:
            causal_edge_weight_b = base_causal_edge_weight.repeat(B)
        else:
            causal_edge_weight_b = base_causal_edge_weight

        feat_nodes = feat_t_slice + emb.unsqueeze(0).unsqueeze(0)
        causal_nodes_in = feat_nodes.reshape(B * N * Fm, H)
        
        feat_nodes_upd_flat = self.causal_conv(causal_nodes_in, causal_edge_index_b, causal_edge_weight_b)
        feat_nodes_upd = feat_nodes_upd_flat.reshape(B, N, Fm, H)
        feat_nodes_upd = self.per_feature_norm(feat_nodes_upd)
        
        causal_pooled = feat_nodes_upd.mean(dim=2)

        # --- 3. 融合 ---
        fused = self.spatial_fuse(torch.cat([watershed_upd, causal_pooled], dim=-1))
        
        return fused, feat_nodes_upd

    def forward(self, x_global, per_feature_x,
                river_edge_index, river_edge_attr,
                causal_edge_index, causal_edge_weight):
        
        with MemoryMonitor("STBlock-Start", active=self.debug):
            B, N, H, T = x_global.shape
            _, _, Fm, _, _ = per_feature_x.shape
            
            # 时间分支 (先计算，不checkpont，比较轻量)
            x_t = x_global.permute(0, 1, 3, 2)
            x_t = x_t + self.time_pos_enc.to(x_t.dtype)
            x_bn_th = x_t.reshape(B * N, T, H).transpose(1, 2)
            x_temporal = self.temporal_conv(x_bn_th)
            x_temporal = x_temporal.transpose(1, 2).reshape(B, N, T, H)

            spatial_outputs_over_time = []
            per_feature_outputs_over_time = []
            
            emb = self.feature_emb.weight.to(per_feature_x.dtype)

            # 【神級優化】：使用 unbind 替代迴圈切片，徹底消滅 1476GB 的 SliceBackward 零矩陣！
            # 同時完美避開了圖卷積的時間折疊 OOM 風險
            x_global_list = x_global.unbind(dim=-1)
            per_feature_list = per_feature_x.unbind(dim=-1)

            # 循環時間步
            for t in range(T):
                # 直接從 List 取值，PyTorch 反向傳播會用極速的 Stack 處理
                x_t_slice = x_global_list[t]
                feat_t_slice = per_feature_list[t]

                # 传入未扩展的基础图，在内部进行扩展+计算
                # 这样 Checkpoint 机制会生效：内部产生的大图在 forward 结束即释放
                if self.use_checkpointing and self.training:
                    # x_t_slice 需要 requires_grad=True 才能触发 checkpoint
                    fused, feat_nodes_upd = checkpoint(
                        self._run_single_step,
                        x_t_slice, feat_t_slice, emb,
                        river_edge_index, river_edge_attr,
                        causal_edge_index, causal_edge_weight,
                        use_reentrant=False
                    )
                else:
                    fused, feat_nodes_upd = self._run_single_step(
                        x_t_slice, feat_t_slice, emb,
                        river_edge_index, river_edge_attr,
                        causal_edge_index, causal_edge_weight
                    )

                spatial_outputs_over_time.append(fused)
                per_feature_outputs_over_time.append(feat_nodes_upd)

            x_spatial = torch.stack(spatial_outputs_over_time, dim=-1)
            per_feature_updated = torch.stack(per_feature_outputs_over_time, dim=-1)

            x_temp_flat = x_temporal.reshape(B * N * T, H)
            x_spatial_flat = x_spatial.permute(0, 1, 3, 2).reshape(B * N * T, H)
            fused = self.fusion(torch.cat([x_temp_flat, x_spatial_flat], dim=-1))
            x_out = fused.reshape(B, N, T, H).permute(0, 1, 3, 2)

        return x_out, per_feature_updated

# =========================
# 预测头 (保持不变)
# =========================
class PhysicallyInformedPrediction(nn.Module):
    def __init__(self, hidden_dim, forecast_horizon, debug=False):
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.scale = nn.Parameter(torch.ones(1) * 0.5)
        self.projection = nn.Linear(hidden_dim, forecast_horizon)
        self.debug = debug

    def forward(self, x):
        x = self.pre_norm(x)
        x = x * self.scale
        logits = self.projection(x)
        out = torch.sigmoid(logits)
        return out

# =========================
# 预测头 (核心修改：完美适配降维的多头分组解码器)
# =========================
class GroupedPhysicallyInformedPrediction(nn.Module):
    def __init__(self, hidden_dim, forecast_horizon, variables, debug=False):
        super().__init__()
        self.pre_norm = nn.LayerNorm(hidden_dim)
        self.scale = nn.Parameter(torch.ones(1) * 0.5)
        self.forecast_horizon = forecast_horizon
        self.num_features = len(variables)
        self.debug = debug

        # 1. 定义降水等通量变量名单
        flux_vars = ['prec', 'evap', 'sro', 'ssro', 'snow_depth', 'snow_melt', 'transpiration', 'canopy_water']
        
        # 2. 提取它们在 VARIABLES 列表中的绝对索引
        self.flux_indices = [i for i, v in enumerate(variables) if v in flux_vars]
        self.state_indices = [i for i, v in enumerate(variables) if v not in flux_vars]

        # 3. 【修正】每个特征节点只需要独立预测 forecast_horizon 个值
        self.proj_flux = nn.Linear(hidden_dim, forecast_horizon)
        self.proj_state = nn.Linear(hidden_dim, forecast_horizon)

    def forward(self, x):
        # 外部传入的 x 已经被展平为 [B * N * Fm, hidden_dim]
        x = self.pre_norm(x)
        x = x * self.scale
        
        # 1. 【核心修正】将其还原出独立的特征维度: [B*N, Fm, hidden_dim]
        x_reshaped = x.view(-1, self.num_features, x.shape[-1])
        
        # 2. 提取不同组的特征节点进行独立预测
        x_flux = x_reshaped[:, self.flux_indices, :]   # shape: [B*N, len(flux), hidden_dim]
        x_state = x_reshaped[:, self.state_indices, :] # shape: [B*N, len(state), hidden_dim]
        
        # 3. 分组预测 (Linear层会自动作用于最后一个维度 hidden_dim -> forecast_horizon)
        logits_flux = self.proj_flux(x_flux)     # shape: [B*N, len(flux), forecast_horizon]
        logits_state = self.proj_state(x_state)  # shape: [B*N, len(state), forecast_horizon]
        
        out_flux = torch.sigmoid(logits_flux)
        out_state = torch.sigmoid(logits_state)
        
        # 4. 重组容器: [B*N, Fm, forecast_horizon]，同时保持混合精度数据类型
        out_combined = torch.zeros(
            x_reshaped.shape[0], 
            self.num_features, 
            self.forecast_horizon, 
            device=x.device, 
            dtype=out_flux.dtype
        )
        
        # 5. 按照原始变量索引把预测值塞回去
        out_combined[:, self.flux_indices, :] = out_flux
        out_combined[:, self.state_indices, :] = out_state
        
        # 6. 【核心修正】展平回 [B * N * Fm, forecast_horizon]，完美适配外部的 reshape 需求
        return out_combined.view(-1, self.forecast_horizon)
    
# =========================
# 损失 (保持不变)
# =========================
class HydrologicalLoss(nn.Module):
    def __init__(self, variables=None, device=None, target_var='sro'):
        super().__init__()
        self.variables = variables
        self.num_vars = len(variables) if variables else 32
        self.mse = nn.MSELoss(reduction='none') 
        
        # 【理論落地：同方差不確定性加權參數】
        # 初始化可學習的對數方差參量 log(sigma^2)。初始化為 0 代表初始權重均等。
        # 這裡必須使用 nn.Parameter，使其能被優化器在反向傳播中動態更新！
        self.log_vars = nn.Parameter(torch.zeros(self.num_vars))

    def forward(self, pred, target):
        # 1. 基礎 MSE 誤差矩陣 [B, N, Fm, T]
        base_loss = self.mse(pred, target)
        
        # 2. 保留極其溫和的水文不對稱引導（不再使用暴力的平方級洪峰懲罰）
        # 僅對漏報洪峰給予微小的懲罰（權重設為 1.5 倍），防止模型在平水期偷懶，但絕不引發梯度海嘯
        under_predict_mask = (target > pred).float()
        hydro_weight = 1.0 + 0.5 * under_predict_mask
        weighted_loss = base_loss * hydro_weight
        
        # 3. 按變量維度求均值，得到每個變量獨立的 Loss，shape: [Fm]
        # 維度 0:Batch, 1:Nodes, 3:TimeSteps，保留維度 2:Features (變量維度)
        var_losses = weighted_loss.mean(dim=(0, 1, 3))
        
        # 4. 【核心機制：貝葉斯動態加權】
        # 公式: L_total = sum( 1/(2*exp(log_var)) * L_i + log_var/2 )
        # 當某個變量（如徑流）極難擬合時，優化器會自動增大其 log_var，從而降低該項帶來的破壞性梯度
        precision = torch.exp(-self.log_vars)
        dynamic_loss = 0.5 * precision * var_losses + 0.5 * self.log_vars
        
        # 最終返回所有變量動態平衡後的總損失 (使用 sum 進行多任務匯總)
        return dynamic_loss.sum()
# =========================
# 主模型 (保持不变，确保参数透传)
# =========================
class GraphUNetDualTransformer(nn.Module):
    def __init__(self, hidden_dim, forecast_horizon, watershed_hierarchy,
                 num_features, basin_ids, time_steps,
                 blocks_per_level=2, edge_attr_dim=4,
                 dropout=0.2, debug=False, 
                 use_checkpointing=True,
                 variables=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.forecast_horizon = forecast_horizon
        self.num_features = num_features
        self.time_steps = time_steps
        self.basin_ids = basin_ids
        self.debug = debug
        self.use_checkpointing = use_checkpointing

        self.levels = len(watershed_hierarchy) + 1
        self.watershed_hierarchy = watershed_hierarchy

        self.dropout = nn.Dropout(dropout)

        self.feature_proj = nn.Linear(1, hidden_dim)
        self.feature_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, 1)
        )
        # 【物理直觉引导】：将初始偏置设为 0.5 (Sigmoid(0.5) ≈ 0.62)
        # 赋予宏观河网汇流稍微高一点的初始注意力，加速 sro 汇流路由的收敛
        self.global_gate = nn.Parameter(torch.ones(self.levels) * 0.5)
        self.global_fuse = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )

        # 时空块
        self.st_blocks = nn.ModuleList()
        for _level in range(self.levels):
            level_list = nn.ModuleList()
            for _ in range(blocks_per_level):
                level_list.append(
                    SpatioTemporalBlock(hidden_dim, time_steps, num_features,
                                        edge_attr_dim=edge_attr_dim, debug=debug,
                                        use_checkpointing=use_checkpointing)
                )
            self.st_blocks.append(level_list)

        self.level_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(self.levels)]
        )

        self.graph_pooling = nn.ModuleList(
            [GraphPooling(hidden_dim) for _ in range(self.levels - 1)]
        )
        self.graph_unpooling = nn.ModuleList(
            [GraphUnpooling(hidden_dim) for _ in range(self.levels - 1)]
        )
        # <--- [修改] 使用新的分组预测头，并传入 variables
        if variables is None:
            raise ValueError("必须传入 variables 列表以初始化分组解码器")
            
        # 【升级】启用物理解耦的分组预测头，让通量（径流/降水/蒸发）与状态（气温/气压）拥有独立的映射空间
        self.prediction_layer = GroupedPhysicallyInformedPrediction(
            hidden_dim=hidden_dim, 
            forecast_horizon=forecast_horizon, 
            variables=variables, 
            debug=debug
        )


    def _build_feature_attention_global(self, per_feature_x):
        B, N, Fm, H, T = per_feature_x.shape
        slice_t = per_feature_x.permute(0, 1, 4, 2, 3).contiguous()
        gate = self.feature_gate(slice_t)
        attn = torch.softmax(gate, dim=3)
        fused = (attn * slice_t).sum(dim=3)
        global_x = self.global_fuse(fused).permute(0, 1, 3, 2)
        return global_x

    def forward(self, x, multi_scale_graph_data, spatial_encoding=None):
        B, N, Fm, T = x.shape
        if self.debug:
            logger.info(f"=== [Start Forward] Input: {x.shape} ===")

        per_feature_latent = self.feature_proj(x.unsqueeze(-1))
        per_feature_latent = per_feature_latent.permute(0, 1, 2, 4, 3).contiguous()
        global_x = self._build_feature_attention_global(per_feature_latent)

        global_skips = []
        per_feature_skips = []
        node_counts = [N]

        current_global = global_x
        current_per_feature = per_feature_latent

        # ---------- 编码（下采样路径） ----------
        for lvl in range(self.levels):
            if lvl == 0:
                scale_name = 'fine'
            elif lvl == 1:
                scale_name = 'medium'
            else:
                scale_name = 'coarse'
            gdata = multi_scale_graph_data[scale_name]
            # 直接传递基础图索引，不扩展
            river_edge_index = gdata['river_edge_index']
            river_edge_attr = gdata['river_edge_attr']
            causal_edge_index = gdata['causal_edge_index']
            causal_edge_weight = gdata['causal_edge_weight']
            
            res_scale = 0.5
            for block in self.st_blocks[lvl]:
                block_out_global, block_out_per_feat = block(
                    current_global, current_per_feature,
                    river_edge_index, river_edge_attr,
                    causal_edge_index, causal_edge_weight
                )
                current_global = current_global + res_scale * block_out_global
                current_global = self.dropout(current_global)
                current_per_feature = current_per_feature + res_scale * block_out_per_feat

            # 归一化
            Bc, Nc, Hc, Tc = current_global.shape
            cg_flat = current_global.permute(0, 1, 3, 2).reshape(-1, Hc)
            cg_norm = self.level_norms[lvl](cg_flat)
            current_global = cg_norm.reshape(Bc, Nc, Tc, Hc).permute(0, 1, 3, 2)

            if spatial_encoding is not None:
                se = spatial_encoding.unsqueeze(0).unsqueeze(-1)
                if se.shape[1] == Nc:
                    current_global = current_global + se

            global_skips.append(current_global)
            per_feature_skips.append(current_per_feature)

            # 池化
            if lvl < self.levels - 1:
                hierarchy_map = self.watershed_hierarchy[lvl]
                _, n_nodes, f_nodes, h_dim, t_steps = current_per_feature.shape

                pooled_time = []
                pooled_time_per_feature = []
                # 【神級優化】：同樣使用 unbind 避免切片梯度開銷
                pf_list = current_per_feature.unbind(dim=-1)
                
                for tt in range(t_steps):
                    pf_t = pf_list[tt]
                    pooled_pf_t = self.graph_pooling[lvl](pf_t, hierarchy_map)
                    pooled_time_per_feature.append(pooled_pf_t)
                    
                    gate = self.feature_gate(pooled_pf_t)
                    attn = torch.softmax(gate, dim=2)
                    global_t = (attn * pooled_pf_t).sum(dim=2)
                    pooled_time.append(global_t)

                current_global = torch.stack(pooled_time, dim=-1)
                current_per_feature = torch.stack(pooled_time_per_feature, dim=-1)
                node_counts.append(current_global.size(1))

# ---------- 解码（上采样路径） ----------
        # 1. 处理最底层的 coarse 特征
        if current_per_feature.dim() == 5:
            pf_avg = current_per_feature.mean(dim=-1) # [B, N_coarse, Fm, H]
        else:
            pf_avg = current_per_feature
        # 【物理机制修复 1：在瓶颈层注入流域汇流特征】
        # 将空间宏观图（河网汇流）的特征取时间平均，获得 [B, N_coarse, H]
        cg_avg = current_global.mean(dim=-1) if current_global.dim() == 4 else current_global
        # 【針對微調 1】：激活您定義的門控參數，讓模型動態平衡因果產流與河網匯流！
        # 避免上游信號過強淹沒了本地的降水特徵
        gate_bottom = torch.sigmoid(self.global_gate[-1])
        current_pf = pf_avg + gate_bottom * cg_avg.unsqueeze(2)
        # 2. 逐级上采样 (UNet Decoder)
        for lvl in range(self.levels - 2, -1, -1):
            unpooled_pf = self.graph_unpooling[lvl](
                current_pf, self.watershed_hierarchy[lvl], node_counts[lvl]
            )
            # 微观变量自身的因果跳跃连接
            skip_pf = per_feature_skips[lvl]
            skip_pf_mean = skip_pf.mean(dim=-1)
            # 【物理机制修复 2：在跳跃连接中同步注入各层级的河网汇流特征】
            skip_cg = global_skips[lvl]
            skip_cg_mean = skip_cg.mean(dim=-1) # [B, Nc, H]
            # 融合：上一层上采样结果 + 本层微观因果特征 + 本层宏观河网汇流特征
            # 【針對微調 2】：在每一層都使用獨立的門控，精細化控制多尺度的水流匯聚
            gate_lvl = torch.sigmoid(self.global_gate[lvl])
            current_pf = unpooled_pf + skip_pf_mean + gate_lvl * skip_cg_mean.unsqueeze(2)
        # 3. 仅在最后的 fine 尺度进行一次预测 
        pred_in = current_pf.reshape(-1, self.hidden_dim)
        final_out = self.prediction_layer(pred_in).reshape(
            B, current_pf.size(1), self.num_features, self.forecast_horizon
        )
        return final_out
        
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)