#!/bin/bash
#SBATCH -J watershed_train
#SBATCH -o stdout.%j
#SBATCH -e stderr.%j
#SBATCH --time=14-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --partition=a800x4       # 使用A800 GPU分区
#SBATCH --gres=gpu:4             # 请求4个GPU
#SBATCH --nodelist=gpu_03        # 指定使用gpu_03节点

echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Start time: $(date)"
echo "GPU allocated: $CUDA_VISIBLE_DEVICES"
echo "User: $USER"

# 建议的运行时环境变量
export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
# 可选：如需更详细 NCCL 日志，调试网络问题时开启
# export NCCL_DEBUG=INFO
# 可选：为DDP提供更详细的调试信息，对于 "unused parameter" 问题很有用
#export TORCH_DISTRIBUTED_DEBUG=INFO

cd ~/zhaocs/projects/watershed_causal_model/code

# 启动 4 进程（4 张 GPU）
torchrun --standalone --nnodes=1 --nproc_per_node=4 train_qhu_Version10.py

echo "End time: $(date)"