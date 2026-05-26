#!/bin/bash
#SBATCH -J watershed_train
#SBATCH -o stdout.%j
#SBATCH -e stderr.%j
#SBATCH --time=4-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=400G
#SBATCH --partition=a800x4       # 使用A800 GPU分区
#SBATCH --gres=gpu:4             # 请求4个GPU
#SBATCH --nodelist=gpu_03        # 指定使用gpu_03节点

# 记录作业信息
echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Start time: $(date)"
echo "GPU allocated: $CUDA_VISIBLE_DEVICES"
echo "User: $USER"

# 运行Python脚本
cd ~/zhaocs/projects/watershed_causal_model/code
torchrun --nproc_per_node=4 train_qhu.py
# 记录结束时间
echo "End time: $(date)"

