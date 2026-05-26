#!/bin/bash
#SBATCH -J watershed_8gpu
#SBATCH -o stdout.%j
#SBATCH -e stderr.%j
#SBATCH --time=14-00:00:00
#SBATCH --nodes=1                 
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32        
#SBATCH --mem=450G                
#SBATCH --partition=a800x8        
#SBATCH --gres=gpu:8              
#SBATCH --nodelist=gpu_04         

echo "Job ID: $SLURM_JOB_ID"
echo "Running on node: $(hostname)"
echo "Start time: $(date)"
echo "GPU allocated: $CUDA_VISIBLE_DEVICES"

export OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

cd ~/zhaocs/projects/watershed_causal_model/code

# 直接启动 8 卡并行（不用改 timeout，也不用离线缓存）
torchrun --standalone --nnodes=1 --nproc_per_node=8 train.py

echo "End time: $(date)"