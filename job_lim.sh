#!/bin/bash
#SBATCH --job-name=lim
#SBATCH --partition=A30           # 24 GB, Ampere (bfloat16). 3090 also works. Qwen3-14B: sbatch -p A40 ...
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from ~/lim, with the run's settings, for example:
#   sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_PILOT=True job_lim.sh
set -e
source ~/envs/lim/bin/activate
export LD_LIBRARY_PATH=$HOME/envs/lim/syslib:$LD_LIBRARY_PATH   # our compute nodes have no libbz2; we keep a copy there
export HF_HUB_OFFLINE=1                       # compute nodes may have no internet: use the downloaded models
export LIM_REPO_DIR=$HOME/lim/lost-in-the-middle
export LIM_WORK=${LIM_WORK:-$HOME/lim/work}
export LIM_DTYPE=${LIM_DTYPE:-bfloat16}
export LIM_ANALYZE=False                      # the analysis runs once at the end, with job_analyze.sh
export MPLBACKEND=Agg
echo "job $SLURM_JOB_ID on $(hostname): $LIM_MODEL ${LIM_NDOCS:-20} docs ${LIM_DISTRACTORS:-retrieved} pilot=${LIM_PILOT:-True} n=${LIM_N:-1000}"
nvidia-smi
python lim_experiment.py
