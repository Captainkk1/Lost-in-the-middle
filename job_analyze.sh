#!/bin/bash
#SBATCH --job-name=lim-analyze
#SBATCH --partition=CPU
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Analyses every result file of one mode (main or pilot). No GPU, no model.
#   sbatch --export=ALL,LIM_PILOT=False job_analyze.sh
set -e
source ~/envs/lim/bin/activate
export LD_LIBRARY_PATH=$HOME/envs/lim/syslib:$LD_LIBRARY_PATH
export LIM_REPO_DIR=$HOME/lim/lost-in-the-middle
export LIM_WORK=${LIM_WORK:-$HOME/lim/work}
export LIM_RUN_INFERENCE=False
export MPLBACKEND=Agg
python lim_experiment.py
