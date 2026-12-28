#!/bin/bash
# Run ONCE on the login node gpu-gw (it has internet; compute nodes may not).
# Paste the commands one by one the first time, so you can see where something fails.
set -e
module load python/3.11.13
python -m venv ~/envs/lim
source ~/envs/lim/bin/activate
pip install --upgrade pip
pip install vllm pandas scipy matplotlib regex pydantic   # vLLM brings its own PyTorch and CUDA runtime

mkdir -p ~/lim/logs ~/lim/work
cd ~/lim
git clone --depth 1 https://github.com/nelson-liu/lost-in-the-middle
# copy lim_experiment.py, job_lim.sh and job_analyze.sh into ~/lim (scp from your laptop)

# Models go to ~/.cache/huggingface. If "hf" is not found, use "huggingface-cli download".
hf download Qwen/Qwen3-4B      # about 8 GB
hf download Qwen/Qwen3-1.7B    # about 3.4 GB
hf download Qwen/Qwen3-8B      # about 16 GB
# optional, about 30 GB: hf download Qwen/Qwen3-14B
du -sh ~/.cache/huggingface    # check the space you use
