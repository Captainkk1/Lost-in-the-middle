#!/bin/bash
# The planned runs. Do NOT run this file at once: submit step by step, from ~/lim.

# Step 1 (12/28): pilot, 20 questions that are never used in the main experiment
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_PILOT=True job_lim.sh
#   then: sbatch --export=ALL,LIM_PILOT=True job_analyze.sh   and read work/manual_review/manual_review__pilot.csv

# Step 2 (after the group fixes the prompts): main runs, in parallel (we may use up to 8 GPUs at once)
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_N=all,LIM_PILOT=False job_lim.sh                         # primary: H1, H2
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_N=1000,LIM_DISTRACTORS=random,LIM_PILOT=False job_lim.sh  # H3: random distractors
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-1.7B,LIM_N=1000,LIM_PILOT=False job_lim.sh                      # model size
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-8B,LIM_N=1000,LIM_PILOT=False job_lim.sh                        # model size

# Step 3 (if time allows)
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_N=1000,LIM_NDOCS=30,LIM_PILOT=False job_lim.sh           # longer input
sbatch -p A40 --export=ALL,LIM_MODEL=Qwen/Qwen3-14B,LIM_N=1000,LIM_PILOT=False job_lim.sh                # larger model

# Step 4: when every job is finished (squeue -u $USER shows nothing)
sbatch --export=ALL,LIM_PILOT=False job_analyze.sh
# results: ~/lim/work/summary__main.json, figures/, manual_review/   (copy them to the group's GitHub)
