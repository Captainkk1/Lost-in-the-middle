#!/bin/bash
# Round 2: Qwen3 1.7B, 4B, 8B and 14B with IDENTICAL settings. Same 1,000 questions, 20 documents, 3 prompts, 5 positions.
# Changes from round 1: 300 new tokens instead of 100, and a second run with shuffled distractors.
# Submit from ~/lim_v2:  bash runs_v2.sh pilot     then, after reading the pilot:  bash runs_v2.sh main
MODE=$1
[ "$MODE" = pilot ] && { PILOT=True; T=00:40:00; } || { PILOT=False; T=10:00:00; }
[ "$MODE" = pilot ] || [ "$MODE" = main ] || { echo "use: bash runs_v2.sh pilot|main"; exit 1; }
export LIM_WORK=$HOME/lim_v2/work LIM_MAX_NEW=300 LIM_N=1000 LIM_PILOT=$PILOT
mkdir -p logs
ids=""
for m in 1.7B 4B 8B 14B; do
  for d in retrieved shuffled; do
    id=$(sbatch --parsable -p A40 --time=$T --export=ALL,LIM_MODEL=Qwen/Qwen3-$m,LIM_DISTRACTORS=$d job_lim.sh) || exit 1
    echo "$MODE $m $d: job $id"; ids=$ids:$id
  done
done
echo "analysis: job $(sbatch --parsable --dependency=afterany$ids --export=ALL job_analyze.sh)"
