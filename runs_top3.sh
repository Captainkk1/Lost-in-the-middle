#!/bin/bash
# Cite-top-3 (name three likely documents, then answer), 5 gold positions. Same settings as round 2; compare with analyze_top3.py
# Submit from ~/lim_v2:  bash runs_top3.sh pilot     then:  bash runs_top3.sh main
MODE=$1
[ "$MODE" = pilot ] && { PILOT=True; T=00:30:00; } || { PILOT=False; T=02:00:00; }
[ "$MODE" = pilot ] || [ "$MODE" = main ] || { echo "use: bash runs_top3.sh pilot|main"; exit 1; }
export LIM_WORK=$HOME/lim_v2/top3 LIM_MAX_NEW=300 LIM_N=1000 LIM_PILOT=$PILOT LIM_CONDITIONS=cite_top3 LIM_BASELINES=False
mkdir -p logs
for m in 1.7B 4B 8B 14B; do
  for d in retrieved shuffled; do
    echo "$MODE $m $d: job $(sbatch --parsable -p A40 --job-name=lim-top3 --time=$T --export=ALL,LIM_MODEL=Qwen/Qwen3-$m,LIM_DISTRACTORS=$d job_lim.sh)"
  done
done
