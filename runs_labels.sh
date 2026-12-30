#!/bin/bash
# Number experiment (cite-first and direct, gold at 10 or 20, the numbers [10] and [20] exchanged). Same settings as round 2.
# Submit from ~/lim_v2:  bash runs_labels.sh pilot     then:  bash runs_labels.sh main
MODE=$1
[ "$MODE" = pilot ] && { PILOT=True; T=00:30:00; } || { PILOT=False; T=02:00:00; }
[ "$MODE" = pilot ] || [ "$MODE" = main ] || { echo "use: bash runs_labels.sh pilot|main"; exit 1; }
export LIM_WORK=$HOME/lim_v2/labels LIM_MAX_NEW=300 LIM_N=1000 LIM_PILOT=$PILOT LIM_SWAP_LABELS=10,20
mkdir -p logs
# cite-first and direct only (the comma cannot be passed with --export=..., so it is exported here)
export LIM_CONDITIONS=direct,cite_first
for m in 1.7B 4B 8B 14B; do
  for d in retrieved shuffled; do
    echo "$MODE $m $d: job $(sbatch --parsable -p A40 --job-name=lim-label --time=$T --export=ALL,LIM_MODEL=Qwen/Qwen3-$m,LIM_DISTRACTORS=$d job_lim.sh)"
  done
done
