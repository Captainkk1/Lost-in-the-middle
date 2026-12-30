#!/bin/bash
# Control: UNRELATED distractors (random), 1.7B and 4B, all 4 prompts, same 1,000 questions and settings as round 2.
# Decided before the runs:
# - Question: is the loss of cite-first at the last position caused by similar documents?
# - Main test, one per model: (cite_first - direct at position 20 with random) minus (the same with retrieved).
#   95% CI above 0 = the loss is smaller with unrelated documents, as the "wrong document" explanation predicts.
#   Reported with both scorings (first line, whole answer).
# - Secondary: how often the gold document is cited at position 20, and cite_top3 - cite_first at position 20.
# - Limit: accuracy is near the ceiling with random documents, which can make every difference smaller.
# Submit from ~/lim_v2:  bash runs_random.sh pilot     then:  bash runs_random.sh main
MODE=$1
[ "$MODE" = pilot ] && { PILOT=True; T=00:30:00; } || { PILOT=False; T=04:00:00; }
[ "$MODE" = pilot ] || [ "$MODE" = main ] || { echo "use: bash runs_random.sh pilot|main"; exit 1; }
export LIM_WORK=$HOME/lim_v2/random LIM_MAX_NEW=300 LIM_N=1000 LIM_PILOT=$PILOT LIM_CONDITIONS=direct,cite_first,answer_first,cite_top3
mkdir -p logs
for m in 1.7B 4B; do
  echo "$MODE $m random: job $(sbatch --parsable -p A40 --exclude=node51 --job-name=lim-random --time=$T --export=ALL,LIM_MODEL=Qwen/Qwen3-$m,LIM_DISTRACTORS=random job_lim.sh)"
done
