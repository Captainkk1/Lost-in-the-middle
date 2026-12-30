# Lost in the Middle + cite-first

Group 17, NLP & LLM course project.

When a language model reads 20 documents and only one contains the answer, does the position of that document matter? We repeat the multi-document question answering test of [Liu et al. (TACL 2024)](https://arxiv.org/pdf/2307.03172) on small open models (Qwen3), and test whether asking the model to **name the source document first** changes the result.

## Quick start (Google Colab)

You only need `lost_in_the_middle_colab.ipynb`. The data and the model are downloaded automatically.

1. Download the notebook, then open it in [Google Colab](https://colab.research.google.com) with *File → Upload notebook*.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all* and allow access to Google Drive.

The default is the **main experiment**: 50 questions, 1,100 prompts (4 prompts × 5 positions + 2 baselines for each question). Choose your model in the Settings cell.

**First time?** Set `RUN` to `pilot` in the Settings cell for a quick check with 20 questions (440 prompts). It is too small to draw conclusions. Then set it back to `main`, restart the session and run all cells.

**Time:** with `hf`, the pilot (then 3 prompts, 100 new tokens) took about 9 minutes on an A40 GPU. A free T4 is slower and we have not measured it yet: expect about 1 to 3 hours for 50 questions. For large runs, a cluster with vLLM is much faster.

Results are saved in `MyDrive/lim_work_300`. If Colab disconnects, run all cells again: finished prompts are skipped.

| Setting | Options |
|---|---|
| `RUN` | `main` (default) or `pilot` (20 questions) |
| `N_MAIN` | number of questions in a main run, up to 2,635 (default 50). You can increase it later: finished questions are kept |
| `MODEL` | Qwen3-1.7B or Qwen3-4B |
| `DOCUMENTS` | 10, 20 or 30 documents per question |
| `DISTRACTORS` | `retrieved` (similar to the question, sorted by relevance), `shuffled` (the same documents in random order) or `random` (unrelated) |
| `BACKEND` | `hf` (default), `vllm` (faster, may not work on a T4), or `mock` (fake answers, to test the code only) |

## What we test

Data: NaturalQuestions-Open, from the [original repository](https://github.com/nelson-liu/lost-in-the-middle). For each question, the documents stay the same and only the position of the gold document (the one with the answer) changes.

| Prompt | What the model must do |
|---|---|
| Direct | Answer the question (the paper's prompt) |
| Cite first | Write the document number, then the answer |
| Answer, then cite | Write the answer, then the document number (control for the order) |
| Cite top 3 | Write the three most likely document numbers, then the answer (a possible fix for cite first) |

There are two baselines: **closed-book** (no documents) and **oracle** (only the gold document).

- **Accuracy:** an answer is correct if it contains one of the gold answers. This is the paper's metric.
- **Middle gap:** accuracy in the middle position minus the mean of the first and last positions. A negative value means the middle is worse.
- **Confidence intervals:** 95%, paired bootstrap over questions.

## Main results

Four Qwen3 models, the same 1,000 questions, 20 documents, up to 300 new tokens (136,000 prompts, vLLM with `bfloat16` on A40 GPUs). The similar distractors were tested in two orders: **sorted** by relevance (as in the paper) and **shuffled**.

Middle gap in points, with 95% confidence intervals. The last two columns show cite first minus direct when the gold document is 10th or 20th. * means that the 95% interval does not include 0.

| Model | Distractors | Gap, direct | Gap, cite first | Position 10 | Position 20 |
|---|---|---|---|---|---|
| 1.7B | sorted | −7.1 [−9.3, −4.8] | +6.0 [+3.3, +8.6] | +4.3* | −17.9* |
| 1.7B | shuffled | −6.9 [−9.1, −4.7] | +7.4 [+4.8, +10.0] | +4.7* | −18.4* |
| 4B | sorted | −2.1 [−4.0, −0.2] | +3.8 [+1.6, +6.0] | +2.5 | −3.3* |
| 4B | shuffled | −1.1 [−2.9, +0.8] | +6.3 [+4.0, +8.6] | +1.9 | −6.7* |
| 8B | sorted | −0.9 [−2.5, +0.9] | +5.2 [+3.2, +7.2] | +4.4* | −2.7 |
| 8B | shuffled | +0.8 [−0.9, +2.5] | +7.4 [+5.3, +9.6] | +4.4* | −5.3* |
| 14B | sorted | −3.8 [−5.3, −2.2] | +2.8 [+0.9, +4.8] | +2.1 | −4.4* |
| 14B | shuffled | −1.9 [−3.6, −0.4] | +2.4 [+0.6, +4.2] | 0.0 | −5.8* |

- **Direct prompt:** the middle drop is clear only for 1.7B. It is small for 4B and 14B, and we found none for 8B. All models do best when the gold document is first.
- **Cite first** changes the gap in every setting, but mostly because accuracy falls when the gold document is last. Average accuracy does not improve significantly, and it falls for 1.7B (by about 3 points).
- **Shuffling** the distractors does not remove the advantage of the first position, so the relevance order does not explain it.

An earlier run with Qwen3-4B on all 2,635 questions and up to 100 new tokens gave the same pattern: gap −2.8 [−3.9, −1.7] with the direct prompt and +5.5 [+4.1, +6.9] with cite first.

### Cite top 3

Same 1,000 questions and documents. Differences in average accuracy over the five positions, in points (sorted / shuffled):

| Model | Top 3 − cite first | Top 3 − direct, first line scored | Top 3 − direct, whole answer scored |
|---|---|---|---|
| 1.7B | −2.9* / −2.2* | −6.3* / −5.0* | −13.5* / −13.7* |
| 4B | +4.1* / +4.6* | +4.0* / +3.1* | −1.9* / −2.4* |
| 8B | +3.8* / +2.2* | +5.1* / +3.9* | +1.6* / 0.0 |
| 14B | +2.4* / +2.6* | +1.7* / +1.0 | +0.2 / −0.4 |

- **Against cite first:** better on average for 4B, 8B and 14B, and better for all four models when the gold document is last (+4.9 to +9.0). Part of this may come from longer answers: with only the first 30 words scored, the average gain is no longer significant.
- **Against direct:** no reliable improvement. The metric reads only the first line of an answer, and 5% to 33% of the direct answers have several lines. When the whole answer is scored, most of the advantage disappears.
- **The same check on cite first:** with the whole answer scored, its average is below direct in all eight settings (−2.2 to −11.5), and its gain at position 10 is not significant in any setting.

### Control: unrelated documents

Is the loss at the last position caused by similar documents? We replaced them with unrelated ones (`random`; 1.7B and 4B, same questions). Cite first minus direct with the gold document last, in points:

| Model | Scoring | Similar documents | Unrelated documents | Change |
|---|---|---|---|---|
| 1.7B | first line | −17.9* | −10.0* | +7.9* |
| 1.7B | whole answer | −24.3* | −14.1* | +10.2* |
| 4B | first line | −3.3* | +1.9 | +5.2* |
| 4B | whole answer | −8.8* | −0.1 | +8.7* |

The correct citation rate at position 20 rises from 10% to 72% (1.7B) and from 51% to 100% (4B). Similar documents therefore explain a large part of the loss. They do not explain all of it for 1.7B. Accuracy is close to its ceiling here, which can also make differences smaller.

**Limits.** One model family and one dataset. The metric is a text match, and the manual check of the answers is not finished. Between 1% and 11% of the direct answers still reached the 300-token limit.

## Run on a Slurm cluster

| File | Use |
|---|---|
| `lim_experiment.py` | The full experiment: data checks, prompts, model, scoring, analysis, figure |
| `setup_cluster.sh` | One-time setup: environment, data and models |
| `job_lim.sh` | GPU job for one run |
| `job_analyze.sh` | CPU job that analyses all finished runs |
| `runs_v2.sh` | Submits the runs of the main results: `bash runs_v2.sh pilot`, then `bash runs_v2.sh main`. Submit from `~/lim_v2` (copy the scripts there too) |
| `runs_top3.sh`, `analyze_top3.py` | Runs and analysis of cite top 3 |
| `runs_random.sh`, `analyze_random.py` | Runs and analysis of the control with unrelated documents |
| `runs_labels.sh`, `analyze_labels.py` | Extra test that swaps document numbers (pilot only so far) |
| `runs.sh` | List of the earlier runs (100 new tokens). Submit them step by step, not all at once |

Copy the scripts to `~/lim`, follow `setup_cluster.sh`, then submit from `~/lim`:

```bash
# pilot
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_PILOT=True job_lim.sh
# main run
sbatch --export=ALL,LIM_MODEL=Qwen/Qwen3-4B,LIM_N=all,LIM_PILOT=False job_lim.sh
# analysis, after all main runs have finished
sbatch --export=ALL,LIM_PILOT=False job_analyze.sh
```

The partition names in the job files are for our cluster. Change them for yours.

`lost_in_the_middle_experiment.ipynb` is an older notebook for Kaggle. We have not tested it there. On Colab, use `lost_in_the_middle_colab.ipynb`.

## Keep results comparable

- Run all conditions that you compare with the same backend, precision and platform. Even at temperature 0, some answers change between `float16` and `bfloat16`.
- Use a new `WORK_FOLDER` when you change the backend, the precision, the token limit or a prompt.
- Never report `mock` outputs.

## Rescoring and known scorer limitations

`python3 -I rescore_all.py` rescores every saved output on CPU and writes `tables.md` and `tables.json`. `python3 -I rescore_all.py --legacy` checks that the old scoring rules still reproduce 556 selected cells from the earlier summaries.

The final numbers for the report are in `results/tables.md` (and `results/tables.json`). `figures/make_figures_v2.py` draws the four report figures from `results/tables.json`. `tests/run_parser_tests.py` tests the parser and the scorer.

The raw model outputs (about 210 MB) are not in this repository. `rescore_all.py` and `tests/run_parser_tests.py` expect this repository to sit inside a project folder that also holds the raw outputs and the paper's data:

```
project/
  files/                          this repository
  results_2026-12-29_round2/      raw outputs, round 2
  results_2026-12-29_top3/        raw outputs, cite top 3
  results_2026-12-30_random/      raw outputs, random distractors
  scratch/gold/                   qa_data and metrics.py from Liu et al.
```

Two code reviewers found these edge cases. None of them occurs in the saved outputs, so no reported number depends on them. Fix them before you score new outputs:

- The citation regexes backtrack badly on a line like `Document:` followed by a very long run of digits.
- Citation credit and citation stripping still use separate rules. `Document: (5)` is not stripped. `Answer: Paris. Documents: [5], [9]` is stripped but gets no citation credit.
- If `Answer:` is followed by a line break, removing the label can also remove a symbol at the start of the next line.
- A negative answer such as `-5` can be counted as a document number in the top-3 format-failure rows.

## References

- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/pdf/2307.03172), TACL 2024. The data and the scoring code come from their repository.
- Li et al., [On the Position Bias of Large Language Models: A Comprehensive Study](https://arxiv.org/pdf/2610.22807). It also tests position bias on Qwen3 models.
