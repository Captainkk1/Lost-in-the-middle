# Lost in the Middle + cite-first

Group 17, NLP & LLM course project.

When a language model reads 20 documents and only one contains the answer, does the position of that document matter? We repeat the multi-document question answering test of [Liu et al. (TACL 2024)](https://arxiv.org/pdf/2307.03172) on small open models (Qwen3), and test whether asking the model to **name the source document first** changes the result.

## Quick start (Google Colab)

You only need `lost_in_the_middle_colab.ipynb`. The data and the model are downloaded automatically.

1. Download the notebook, then open it in [Google Colab](https://colab.research.google.com) with *File → Upload notebook*.
2. Choose *Runtime → Change runtime type → T4 GPU*.
3. Choose *Runtime → Run all* and allow access to Google Drive.

The default is the **main experiment**: Qwen3-4B, 1,000 questions, 17,000 prompts (3 prompts × 5 positions + 2 baselines for each question).

**First time?** Set `RUN` to `pilot` in the Settings cell for a quick check with 20 questions (340 prompts). It is too small to draw conclusions. Then set it back to `main`, restart the session and run all cells.

**Time:** with `hf`, the pilot took about 9 minutes on an A40 GPU, so the main experiment would take about 8 hours there. A free T4 is slower, so expect several Colab sessions. For large runs, a cluster with vLLM is much faster.

Results are saved in `MyDrive/lim_work`. If Colab disconnects, run all cells again: finished prompts are skipped.

| Setting | Options |
|---|---|
| `RUN` | `main` (default) or `pilot` (20 questions) |
| `N_MAIN` | number of questions in a main run, up to 2,635 (default 1,000) |
| `MODEL` | Qwen3-1.7B or Qwen3-4B |
| `DOCUMENTS` | 10, 20 or 30 documents per question |
| `DISTRACTORS` | `retrieved` (similar to the question) or `random` (unrelated) |
| `BACKEND` | `hf` (default), `vllm` (faster, may not work on a T4), or `mock` (fake answers, to test the code only) |

## What we test

Data: NaturalQuestions-Open, from the [original repository](https://github.com/nelson-liu/lost-in-the-middle). For each question, the documents stay the same and only the position of the gold document (the one with the answer) changes.

| Prompt | What the model must do |
|---|---|
| Direct | Answer the question (the paper's prompt) |
| Cite first | Write the document number, then the answer |
| Answer, then cite | Write the answer, then the document number (control for the order) |

There are two baselines: **closed-book** (no documents) and **oracle** (only the gold document).

- **Accuracy:** an answer is correct if it contains one of the gold answers. This is the paper's metric.
- **Middle gap:** accuracy in the middle position minus the mean of the first and last positions. A negative value means the middle is worse.
- **Confidence intervals:** 95%, paired bootstrap over questions.

## Main results

Qwen3-4B, 20 documents, similar distractors, 2,635 questions. Accuracy in % by position of the gold document:

| Prompt | 1 | 5 | 10 | 15 | 20 | Middle gap (points) |
|---|---|---|---|---|---|---|
| Direct | 70.9 | 65.2 | 63.6 | 61.2 | 61.8 | −2.8 [−3.9, −1.7] |
| Cite first | 66.3 | 66.4 | 67.1 | 63.8 | 57.0 | +5.5 [+4.1, +6.9] |
| Answer, then cite | 67.6 | 61.4 | 59.8 | 56.4 | 56.2 | −2.1 [−3.2, −1.0] |

Baselines: closed-book 25.6%, oracle 89.8%.

- With the direct prompt, there is a small drop in the middle. Accuracy is highest when the gold document is first.
- Cite first helps in the middle but hurts at both ends. The average accuracy does not improve (64.1% against 64.5%).
- With random distractors (1,000 questions), the direct middle gap is −0.9 [−2.2, +0.5], and average accuracy rises from 64.1% to 89.7% on the same questions.

These results come from vLLM with `bfloat16` on A40 GPUs. We also ran Qwen3-1.7B, 8B and 14B, and 30 documents.

**Limits.** The metric is a text match, and the manual check of the answers is not finished. About 65% of the direct answers in the main run reached the 100-token limit.

## Run on a Slurm cluster

| File | Use |
|---|---|
| `lim_experiment.py` | The full experiment: data checks, prompts, model, scoring, analysis, figure |
| `setup_cluster.sh` | One-time setup: environment, data and models |
| `job_lim.sh` | GPU job for one run |
| `job_analyze.sh` | CPU job that analyses all finished runs |
| `runs.sh` | List of the planned runs. Submit them step by step, not all at once |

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
- Use a new `WORK_FOLDER` when you change the backend, the precision or a prompt.
- Never report `mock` outputs.

## References

- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/pdf/2307.03172), TACL 2024. The data and the scoring code come from their repository.
- Li et al., [On the Position Bias of Large Language Models: A Comprehensive Study](https://arxiv.org/pdf/2610.22807). It also tests position bias on Qwen3 models.
