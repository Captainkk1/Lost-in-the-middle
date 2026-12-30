# Corrected rescoring of all saved outputs (2026-12-31)

Produced by `python3 -I files/rescore_all.py` (CPU only, standard library). All numbers are accuracy in percent over 1,000 main-sample questions unless stated. Positions are 1-based positions of the gold document among 20.

Scoring fixes vs the earlier summaries: (1) a citation field at the end of a line ("... Document: [N]", "(Document [N])", or a trailing list "... Document: [1], [2], [3]") is parsed as the citation (the first number counts) and removed from the answer, also in the parser's fallback branches; (2) the extended score is the whole output minus citation lines/fields, by one rule for all citation conditions: drop only PURE citation lines ("Document: [5]", "Documents: [5], [9], [10]"; prose lines that start with "Document [5] states ..." are kept), strip trailing inline citation fields, and remove only the `Answer:` label (text before it is kept; symbols such as ₹ are kept); (3) cite_top3 number-only failures count only numbers 1–20. direct and the baselines are unaffected (their extended score is still the whole output). Citation policy: a free-prose declaration without the word "Document" right before the number ("The document that contains the answer is [5].") is NOT counted as a citation and stays in the answer text. Values are computed at full precision and rounded once for display (1 decimal). The regression gate (legacy mode checks 556 selected summary cells against the saved results) passed before these tables were written.

Bootstrap: paired over questions, 2,000 resamples, seed 0, percentile 95% CI; `*` = CI excludes 0. No multiple-comparison correction.

## 1. Headline: 5-position mean accuracy

### retrieved distractors, main score (parsed answer field, paper rule)

| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, retrieved distractors | 53.7 | 50.3 | 51.1 | 47.5 | 17.5 | 82.6 |
| Qwen3-4B, retrieved distractors | 65.9 | 65.8 | 60.0 | 69.9 | 26.2 | 90.1 |
| Qwen3-8B, retrieved distractors | 68.3 | 69.7 | 68.0 | 73.5 | 28.8 | 90.1 |
| Qwen3-14B, retrieved distractors | 72.9 | 72.2 | 69.5 | 74.6 | 37.1 | 91.0 |

### retrieved distractors, extended score (whole output minus citation lines/fields)

| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, retrieved distractors | 61.1 | 50.5 | 51.2 | 47.5 | 17.5 | 82.6 |
| Qwen3-4B, retrieved distractors | 71.9 | 65.8 | 60.0 | 69.9 | 26.2 | 90.1 |
| Qwen3-8B, retrieved distractors | 71.9 | 69.7 | 68.0 | 73.5 | 28.8 | 90.1 |
| Qwen3-14B, retrieved distractors | 74.5 | 72.2 | 69.5 | 74.6 | 37.1 | 91.0 |

### shuffled distractors, main score (parsed answer field, paper rule)

| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, shuffled distractors | 52.3 | 49.5 | 51.3 | 47.3 | 18.0 | 82.9 |
| Qwen3-4B, shuffled distractors | 66.9 | 65.4 | 61.5 | 70.0 | 26.4 | 90.0 |
| Qwen3-8B, shuffled distractors | 68.4 | 70.1 | 68.8 | 72.3 | 29.2 | 90.0 |
| Qwen3-14B, shuffled distractors | 73.7 | 72.0 | 70.6 | 74.7 | 36.4 | 91.0 |

### shuffled distractors, extended score (whole output minus citation lines/fields)

| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, shuffled distractors | 61.1 | 49.7 | 51.4 | 47.4 | 18.0 | 82.9 |
| Qwen3-4B, shuffled distractors | 72.4 | 65.4 | 61.5 | 70.0 | 26.4 | 90.0 |
| Qwen3-8B, shuffled distractors | 72.2 | 70.1 | 68.8 | 72.3 | 29.2 | 90.0 |
| Qwen3-14B, shuffled distractors | 75.1 | 72.0 | 70.6 | 74.7 | 36.4 | 91.0 |

### random distractors, main score (parsed answer field, paper rule)

| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, random distractors | 85.1 | 80.2 | 81.1 | 72.9 | 17.7 | 82.6 |
| Qwen3-4B, random distractors | 90.1 | 92.5 | 87.4 | 91.6 | 26.3 | 90.1 |

### random distractors, extended score (whole output minus citation lines/fields)

| setting | direct | cite_first | answer_first | cite_top3 | closed-book (main) | oracle (main) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, random distractors | 89.4 | 80.2 | 81.3 | 73.1 | 17.7 | 82.6 |
| Qwen3-4B, random distractors | 91.7 | 92.5 | 87.4 | 91.6 | 26.3 | 90.1 |

## Qwen3-1.7B, retrieved distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 63.1 | 52.1 | 51.1 | 49.0 | 53.3 | 53.7 |
| cite_first | main | 63.4 | 51.2 | 55.4 | 46.2 | 35.4 | 50.3 |
| answer_first | main | 60.9 | 49.1 | 48.9 | 46.1 | 50.4 | 51.1 |
| cite_top3 | main | 52.9 | 48.0 | 47.8 | 44.2 | 44.4 | 47.5 |
| direct | ext | 70.7 | 60.1 | 58.6 | 55.9 | 60.0 | 61.1 |
| cite_first | ext | 63.4 | 51.3 | 55.6 | 46.4 | 35.7 | 50.5 |
| answer_first | ext | 61.0 | 49.2 | 49.0 | 46.2 | 50.5 | 51.2 |
| cite_top3 | ext | 52.9 | 48.0 | 47.8 | 44.5 | 44.5 | 47.5 |

Baselines (main score): closed-book 17.5, oracle 82.6.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 59.1 | 50.3 | 59.1 | 37.5 | 10.1 |
| answer_first | first cited number | 52.1 | 55.0 | 60.1 | 46.9 | 28.6 |
| cite_top3 | first cited number | 73.3 | 44.0 | 33.5 | 14.7 | 1.4 |
| cite_top3 | gold among the 3 cited | 76.3 | 66.4 | 71.1 | 64.9 | 23.9 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 86/101 (85.1%) | 268/899 (29.8%) | 631/646 (97.7%) |
| pooled (all 5) | main | 1788/2161 (82.7%) | 728/2839 (25.6%) | 2111/2484 (85.0%) |
| pos 20 | ext | 86/101 (85.1%) | 271/899 (30.1%) | 628/643 (97.7%) |
| pooled (all 5) | ext | 1788/2161 (82.7%) | 736/2839 (25.9%) | 2103/2476 (84.9%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 7.1 | 4.0 | 3.9 | 4.8 | 6.2 |
| number 1–20 and among the 3 cited documents | 5.8 | 3.4 | 3.1 | 3.7 | 5.4 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | +0.3 [-3.0, +3.6] | -0.9 [-3.9, +2.1] | +4.3 [+1.0, +7.7]* | -2.8 [-5.9, +0.3] | -17.9 [-20.9, -14.9]* | -3.4 [-5.5, -1.3]* |
| cite_top3 − cite_first | main | -10.5 [-13.4, -7.5]* | -3.2 [-5.9, -0.4]* | -7.6 [-10.3, -4.8]* | -2.0 [-4.9, +0.9] | +9.0 [+6.3, +11.7]* | -2.9 [-4.6, -1.2]* |
| cite_top3 − direct | main | -10.2 [-13.6, -7.1]* | -4.1 [-7.1, -1.1]* | -3.3 [-6.3, -0.3]* | -4.8 [-7.8, -1.7]* | -8.9 [-11.8, -5.8]* | -6.3 [-8.4, -4.0]* |
| cite_first − answer_first | main | +2.5 [-0.4, +5.5] | +2.1 [-1.0, +5.1] | +6.5 [+3.3, +9.7]* | +0.1 [-2.6, +2.7] | -15.0 [-17.8, -12.3]* | -0.8 [-2.6, +1.1] |
| cite_first − direct | ext | -7.3 [-10.5, -4.3]* | -8.8 [-11.9, -5.7]* | -3.0 [-6.3, +0.2] | -9.5 [-12.7, -6.5]* | -24.3 [-27.3, -21.4]* | -10.6 [-12.6, -8.5]* |
| cite_top3 − cite_first | ext | -10.5 [-13.4, -7.5]* | -3.3 [-6.0, -0.5]* | -7.8 [-10.5, -4.9]* | -1.9 [-4.7, +1.0] | +8.8 [+6.1, +11.6]* | -2.9 [-4.7, -1.2]* |
| cite_top3 − direct | ext | -17.8 [-21.0, -14.8]* | -12.1 [-15.0, -9.2]* | -10.8 [-13.7, -8.0]* | -11.4 [-14.5, -8.5]* | -15.5 [-18.3, -12.5]* | -13.5 [-15.6, -11.5]* |
| cite_first − answer_first | ext | +2.4 [-0.5, +5.4] | +2.1 [-1.0, +5.0] | +6.6 [+3.4, +9.8]* | +0.2 [-2.5, +2.7] | -14.8 [-17.5, -12.2]* | -0.7 [-2.6, +1.1] |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 57.8 | 44.9 | 43.4 | 41.8 | 46.5 | 46.9 |
| cite_first | main | 57.5 | 44.6 | 50.2 | 40.9 | 28.0 | 44.2 |
| answer_first | main | 55.9 | 40.7 | 41.4 | 38.3 | 42.7 | 43.8 |
| cite_top3 | main | 46.7 | 40.3 | 40.3 | 37.5 | 36.6 | 40.3 |
| direct | ext | 65.2 | 53.1 | 51.3 | 49.0 | 53.5 | 54.4 |
| cite_first | ext | 57.5 | 44.6 | 50.3 | 41.0 | 28.0 | 44.3 |
| answer_first | ext | 55.9 | 40.7 | 41.4 | 38.3 | 42.7 | 43.8 |
| cite_top3 | ext | 46.7 | 40.3 | 40.3 | 37.8 | 36.6 | 40.3 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -18.4 [-21.8, -15.1]* | -2.6 [-5.0, -0.3]* |
| cite_top3 − cite_first | main | +8.5 [+5.3, +11.7]* | -4.0 [-5.9, -2.1]* |
| cite_top3 − direct | main | -9.9 [-13.5, -6.5]* | -6.6 [-9.0, -4.0]* |
| cite_first − answer_first | main | -14.7 [-17.8, -11.5]* | +0.4 [-1.7, +2.6] |
| cite_first − direct | ext | -25.5 [-29.0, -22.0]* | -10.1 [-12.5, -7.7]* |
| cite_top3 − cite_first | ext | +8.5 [+5.3, +11.7]* | -4.0 [-5.9, -2.1]* |
| cite_top3 − direct | ext | -17.0 [-20.4, -13.8]* | -14.1 [-16.3, -11.7]* |
| cite_first − answer_first | ext | -14.7 [-17.8, -11.5]* | +0.5 [-1.6, +2.6] |

## Qwen3-1.7B, shuffled distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 62.2 | 52.8 | 49.6 | 46.3 | 50.7 | 52.3 |
| cite_first | main | 61.5 | 53.1 | 54.3 | 46.4 | 32.3 | 49.5 |
| answer_first | main | 62.1 | 50.3 | 47.3 | 48.3 | 48.4 | 51.3 |
| cite_top3 | main | 55.6 | 48.9 | 47.6 | 43.3 | 41.1 | 47.3 |
| direct | ext | 70.7 | 61.2 | 58.3 | 56.4 | 59.0 | 61.1 |
| cite_first | ext | 61.5 | 53.2 | 54.3 | 46.5 | 32.8 | 49.7 |
| answer_first | ext | 62.2 | 50.5 | 47.5 | 48.4 | 48.5 | 51.4 |
| cite_top3 | ext | 55.7 | 48.9 | 47.7 | 43.4 | 41.4 | 47.4 |

Baselines (main score): closed-book 18.0, oracle 82.9.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 58.6 | 52.6 | 58.4 | 36.5 | 6.4 |
| answer_first | first cited number | 54.1 | 55.6 | 58.6 | 45.9 | 27.4 |
| cite_top3 | first cited number | 77.7 | 50.8 | 35.7 | 14.6 | 1.3 |
| cite_top3 | gold among the 3 cited | 80.9 | 69.5 | 69.6 | 63.1 | 22.6 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 53/64 (82.8%) | 270/936 (28.8%) | 666/677 (98.4%) |
| pooled (all 5) | main | 1716/2125 (80.8%) | 760/2875 (26.4%) | 2115/2524 (83.8%) |
| pos 20 | ext | 54/64 (84.4%) | 274/936 (29.3%) | 662/672 (98.5%) |
| pooled (all 5) | ext | 1717/2125 (80.8%) | 766/2875 (26.6%) | 2109/2517 (83.8%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 5.7 | 3.5 | 3.8 | 3.8 | 4.6 |
| number 1–20 and among the 3 cited documents | 4.7 | 2.4 | 2.6 | 3.2 | 3.8 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -0.7 [-4.2, +2.6] | +0.3 [-3.1, +3.5] | +4.7 [+1.5, +8.0]* | +0.1 [-3.1, +3.3] | -18.4 [-21.5, -15.3]* | -2.8 [-5.0, -0.8]* |
| cite_top3 − cite_first | main | -5.9 [-8.8, -3.0]* | -4.2 [-6.9, -1.6]* | -6.7 [-9.3, -4.0]* | -3.1 [-5.8, -0.3]* | +8.8 [+6.1, +11.4]* | -2.2 [-3.9, -0.6]* |
| cite_top3 − direct | main | -6.6 [-9.9, -3.4]* | -3.9 [-7.1, -0.8]* | -2.0 [-5.1, +1.1] | -3.0 [-6.1, +0.1] | -9.6 [-12.7, -6.3]* | -5.0 [-7.2, -2.8]* |
| cite_first − answer_first | main | -0.6 [-3.4, +2.2] | +2.8 [-0.1, +5.6] | +7.0 [+3.9, +10.0]* | -1.9 [-4.8, +1.1] | -16.1 [-18.8, -13.4]* | -1.8 [-3.6, +0.0] |
| cite_first − direct | ext | -9.2 [-12.5, -5.9]* | -8.0 [-11.2, -5.0]* | -4.0 [-7.1, -0.8]* | -9.9 [-13.1, -6.8]* | -26.2 [-29.2, -23.2]* | -11.5 [-13.7, -9.4]* |
| cite_top3 − cite_first | ext | -5.8 [-8.7, -3.0]* | -4.3 [-7.0, -1.7]* | -6.6 [-9.3, -4.0]* | -3.1 [-5.9, -0.3]* | +8.6 [+5.9, +11.3]* | -2.2 [-3.9, -0.6]* |
| cite_top3 − direct | ext | -15.0 [-18.2, -11.8]* | -12.3 [-15.4, -9.4]* | -10.6 [-13.5, -7.6]* | -13.0 [-15.9, -9.9]* | -17.6 [-20.6, -14.6]* | -13.7 [-15.8, -11.5]* |
| cite_first − answer_first | ext | -0.7 [-3.6, +2.1] | +2.7 [-0.2, +5.4] | +6.8 [+3.7, +9.8]* | -1.9 [-4.8, +1.0] | -15.7 [-18.4, -13.0]* | -1.8 [-3.6, +0.1] |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 56.6 | 46.3 | 42.3 | 39.3 | 43.1 | 45.5 |
| cite_first | main | 55.7 | 48.5 | 48.6 | 41.0 | 25.1 | 43.8 |
| answer_first | main | 56.9 | 43.1 | 40.7 | 40.7 | 41.5 | 44.6 |
| cite_top3 | main | 49.7 | 43.3 | 41.3 | 36.6 | 33.5 | 40.9 |
| direct | ext | 64.8 | 54.6 | 50.9 | 49.0 | 50.3 | 53.9 |
| cite_first | ext | 55.7 | 48.6 | 48.6 | 41.1 | 25.8 | 44.0 |
| answer_first | ext | 56.9 | 43.3 | 40.7 | 40.7 | 41.5 | 44.6 |
| cite_top3 | ext | 49.7 | 43.3 | 41.3 | 36.6 | 33.6 | 40.9 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -18.0 [-21.4, -14.7]* | -1.8 [-4.2, +0.7] |
| cite_top3 − cite_first | main | +8.4 [+5.3, +11.5]* | -2.9 [-4.8, -1.0]* |
| cite_top3 − direct | main | -9.6 [-13.1, -6.3]* | -4.7 [-7.2, -2.1]* |
| cite_first − answer_first | main | -16.4 [-19.5, -13.2]* | -0.8 [-2.8, +1.2] |
| cite_first − direct | ext | -24.6 [-28.0, -21.2]* | -10.0 [-12.4, -7.7]* |
| cite_top3 − cite_first | ext | +7.9 [+4.8, +11.0]* | -3.1 [-5.0, -1.2]* |
| cite_top3 − direct | ext | -16.7 [-20.2, -13.4]* | -13.0 [-15.4, -10.7]* |
| cite_first − answer_first | ext | -15.8 [-18.8, -12.6]* | -0.7 [-2.7, +1.4] |

## Qwen3-4B, retrieved distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 71.8 | 66.4 | 65.3 | 62.9 | 63.0 | 65.9 |
| cite_first | main | 68.3 | 67.5 | 67.8 | 65.5 | 59.7 | 65.8 |
| answer_first | main | 68.6 | 61.0 | 57.6 | 56.1 | 56.9 | 60.0 |
| cite_top3 | main | 72.2 | 71.4 | 70.6 | 70.1 | 65.2 | 69.9 |
| direct | ext | 77.6 | 72.3 | 71.7 | 69.3 | 68.4 | 71.9 |
| cite_first | ext | 68.3 | 67.5 | 67.8 | 65.5 | 59.7 | 65.8 |
| answer_first | ext | 68.6 | 61.0 | 57.6 | 56.1 | 56.9 | 60.0 |
| cite_top3 | ext | 72.2 | 71.4 | 70.6 | 70.1 | 65.3 | 69.9 |

Baselines (main score): closed-book 26.2, oracle 90.1.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 57.3 | 64.1 | 65.6 | 60.0 | 50.9 |
| answer_first | first cited number | 66.2 | 60.6 | 62.0 | 54.9 | 49.9 |
| cite_top3 | first cited number | 67.6 | 51.6 | 49.2 | 38.6 | 18.9 |
| cite_top3 | gold among the 3 cited | 76.1 | 80.6 | 80.4 | 82.4 | 59.4 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 453/509 (89.0%) | 144/491 (29.3%) | 347/403 (86.1%) |
| pooled (all 5) | main | 2720/2979 (91.3%) | 568/2021 (28.1%) | 1453/1712 (84.9%) |
| pos 20 | ext | 453/509 (89.0%) | 144/491 (29.3%) | 347/403 (86.1%) |
| pooled (all 5) | ext | 2720/2979 (91.3%) | 568/2021 (28.1%) | 1453/1712 (84.9%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -3.5 [-6.4, -0.6]* | +1.1 [-1.7, +4.0] | +2.5 [-0.3, +5.3] | +2.6 [-0.2, +5.2] | -3.3 [-6.0, -0.6]* | -0.1 [-2.1, +1.9] |
| cite_top3 − cite_first | main | +3.9 [+1.4, +6.3]* | +3.9 [+1.6, +6.3]* | +2.8 [+0.1, +5.4]* | +4.6 [+2.0, +7.1]* | +5.5 [+3.2, +7.8]* | +4.1 [+2.7, +5.7]* |
| cite_top3 − direct | main | +0.4 [-2.1, +2.9] | +5.0 [+2.4, +7.5]* | +5.3 [+2.8, +7.7]* | +7.2 [+4.6, +9.7]* | +2.2 [-0.4, +4.8] | +4.0 [+2.3, +5.8]* |
| cite_first − answer_first | main | -0.3 [-2.8, +1.9] | +6.5 [+4.1, +8.9]* | +10.2 [+7.6, +12.9]* | +9.4 [+6.8, +12.0]* | +2.8 [+0.5, +5.1]* | +5.7 [+4.1, +7.4]* |
| cite_first − direct | ext | -9.3 [-12.1, -6.6]* | -4.8 [-7.5, -2.0]* | -3.9 [-6.6, -1.2]* | -3.8 [-6.6, -1.1]* | -8.7 [-11.4, -6.1]* | -6.1 [-8.0, -4.2]* |
| cite_top3 − cite_first | ext | +3.9 [+1.4, +6.3]* | +3.9 [+1.6, +6.3]* | +2.8 [+0.1, +5.4]* | +4.6 [+2.0, +7.1]* | +5.6 [+3.4, +7.9]* | +4.2 [+2.7, +5.8]* |
| cite_top3 − direct | ext | -5.4 [-7.6, -3.1]* | -0.9 [-3.3, +1.5] | -1.1 [-3.5, +1.1] | +0.8 [-1.7, +3.2] | -3.1 [-5.5, -0.8]* | -1.9 [-3.5, -0.4]* |
| cite_first − answer_first | ext | -0.3 [-2.8, +1.9] | +6.5 [+4.1, +8.9]* | +10.2 [+7.6, +12.9]* | +9.4 [+6.8, +12.0]* | +2.8 [+0.5, +5.1]* | +5.7 [+4.1, +7.4]* |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 67.8 | 61.4 | 59.7 | 57.0 | 57.1 | 60.6 |
| cite_first | main | 64.0 | 62.5 | 63.7 | 60.6 | 53.3 | 60.8 |
| answer_first | main | 65.0 | 55.5 | 51.5 | 49.8 | 50.9 | 54.6 |
| cite_top3 | main | 67.0 | 66.2 | 65.6 | 64.5 | 59.3 | 64.5 |
| direct | ext | 73.8 | 67.2 | 65.8 | 63.2 | 62.2 | 66.4 |
| cite_first | ext | 64.0 | 62.5 | 63.7 | 60.6 | 53.3 | 60.8 |
| answer_first | ext | 65.0 | 55.5 | 51.5 | 49.8 | 50.9 | 54.6 |
| cite_top3 | ext | 67.0 | 66.2 | 65.6 | 64.5 | 59.3 | 64.5 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -3.9 [-7.1, -0.7]* | +0.2 [-2.1, +2.5] |
| cite_top3 − cite_first | main | +6.0 [+3.5, +8.7]* | +3.7 [+1.9, +5.5]* |
| cite_top3 − direct | main | +2.1 [-1.1, +5.3] | +3.9 [+1.8, +6.1]* |
| cite_first − answer_first | main | +2.4 [-0.5, +5.2] | +6.2 [+4.3, +8.3]* |
| cite_first − direct | ext | -8.9 [-12.3, -5.9]* | -5.6 [-7.9, -3.5]* |
| cite_top3 − cite_first | ext | +6.0 [+3.5, +8.7]* | +3.7 [+1.9, +5.5]* |
| cite_top3 − direct | ext | -2.9 [-5.9, -0.1]* | -1.9 [-3.8, -0.1]* |
| cite_first − answer_first | ext | +2.4 [-0.5, +5.2] | +6.2 [+4.3, +8.3]* |

## Qwen3-4B, shuffled distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 72.5 | 67.8 | 66.8 | 64.1 | 63.2 | 66.9 |
| cite_first | main | 68.3 | 68.6 | 68.7 | 64.9 | 56.5 | 65.4 |
| answer_first | main | 68.4 | 62.7 | 61.4 | 58.3 | 56.8 | 61.5 |
| cite_top3 | main | 72.2 | 69.7 | 72.4 | 70.9 | 64.8 | 70.0 |
| direct | ext | 78.3 | 73.3 | 71.9 | 69.7 | 68.9 | 72.4 |
| cite_first | ext | 68.3 | 68.7 | 68.7 | 64.9 | 56.6 | 65.4 |
| answer_first | ext | 68.4 | 62.7 | 61.4 | 58.3 | 56.8 | 61.5 |
| cite_top3 | ext | 72.2 | 69.7 | 72.4 | 70.9 | 64.8 | 70.0 |

Baselines (main score): closed-book 26.4, oracle 90.0.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 56.0 | 63.0 | 63.2 | 58.3 | 44.4 |
| answer_first | first cited number | 67.6 | 61.4 | 63.1 | 56.7 | 49.5 |
| cite_top3 | first cited number | 69.8 | 53.0 | 52.6 | 42.7 | 17.6 |
| cite_top3 | gold among the 3 cited | 80.0 | 74.3 | 79.9 | 81.9 | 57.3 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 398/444 (89.6%) | 167/556 (30.0%) | 389/435 (89.4%) |
| pooled (all 5) | main | 2612/2849 (91.7%) | 658/2151 (30.6%) | 1493/1730 (86.3%) |
| pos 20 | ext | 398/444 (89.6%) | 168/556 (30.2%) | 388/434 (89.4%) |
| pooled (all 5) | ext | 2612/2849 (91.7%) | 660/2151 (30.7%) | 1491/1728 (86.3%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -4.2 [-7.2, -1.3]* | +0.8 [-2.0, +3.6] | +1.9 [-0.9, +4.6] | +0.8 [-2.1, +3.6] | -6.7 [-9.5, -4.0]* | -1.5 [-3.6, +0.5] |
| cite_top3 − cite_first | main | +3.9 [+1.4, +6.5]* | +1.1 [-1.3, +3.6] | +3.7 [+1.1, +6.4]* | +6.0 [+3.5, +8.6]* | +8.3 [+5.9, +10.9]* | +4.6 [+3.0, +6.2]* |
| cite_top3 − direct | main | -0.3 [-2.7, +2.2] | +1.9 [-0.7, +4.5] | +5.6 [+3.1, +8.2]* | +6.8 [+4.1, +9.5]* | +1.6 [-1.0, +4.1] | +3.1 [+1.3, +4.9]* |
| cite_first − answer_first | main | -0.1 [-2.8, +2.4] | +5.9 [+3.6, +8.4]* | +7.3 [+4.8, +9.9]* | +6.6 [+3.8, +9.3]* | -0.3 [-3.0, +2.0] | +3.9 [+2.1, +5.6]* |
| cite_first − direct | ext | -10.0 [-12.7, -7.2]* | -4.6 [-7.3, -1.9]* | -3.2 [-6.0, -0.6]* | -4.8 [-7.6, -2.2]* | -12.3 [-15.0, -9.6]* | -7.0 [-8.9, -5.1]* |
| cite_top3 − cite_first | ext | +3.9 [+1.4, +6.5]* | +1.0 [-1.4, +3.4] | +3.7 [+1.1, +6.4]* | +6.0 [+3.5, +8.6]* | +8.2 [+5.7, +10.8]* | +4.6 [+3.0, +6.2]* |
| cite_top3 − direct | ext | -6.1 [-8.3, -3.8]* | -3.6 [-6.0, -1.3]* | +0.5 [-1.7, +2.7] | +1.2 [-1.4, +3.6] | -4.1 [-6.5, -1.7]* | -2.4 [-3.9, -0.9]* |
| cite_first − answer_first | ext | -0.1 [-2.8, +2.4] | +6.0 [+3.7, +8.5]* | +7.3 [+4.8, +9.9]* | +6.6 [+3.8, +9.3]* | -0.2 [-2.9, +2.1] | +3.9 [+2.1, +5.7]* |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 67.8 | 62.9 | 61.4 | 58.2 | 56.7 | 61.4 |
| cite_first | main | 64.1 | 65.3 | 64.5 | 59.5 | 49.8 | 60.6 |
| answer_first | main | 63.8 | 57.8 | 55.5 | 52.1 | 50.5 | 55.9 |
| cite_top3 | main | 67.8 | 64.9 | 68.1 | 66.1 | 59.5 | 65.3 |
| direct | ext | 73.7 | 68.6 | 66.6 | 63.8 | 62.2 | 67.0 |
| cite_first | ext | 64.1 | 65.4 | 64.5 | 59.5 | 49.9 | 60.7 |
| answer_first | ext | 63.8 | 57.8 | 55.5 | 52.1 | 50.5 | 55.9 |
| cite_top3 | ext | 67.8 | 64.9 | 68.1 | 66.1 | 59.5 | 65.3 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -6.9 [-10.0, -3.7]* | -0.8 [-3.2, +1.7] |
| cite_top3 − cite_first | main | +9.7 [+6.7, +12.8]* | +4.6 [+2.6, +6.6]* |
| cite_top3 − direct | main | +2.8 [-0.1, +5.6] | +3.9 [+1.9, +5.9]* |
| cite_first − answer_first | main | -0.7 [-3.6, +2.3] | +4.7 [+2.6, +6.8]* |
| cite_first − direct | ext | -12.3 [-15.5, -8.9]* | -6.3 [-8.6, -4.0]* |
| cite_top3 − cite_first | ext | +9.6 [+6.5, +12.7]* | +4.6 [+2.6, +6.6]* |
| cite_top3 − direct | ext | -2.7 [-5.6, +0.3] | -1.7 [-3.5, +0.1] |
| cite_first − answer_first | ext | -0.5 [-3.5, +2.4] | +4.8 [+2.7, +6.9]* |

## Qwen3-8B, retrieved distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 72.3 | 67.7 | 68.7 | 66.2 | 66.8 | 68.3 |
| cite_first | main | 71.7 | 67.8 | 73.1 | 71.8 | 64.1 | 69.7 |
| answer_first | main | 71.8 | 69.4 | 68.6 | 65.0 | 65.1 | 68.0 |
| cite_top3 | main | 72.9 | 73.3 | 76.0 | 75.6 | 69.5 | 73.5 |
| direct | ext | 76.2 | 71.8 | 72.1 | 69.3 | 70.1 | 71.9 |
| cite_first | ext | 71.7 | 67.8 | 73.1 | 71.8 | 64.1 | 69.7 |
| answer_first | ext | 71.8 | 69.4 | 68.6 | 65.0 | 65.1 | 68.0 |
| cite_top3 | ext | 72.9 | 73.3 | 76.0 | 75.6 | 69.5 | 73.5 |

Baselines (main score): closed-book 28.8, oracle 90.1.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 66.3 | 62.4 | 71.1 | 69.1 | 54.2 |
| answer_first | first cited number | 70.5 | 61.9 | 69.9 | 63.7 | 52.1 |
| cite_top3 | first cited number | 74.6 | 56.7 | 66.0 | 63.7 | 44.6 |
| cite_top3 | gold among the 3 cited | 84.5 | 80.2 | 84.8 | 88.2 | 69.0 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 498/542 (91.9%) | 143/458 (31.2%) | 315/359 (87.7%) |
| pooled (all 5) | main | 2967/3231 (91.8%) | 518/1769 (29.3%) | 1251/1515 (82.6%) |
| pos 20 | ext | 498/542 (91.9%) | 143/458 (31.2%) | 315/359 (87.7%) |
| pooled (all 5) | ext | 2967/3231 (91.8%) | 518/1769 (29.3%) | 1251/1515 (82.6%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -0.6 [-3.3, +2.2] | +0.1 [-2.7, +2.8] | +4.4 [+1.6, +7.0]* | +5.6 [+2.8, +8.2]* | -2.7 [-5.4, +0.0] | +1.4 [-0.7, +3.3] |
| cite_top3 − cite_first | main | +1.2 [-1.3, +3.7] | +5.5 [+3.1, +7.9]* | +2.9 [+0.6, +5.3]* | +3.8 [+1.5, +6.1]* | +5.4 [+3.0, +7.8]* | +3.8 [+2.2, +5.4]* |
| cite_top3 − direct | main | +0.6 [-1.7, +2.9] | +5.6 [+3.4, +7.7]* | +7.3 [+5.0, +9.5]* | +9.4 [+7.1, +11.7]* | +2.7 [+0.5, +4.8]* | +5.1 [+3.6, +6.7]* |
| cite_first − answer_first | main | -0.1 [-2.3, +2.1] | -1.6 [-4.3, +0.7] | +4.5 [+2.0, +6.8]* | +6.8 [+4.3, +9.1]* | -1.0 [-3.5, +1.5] | +1.7 [+0.1, +3.4]* |
| cite_first − direct | ext | -4.5 [-7.0, -1.9]* | -4.0 [-6.7, -1.4]* | +1.0 [-1.7, +3.5] | +2.5 [-0.3, +5.1] | -6.0 [-8.7, -3.4]* | -2.2 [-4.2, -0.3]* |
| cite_top3 − cite_first | ext | +1.2 [-1.3, +3.7] | +5.5 [+3.1, +7.9]* | +2.9 [+0.6, +5.3]* | +3.8 [+1.5, +6.1]* | +5.4 [+3.0, +7.8]* | +3.8 [+2.2, +5.4]* |
| cite_top3 − direct | ext | -3.3 [-5.4, -1.2]* | +1.5 [-0.6, +3.4] | +3.9 [+1.8, +6.1]* | +6.3 [+4.2, +8.4]* | -0.6 [-2.7, +1.4] | +1.6 [+0.2, +2.9]* |
| cite_first − answer_first | ext | -0.1 [-2.3, +2.1] | -1.6 [-4.3, +0.7] | +4.5 [+2.0, +6.8]* | +6.8 [+4.3, +9.1]* | -1.0 [-3.5, +1.5] | +1.7 [+0.1, +3.4]* |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 68.1 | 62.5 | 63.6 | 60.5 | 61.0 | 63.1 |
| cite_first | main | 68.6 | 63.7 | 69.6 | 67.7 | 59.0 | 65.7 |
| answer_first | main | 67.4 | 64.8 | 63.0 | 58.6 | 58.7 | 62.5 |
| cite_top3 | main | 68.1 | 68.1 | 71.6 | 70.9 | 63.3 | 68.4 |
| direct | ext | 71.7 | 66.2 | 66.4 | 63.2 | 64.2 | 66.3 |
| cite_first | ext | 68.6 | 63.7 | 69.6 | 67.7 | 59.0 | 65.7 |
| answer_first | ext | 67.4 | 64.8 | 63.0 | 58.6 | 58.7 | 62.5 |
| cite_top3 | ext | 68.1 | 68.1 | 71.6 | 70.9 | 63.3 | 68.4 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -2.0 [-5.5, +1.2] | +2.6 [+0.1, +4.9]* |
| cite_top3 − cite_first | main | +4.3 [+1.3, +7.3]* | +2.7 [+0.6, +4.7]* |
| cite_top3 − direct | main | +2.3 [-0.7, +5.1] | +5.3 [+3.3, +7.2]* |
| cite_first − answer_first | main | +0.3 [-2.9, +3.2] | +3.2 [+1.2, +5.2]* |
| cite_first − direct | ext | -5.2 [-8.5, -2.0]* | -0.6 [-3.1, +1.8] |
| cite_top3 − cite_first | ext | +4.3 [+1.3, +7.3]* | +2.7 [+0.6, +4.7]* |
| cite_top3 − direct | ext | -0.9 [-3.7, +1.7] | +2.1 [+0.2, +3.8]* |
| cite_first − answer_first | ext | +0.3 [-2.9, +3.2] | +3.2 [+1.2, +5.2]* |

## Qwen3-8B, shuffled distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 70.7 | 68.0 | 69.6 | 66.7 | 66.9 | 68.4 |
| cite_first | main | 71.5 | 69.6 | 74.0 | 73.9 | 61.6 | 70.1 |
| answer_first | main | 71.7 | 70.4 | 69.6 | 66.9 | 65.6 | 68.8 |
| cite_top3 | main | 72.9 | 71.8 | 73.2 | 74.3 | 69.2 | 72.3 |
| direct | ext | 74.8 | 72.1 | 73.4 | 70.7 | 70.2 | 72.2 |
| cite_first | ext | 71.5 | 69.6 | 74.0 | 73.9 | 61.6 | 70.1 |
| answer_first | ext | 71.7 | 70.4 | 69.6 | 66.9 | 65.6 | 68.8 |
| cite_top3 | ext | 72.9 | 71.8 | 73.2 | 74.3 | 69.2 | 72.3 |

Baselines (main score): closed-book 29.2, oracle 90.0.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 67.7 | 62.2 | 72.3 | 70.1 | 48.5 |
| answer_first | first cited number | 72.8 | 62.4 | 69.1 | 64.8 | 50.8 |
| cite_top3 | first cited number | 77.5 | 56.8 | 67.5 | 65.8 | 41.4 |
| cite_top3 | gold among the 3 cited | 86.8 | 75.5 | 84.9 | 88.9 | 67.6 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 446/485 (92.0%) | 170/515 (33.0%) | 345/384 (89.8%) |
| pooled (all 5) | main | 2956/3208 (92.1%) | 550/1792 (30.7%) | 1242/1494 (83.1%) |
| pos 20 | ext | 446/485 (92.0%) | 170/515 (33.0%) | 345/384 (89.8%) |
| pooled (all 5) | ext | 2956/3208 (92.1%) | 550/1792 (30.7%) | 1242/1494 (83.1%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | +0.8 [-1.9, +3.4] | +1.6 [-1.2, +4.4] | +4.4 [+1.5, +7.2]* | +7.2 [+4.5, +9.9]* | -5.3 [-8.1, -2.5]* | +1.7 [-0.4, +3.8] |
| cite_top3 − cite_first | main | +1.4 [-1.1, +3.8] | +2.2 [-0.1, +4.6] | -0.8 [-3.2, +1.7] | +0.4 [-1.9, +2.8] | +7.6 [+5.2, +10.2]* | +2.2 [+0.5, +3.8]* |
| cite_top3 − direct | main | +2.2 [-0.3, +4.6] | +3.8 [+1.5, +6.1]* | +3.6 [+1.5, +5.8]* | +7.6 [+5.3, +9.9]* | +2.3 [+0.1, +4.5]* | +3.9 [+2.3, +5.5]* |
| cite_first − answer_first | main | -0.2 [-2.5, +2.1] | -0.8 [-3.1, +1.4] | +4.4 [+2.0, +6.9]* | +7.0 [+4.5, +9.4]* | -4.0 [-6.6, -1.5]* | +1.3 [-0.4, +2.9] |
| cite_first − direct | ext | -3.3 [-5.8, -0.9]* | -2.5 [-5.3, +0.2] | +0.6 [-2.2, +3.3] | +3.2 [+0.5, +5.9]* | -8.6 [-11.5, -5.9]* | -2.1 [-4.1, -0.2]* |
| cite_top3 − cite_first | ext | +1.4 [-1.1, +3.8] | +2.2 [-0.1, +4.6] | -0.8 [-3.2, +1.7] | +0.4 [-1.9, +2.8] | +7.6 [+5.2, +10.2]* | +2.2 [+0.5, +3.8]* |
| cite_top3 − direct | ext | -1.9 [-4.0, +0.2] | -0.3 [-2.6, +1.9] | -0.2 [-2.3, +1.9] | +3.6 [+1.5, +5.8]* | -1.0 [-3.1, +1.0] | +0.0 [-1.3, +1.5] |
| cite_first − answer_first | ext | -0.2 [-2.5, +2.1] | -0.8 [-3.1, +1.4] | +4.4 [+2.0, +6.9]* | +7.0 [+4.5, +9.4]* | -4.0 [-6.6, -1.5]* | +1.3 [-0.4, +2.9] |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 66.2 | 62.6 | 64.2 | 61.8 | 61.1 | 63.2 |
| cite_first | main | 67.8 | 65.6 | 70.8 | 71.2 | 56.7 | 66.4 |
| answer_first | main | 66.6 | 66.4 | 65.0 | 61.3 | 59.7 | 63.8 |
| cite_top3 | main | 67.8 | 67.3 | 68.4 | 70.0 | 63.6 | 67.4 |
| direct | ext | 69.7 | 67.2 | 68.0 | 65.6 | 64.5 | 67.0 |
| cite_first | ext | 67.8 | 65.6 | 70.8 | 71.2 | 56.7 | 66.4 |
| answer_first | ext | 66.6 | 66.4 | 65.0 | 61.3 | 59.7 | 63.8 |
| cite_top3 | ext | 67.8 | 67.3 | 68.4 | 70.0 | 63.6 | 67.4 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -4.4 [-7.7, -1.2]* | +3.2 [+0.7, +5.6]* |
| cite_top3 − cite_first | main | +6.8 [+4.0, +9.7]* | +1.0 [-0.9, +3.0] |
| cite_top3 − direct | main | +2.4 [-0.3, +5.1] | +4.2 [+2.1, +6.2]* |
| cite_first − answer_first | main | -2.9 [-6.0, +0.3] | +2.6 [+0.6, +4.6]* |
| cite_first − direct | ext | -7.7 [-10.9, -4.5]* | -0.6 [-3.0, +1.8] |
| cite_top3 − cite_first | ext | +6.8 [+4.0, +9.7]* | +1.0 [-0.9, +3.0] |
| cite_top3 − direct | ext | -0.9 [-3.6, +1.6] | +0.4 [-1.5, +2.2] |
| cite_first − answer_first | ext | -2.9 [-6.0, +0.3] | +2.6 [+0.6, +4.6]* |

## Qwen3-14B, retrieved distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 77.4 | 72.5 | 71.5 | 70.1 | 73.1 | 72.9 |
| cite_first | main | 72.9 | 72.5 | 73.6 | 73.2 | 68.7 | 72.2 |
| answer_first | main | 75.1 | 69.0 | 68.6 | 67.1 | 67.8 | 69.5 |
| cite_top3 | main | 75.2 | 74.7 | 74.6 | 74.5 | 74.1 | 74.6 |
| direct | ext | 78.9 | 74.0 | 73.3 | 71.7 | 74.4 | 74.5 |
| cite_first | ext | 72.9 | 72.5 | 73.6 | 73.2 | 68.7 | 72.2 |
| answer_first | ext | 75.1 | 69.0 | 68.6 | 67.1 | 67.8 | 69.5 |
| cite_top3 | ext | 75.2 | 74.7 | 74.6 | 74.5 | 74.1 | 74.6 |

Baselines (main score): closed-book 37.1, oracle 91.0.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 67.3 | 70.1 | 68.6 | 67.1 | 52.6 |
| answer_first | first cited number | 71.3 | 69.7 | 68.4 | 66.3 | 58.4 |
| cite_top3 | first cited number | 77.4 | 66.3 | 58.3 | 47.5 | 27.0 |
| cite_top3 | gold among the 3 cited | 82.7 | 85.0 | 85.6 | 86.3 | 78.8 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 504/526 (95.8%) | 183/474 (38.6%) | 291/313 (93.0%) |
| pooled (all 5) | main | 3070/3257 (94.3%) | 539/1743 (30.9%) | 1204/1391 (86.6%) |
| pos 20 | ext | 504/526 (95.8%) | 183/474 (38.6%) | 291/313 (93.0%) |
| pooled (all 5) | ext | 3070/3257 (94.3%) | 539/1743 (30.9%) | 1204/1391 (86.6%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -4.5 [-7.1, -1.8]* | +0.0 [-2.6, +2.5] | +2.1 [-0.4, +4.6] | +3.1 [+0.7, +5.4]* | -4.4 [-6.8, -2.0]* | -0.7 [-2.5, +1.1] |
| cite_top3 − cite_first | main | +2.3 [-0.1, +4.6] | +2.2 [-0.1, +4.7] | +1.0 [-1.3, +3.4] | +1.3 [-1.1, +3.5] | +5.4 [+3.2, +7.7]* | +2.4 [+0.8, +4.2]* |
| cite_top3 − direct | main | -2.2 [-4.2, -0.2]* | +2.2 [+0.3, +4.2]* | +3.1 [+1.1, +5.1]* | +4.4 [+2.3, +6.6]* | +1.0 [-1.1, +3.1] | +1.7 [+0.3, +3.0]* |
| cite_first − answer_first | main | -2.2 [-4.6, +0.1] | +3.5 [+1.3, +5.7]* | +5.0 [+2.6, +7.3]* | +6.1 [+3.8, +8.4]* | +0.9 [-1.3, +3.0] | +2.7 [+1.0, +4.2]* |
| cite_first − direct | ext | -6.0 [-8.7, -3.3]* | -1.5 [-4.0, +1.0] | +0.3 [-2.2, +2.7] | +1.5 [-0.9, +3.8] | -5.7 [-8.2, -3.3]* | -2.3 [-4.1, -0.5]* |
| cite_top3 − cite_first | ext | +2.3 [-0.1, +4.6] | +2.2 [-0.1, +4.7] | +1.0 [-1.3, +3.4] | +1.3 [-1.1, +3.5] | +5.4 [+3.2, +7.7]* | +2.4 [+0.8, +4.2]* |
| cite_top3 − direct | ext | -3.7 [-5.7, -1.6]* | +0.7 [-1.3, +2.7] | +1.3 [-0.7, +3.2] | +2.8 [+0.6, +4.9]* | -0.3 [-2.4, +1.8] | +0.2 [-1.2, +1.4] |
| cite_first − answer_first | ext | -2.2 [-4.6, +0.1] | +3.5 [+1.3, +5.7]* | +5.0 [+2.6, +7.3]* | +6.1 [+3.8, +8.4]* | +0.9 [-1.3, +3.0] | +2.7 [+1.0, +4.2]* |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 73.3 | 68.1 | 67.2 | 65.3 | 68.6 | 68.5 |
| cite_first | main | 69.3 | 68.6 | 70.1 | 70.0 | 64.1 | 68.4 |
| answer_first | main | 71.2 | 64.8 | 65.3 | 63.4 | 64.0 | 65.7 |
| cite_top3 | main | 70.9 | 70.0 | 70.4 | 69.8 | 70.2 | 70.3 |
| direct | ext | 74.9 | 69.7 | 68.8 | 66.9 | 69.8 | 70.0 |
| cite_first | ext | 69.3 | 68.6 | 70.1 | 70.0 | 64.1 | 68.4 |
| answer_first | ext | 71.2 | 64.8 | 65.3 | 63.4 | 64.0 | 65.7 |
| cite_top3 | ext | 70.9 | 70.0 | 70.4 | 69.8 | 70.2 | 70.3 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -4.5 [-7.3, -1.5]* | -0.1 [-2.1, +2.0] |
| cite_top3 − cite_first | main | +6.1 [+3.5, +8.8]* | +1.8 [-0.1, +3.8] |
| cite_top3 − direct | main | +1.6 [-0.9, +4.1] | +1.8 [+0.2, +3.4]* |
| cite_first − answer_first | main | +0.1 [-2.4, +2.8] | +2.7 [+0.9, +4.6]* |
| cite_first − direct | ext | -5.7 [-8.7, -2.7]* | -1.6 [-3.7, +0.5] |
| cite_top3 − cite_first | ext | +6.1 [+3.5, +8.8]* | +1.8 [-0.1, +3.8] |
| cite_top3 − direct | ext | +0.4 [-2.1, +2.8] | +0.2 [-1.3, +1.9] |
| cite_first − answer_first | ext | +0.1 [-2.4, +2.8] | +2.7 [+0.9, +4.6]* |

## Qwen3-14B, shuffled distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 76.5 | 72.2 | 73.4 | 72.2 | 74.2 | 73.7 |
| cite_first | main | 73.6 | 71.6 | 73.4 | 73.2 | 68.4 | 72.0 |
| answer_first | main | 74.9 | 69.6 | 69.6 | 68.7 | 70.2 | 70.6 |
| cite_top3 | main | 76.0 | 73.4 | 75.2 | 75.4 | 73.3 | 74.7 |
| direct | ext | 77.8 | 73.7 | 74.9 | 73.8 | 75.4 | 75.1 |
| cite_first | ext | 73.6 | 71.6 | 73.4 | 73.2 | 68.4 | 72.0 |
| answer_first | ext | 74.9 | 69.6 | 69.6 | 68.7 | 70.2 | 70.6 |
| cite_top3 | ext | 76.1 | 73.4 | 75.2 | 75.4 | 73.3 | 74.7 |

Baselines (main score): closed-book 36.4, oracle 91.0.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 67.8 | 68.8 | 68.8 | 66.2 | 49.1 |
| answer_first | first cited number | 73.9 | 70.4 | 70.3 | 67.9 | 59.3 |
| cite_top3 | first cited number | 79.2 | 69.5 | 61.8 | 51.8 | 26.4 |
| cite_top3 | gold among the 3 cited | 85.3 | 81.0 | 86.3 | 87.1 | 75.5 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 472/491 (96.1%) | 212/509 (41.7%) | 297/316 (94.0%) |
| pooled (all 5) | main | 3017/3207 (94.1%) | 585/1793 (32.6%) | 1208/1398 (86.4%) |
| pos 20 | ext | 472/491 (96.1%) | 212/509 (41.7%) | 297/316 (94.0%) |
| pooled (all 5) | ext | 3017/3207 (94.1%) | 585/1793 (32.6%) | 1208/1398 (86.4%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -2.9 [-5.4, -0.6]* | -0.6 [-3.2, +1.8] | +0.0 [-2.4, +2.3] | +1.0 [-1.5, +3.4] | -5.8 [-8.2, -3.4]* | -1.7 [-3.6, +0.0] |
| cite_top3 − cite_first | main | +2.4 [+0.0, +4.9] | +1.8 [-0.3, +4.3] | +1.8 [-0.5, +4.1] | +2.2 [-0.1, +4.7] | +4.9 [+2.4, +7.3]* | +2.6 [+0.9, +4.4]* |
| cite_top3 − direct | main | -0.5 [-2.5, +1.4] | +1.2 [-0.9, +3.3] | +1.8 [-0.3, +3.9] | +3.2 [+1.0, +5.4]* | -0.9 [-3.1, +1.3] | +1.0 [-0.5, +2.4] |
| cite_first − answer_first | main | -1.3 [-3.6, +0.9] | +2.0 [-0.6, +4.4] | +3.8 [+1.4, +6.1]* | +4.5 [+2.1, +6.7]* | -1.8 [-4.2, +0.5] | +1.4 [-0.3, +3.0] |
| cite_first − direct | ext | -4.2 [-6.6, -1.9]* | -2.1 [-4.8, +0.4] | -1.5 [-3.9, +0.8] | -0.6 [-3.2, +1.8] | -7.0 [-9.5, -4.7]* | -3.1 [-4.9, -1.3]* |
| cite_top3 − cite_first | ext | +2.5 [+0.1, +5.0]* | +1.8 [-0.3, +4.3] | +1.8 [-0.5, +4.1] | +2.2 [-0.1, +4.7] | +4.9 [+2.4, +7.3]* | +2.6 [+1.0, +4.4]* |
| cite_top3 − direct | ext | -1.7 [-3.6, +0.3] | -0.3 [-2.4, +1.8] | +0.3 [-1.9, +2.3] | +1.6 [-0.5, +3.7] | -2.1 [-4.3, +0.0] | -0.4 [-1.8, +1.0] |
| cite_first − answer_first | ext | -1.3 [-3.6, +0.9] | +2.0 [-0.6, +4.4] | +3.8 [+1.4, +6.1]* | +4.5 [+2.1, +6.7]* | -1.8 [-4.2, +0.5] | +1.4 [-0.3, +3.0] |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 72.6 | 67.8 | 69.3 | 67.7 | 70.0 | 69.5 |
| cite_first | main | 70.1 | 68.1 | 70.2 | 70.0 | 64.0 | 68.5 |
| answer_first | main | 71.0 | 65.6 | 65.8 | 64.2 | 65.8 | 66.5 |
| cite_top3 | main | 71.3 | 69.0 | 71.2 | 71.0 | 68.8 | 70.3 |
| direct | ext | 73.6 | 68.9 | 70.2 | 68.9 | 70.8 | 70.5 |
| cite_first | ext | 70.1 | 68.1 | 70.2 | 70.0 | 64.0 | 68.5 |
| answer_first | ext | 71.0 | 65.6 | 65.8 | 64.2 | 65.8 | 66.5 |
| cite_top3 | ext | 71.4 | 69.0 | 71.2 | 71.0 | 68.8 | 70.3 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -6.0 [-8.9, -3.2]* | -1.0 [-3.2, +1.1] |
| cite_top3 − cite_first | main | +4.8 [+1.7, +7.7]* | +1.8 [-0.1, +4.0] |
| cite_top3 − direct | main | -1.2 [-3.7, +1.3] | +0.8 [-0.9, +2.5] |
| cite_first − answer_first | main | -1.9 [-4.7, +0.9] | +2.0 [+0.1, +3.8]* |
| cite_first − direct | ext | -6.8 [-9.9, -3.9]* | -2.0 [-4.2, +0.1] |
| cite_top3 − cite_first | ext | +4.8 [+1.7, +7.7]* | +1.8 [-0.1, +4.0] |
| cite_top3 − direct | ext | -2.0 [-4.5, +0.5] | -0.2 [-1.8, +1.5] |
| cite_first − answer_first | ext | -1.9 [-4.7, +0.9] | +2.0 [+0.1, +3.8]* |

## Qwen3-1.7B, random distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 87.3 | 84.5 | 83.8 | 84.1 | 85.8 | 85.1 |
| cite_first | main | 83.3 | 80.4 | 80.7 | 80.7 | 75.8 | 80.2 |
| answer_first | main | 85.2 | 78.6 | 79.2 | 78.3 | 84.3 | 81.1 |
| cite_top3 | main | 76.3 | 71.5 | 73.4 | 73.0 | 70.1 | 72.9 |
| direct | ext | 91.2 | 89.6 | 88.4 | 88.2 | 89.8 | 89.4 |
| cite_first | ext | 83.3 | 80.5 | 80.7 | 80.7 | 75.8 | 80.2 |
| answer_first | ext | 85.3 | 79.0 | 79.5 | 78.6 | 84.3 | 81.3 |
| cite_top3 | ext | 76.3 | 71.7 | 73.8 | 73.4 | 70.5 | 73.1 |

Baselines (main score): closed-book 17.7, oracle 82.6.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 98.7 | 98.7 | 99.1 | 97.8 | 72.5 |
| answer_first | first cited number | 95.7 | 97.0 | 96.3 | 96.2 | 90.2 |
| cite_top3 | first cited number | 99.4 | 99.0 | 98.2 | 91.0 | 40.9 |
| cite_top3 | gold among the 3 cited | 99.7 | 99.5 | 99.9 | 99.7 | 87.7 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 594/725 (81.9%) | 164/275 (59.6%) | 111/242 (45.9%) |
| pooled (all 5) | main | 3830/4668 (82.0%) | 179/332 (53.9%) | 153/991 (15.4%) |
| pos 20 | ext | 594/725 (81.9%) | 164/275 (59.6%) | 111/242 (45.9%) |
| pooled (all 5) | ext | 3831/4668 (82.1%) | 179/332 (53.9%) | 153/990 (15.5%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 4.6 | 4.3 | 2.7 | 4.3 | 8.2 |
| number 1–20 and among the 3 cited documents | 3.5 | 2.9 | 1.6 | 2.4 | 6.6 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | -4.0 [-6.6, -1.4]* | -4.1 [-7.2, -1.3]* | -3.1 [-5.9, -0.3]* | -3.4 [-6.2, -0.5]* | -10.0 [-13.1, -6.9]* | -4.9 [-7.1, -2.8]* |
| cite_top3 − cite_first | main | -7.0 [-9.4, -4.7]* | -8.9 [-11.4, -6.4]* | -7.3 [-9.8, -5.0]* | -7.7 [-10.1, -5.2]* | -5.7 [-8.2, -3.0]* | -7.3 [-8.8, -5.7]* |
| cite_top3 − direct | main | -11.0 [-14.1, -8.0]* | -13.0 [-16.1, -10.0]* | -10.4 [-13.4, -7.4]* | -11.1 [-14.0, -8.0]* | -15.7 [-18.8, -12.5]* | -12.2 [-14.7, -9.8]* |
| cite_first − answer_first | main | -1.9 [-4.2, +0.3] | +1.8 [-0.7, +4.2] | +1.5 [-1.1, +3.9] | +2.4 [+0.0, +5.0] | -8.5 [-11.1, -6.1]* | -0.9 [-2.5, +0.6] |
| cite_first − direct | ext | -7.9 [-10.4, -5.4]* | -9.1 [-11.8, -6.4]* | -7.7 [-10.4, -5.1]* | -7.5 [-10.2, -4.8]* | -14.0 [-17.1, -11.2]* | -9.2 [-11.3, -7.4]* |
| cite_top3 − cite_first | ext | -7.0 [-9.4, -4.7]* | -8.8 [-11.3, -6.4]* | -6.9 [-9.4, -4.5]* | -7.3 [-9.8, -4.9]* | -5.3 [-7.9, -2.6]* | -7.1 [-8.6, -5.5]* |
| cite_top3 − direct | ext | -14.9 [-17.8, -12.0]* | -17.9 [-20.7, -15.1]* | -14.6 [-17.5, -11.9]* | -14.8 [-17.7, -11.9]* | -19.3 [-22.4, -16.2]* | -16.3 [-18.5, -14.1]* |
| cite_first − answer_first | ext | -2.0 [-4.3, +0.1] | +1.5 [-1.0, +3.9] | +1.2 [-1.4, +3.5] | +2.1 [-0.3, +4.6] | -8.5 [-11.1, -6.1]* | -1.1 [-2.6, +0.4] |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

(Subset defined by the RETRIEVED distractors, for comparability; the random distractors contain no whole-token gold answer by construction (31/1000 questions still have a substring match under the scoring rule).)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 85.4 | 83.4 | 82.5 | 82.4 | 84.4 | 83.6 |
| cite_first | main | 81.3 | 77.3 | 78.4 | 78.1 | 72.9 | 77.6 |
| answer_first | main | 82.6 | 76.0 | 76.6 | 75.4 | 82.4 | 78.6 |
| cite_top3 | main | 73.2 | 68.6 | 71.3 | 70.2 | 66.8 | 70.0 |
| direct | ext | 89.9 | 88.8 | 86.9 | 86.5 | 88.3 | 88.1 |
| cite_first | ext | 81.3 | 77.3 | 78.4 | 78.1 | 72.9 | 77.6 |
| answer_first | ext | 82.8 | 76.4 | 76.9 | 75.7 | 82.4 | 78.8 |
| cite_top3 | ext | 73.2 | 68.9 | 71.6 | 70.6 | 67.3 | 70.3 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | -11.5 [-15.1, -7.9]* | -6.0 [-8.6, -3.6]* |
| cite_top3 − cite_first | main | -6.1 [-9.3, -3.1]* | -7.6 [-9.5, -5.8]* |
| cite_top3 − direct | main | -17.6 [-21.4, -13.9]* | -13.6 [-16.4, -10.8]* |
| cite_first − answer_first | main | -9.5 [-12.6, -6.5]* | -1.0 [-2.9, +0.9] |
| cite_first − direct | ext | -15.4 [-19.0, -11.9]* | -10.5 [-12.8, -8.3]* |
| cite_top3 − cite_first | ext | -5.6 [-8.8, -2.7]* | -7.3 [-9.1, -5.5]* |
| cite_top3 − direct | ext | -21.0 [-24.6, -17.5]* | -17.8 [-20.3, -15.2]* |
| cite_first − answer_first | ext | -9.5 [-12.6, -6.5]* | -1.2 [-3.1, +0.6] |

## Qwen3-4B, random distractors (n = 1000)

### Accuracy by gold position

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 91.8 | 90.4 | 90.0 | 88.9 | 89.6 | 90.1 |
| cite_first | main | 93.0 | 92.5 | 92.9 | 92.5 | 91.5 | 92.5 |
| answer_first | main | 88.8 | 87.9 | 87.2 | 87.2 | 86.0 | 87.4 |
| cite_top3 | main | 91.9 | 91.6 | 91.3 | 91.6 | 91.8 | 91.6 |
| direct | ext | 93.1 | 91.9 | 91.3 | 90.8 | 91.5 | 91.7 |
| cite_first | ext | 93.0 | 92.5 | 92.9 | 92.5 | 91.5 | 92.5 |
| answer_first | ext | 88.8 | 87.9 | 87.2 | 87.2 | 86.0 | 87.4 |
| cite_top3 | ext | 91.9 | 91.6 | 91.3 | 91.6 | 91.8 | 91.6 |

Baselines (main score): closed-book 26.3, oracle 90.1.

### Citation accuracy by gold position (% of outputs whose citation is the gold document)

| condition | measure | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|---|
| cite_first | first cited number | 99.8 | 99.8 | 99.7 | 99.5 | 99.5 |
| answer_first | first cited number | 99.6 | 99.8 | 99.7 | 99.3 | 99.2 |
| cite_top3 | first cited number | 99.9 | 99.6 | 99.5 | 99.3 | 98.5 |
| cite_top3 | gold among the 3 cited | 100.0 | 99.9 | 99.9 | 100.0 | 100.0 |

### cite_first: answer accuracy given citation right / wrong

| positions | score | cite right: correct/n (rate) | cite wrong: correct/n (rate) | wrong answers with wrong citation |
|---|---|---|---|---|
| pos 20 | main | 914/995 (91.9%) | 1/5 (20.0%) | 4/85 (4.7%) |
| pooled (all 5) | main | 4621/4983 (92.7%) | 3/17 (17.6%) | 14/376 (3.7%) |
| pos 20 | ext | 914/995 (91.9%) | 1/5 (20.0%) | 4/85 (4.7%) |
| pooled (all 5) | ext | 4621/4983 (92.7%) | 3/17 (17.6%) | 14/376 (3.7%) |

### cite_top3 format failures: answer is only a number and does not match a gold answer (% of outputs)

| definition | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 |
|---|---|---|---|---|---|
| number 1–20 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| number 1–20 and among the 3 cited documents | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

### Paired differences, points, mean [95% CI] (all questions)

| comparison | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | 5-pos mean |
|---|---|---|---|---|---|---|---|
| cite_first − direct | main | +1.2 [-0.4, +2.8] | +2.1 [+0.2, +3.9]* | +2.9 [+1.0, +4.8]* | +3.6 [+1.5, +5.5]* | +1.9 [-0.1, +3.9] | +2.3 [+0.9, +3.7]* |
| cite_top3 − cite_first | main | -1.1 [-2.4, +0.3] | -0.9 [-2.6, +0.6] | -1.6 [-3.2, +0.0] | -0.9 [-2.3, +0.5] | +0.3 [-1.2, +1.7] | -0.8 [-1.8, +0.1] |
| cite_top3 − direct | main | +0.1 [-1.5, +1.7] | +1.2 [-0.7, +3.0] | +1.3 [-0.4, +3.0] | +2.7 [+0.7, +4.7]* | +2.2 [+0.6, +3.9]* | +1.5 [+0.2, +2.7]* |
| cite_first − answer_first | main | +4.2 [+2.5, +6.0]* | +4.6 [+2.8, +6.4]* | +5.7 [+3.9, +7.6]* | +5.3 [+3.5, +7.2]* | +5.5 [+3.7, +7.4]* | +5.1 [+3.8, +6.3]* |
| cite_first − direct | ext | -0.1 [-1.6, +1.3] | +0.6 [-1.1, +2.3] | +1.6 [-0.3, +3.5] | +1.7 [-0.2, +3.6] | +0.0 [-1.9, +1.8] | +0.8 [-0.6, +2.1] |
| cite_top3 − cite_first | ext | -1.1 [-2.4, +0.3] | -0.9 [-2.6, +0.6] | -1.6 [-3.2, +0.0] | -0.9 [-2.3, +0.5] | +0.3 [-1.2, +1.7] | -0.8 [-1.8, +0.1] |
| cite_top3 − direct | ext | -1.2 [-2.6, +0.2] | -0.3 [-2.1, +1.4] | +0.0 [-1.7, +1.6] | +0.8 [-1.0, +2.6] | +0.3 [-1.2, +1.8] | -0.1 [-1.2, +1.0] |
| cite_first − answer_first | ext | +4.2 [+2.5, +6.0]* | +4.6 [+2.8, +6.4]* | +5.7 [+3.9, +7.6]* | +5.3 [+3.5, +7.2]* | +5.5 [+3.7, +7.4]* | +5.1 [+3.8, +6.3]* |

### Clean subset (no retrieved distractor's title+text contains a gold answer; n = 749)

(Subset defined by the RETRIEVED distractors, for comparability; the random distractors contain no whole-token gold answer by construction (31/1000 questions still have a substring match under the scoring rule).)

| condition | score | pos 1 | pos 5 | pos 10 | pos 15 | pos 20 | mean |
|---|---|---|---|---|---|---|---|
| direct | main | 90.1 | 88.9 | 88.8 | 86.8 | 87.6 | 88.4 |
| cite_first | main | 91.9 | 91.3 | 91.6 | 91.5 | 90.5 | 91.3 |
| answer_first | main | 86.9 | 86.0 | 85.3 | 85.3 | 84.2 | 85.6 |
| cite_top3 | main | 90.5 | 90.9 | 90.0 | 90.4 | 90.5 | 90.5 |
| direct | ext | 91.5 | 90.4 | 90.0 | 88.8 | 89.7 | 90.1 |
| cite_first | ext | 91.9 | 91.3 | 91.6 | 91.5 | 90.5 | 91.3 |
| answer_first | ext | 86.9 | 86.0 | 85.3 | 85.3 | 84.2 | 85.6 |
| cite_top3 | ext | 90.5 | 90.9 | 90.0 | 90.4 | 90.5 | 90.5 |

| comparison (clean) | score | pos 20 | 5-pos mean |
|---|---|---|---|
| cite_first − direct | main | +2.9 [+0.5, +5.3]* | +2.9 [+1.2, +4.6]* |
| cite_top3 − cite_first | main | +0.0 [-1.9, +1.7] | -0.9 [-2.1, +0.2] |
| cite_top3 − direct | main | +2.9 [+0.9, +4.9]* | +2.0 [+0.6, +3.6]* |
| cite_first − answer_first | main | +6.3 [+4.0, +8.5]* | +5.8 [+4.2, +7.4]* |
| cite_first − direct | ext | +0.8 [-1.5, +2.9] | +1.3 [-0.3, +2.9] |
| cite_top3 − cite_first | ext | +0.0 [-1.9, +1.7] | -0.9 [-2.1, +0.2] |
| cite_top3 − direct | ext | +0.8 [-0.9, +2.7] | +0.4 [-0.9, +1.8] |
| cite_first − answer_first | ext | +6.3 [+4.0, +8.5]* | +5.8 [+4.2, +7.4]* |

## Changes vs legacy scoring

Label = setting · condition · position · measure. Legacy = scoring before the fixes (reproduces the saved summaries).

### Percentages and percentage-point differences (every cell whose 1-decimal display changes or that moved by ≥ 0.1 point)

| cell | legacy | fixed | change |
|---|---|---|---|
| 1.7B retrieved · cite_first · pos 1 · ext acc | 63.30 | 63.40 | +0.10 |
| 1.7B retrieved · cite_first · pos 10 · ext acc | 55.50 | 55.60 | +0.10 |
| 1.7B retrieved · cite_first · pos 15 · ext acc | 46.30 | 46.40 | +0.10 |
| 1.7B retrieved · cite_first · pos mean · ext acc | 50.42 | 50.48 | +0.06 |
| 1.7B retrieved · answer_first · pos 1 · ext acc | 61.10 | 61.00 | -0.10 |
| 1.7B retrieved · answer_first · pos 5 · ext acc | 49.30 | 49.20 | -0.10 |
| 1.7B retrieved · answer_first · pos 10 · ext acc | 49.20 | 49.00 | -0.20 |
| 1.7B retrieved · answer_first · pos 15 · ext acc | 46.30 | 46.20 | -0.10 |
| 1.7B retrieved · answer_first · pos 20 · ext acc | 50.60 | 50.50 | -0.10 |
| 1.7B retrieved · answer_first · pos mean · ext acc | 51.30 | 51.18 | -0.12 |
| 1.7B retrieved · answer_first first · pos 1 · citation | 49.00 | 52.10 | +3.10 |
| 1.7B retrieved · answer_first first · pos 5 · citation | 51.70 | 55.00 | +3.30 |
| 1.7B retrieved · answer_first first · pos 10 · citation | 57.40 | 60.10 | +2.70 |
| 1.7B retrieved · answer_first first · pos 15 · citation | 44.40 | 46.90 | +2.50 |
| 1.7B retrieved · answer_first first · pos 20 · citation | 26.70 | 28.60 | +1.90 |
| 1.7B retrieved · cite_first · pos pooled · ext acc_given_cite_right | 82.60 | 82.74 | +0.14 |
| 1.7B retrieved · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 84.83 | 84.94 | +0.10 |
| 1.7B retrieved (clean) · cite_first · pos 1 · ext acc | 57.41 | 57.54 | +0.13 |
| 1.7B retrieved (clean) · cite_first · pos 10 · ext acc | 50.20 | 50.33 | +0.13 |
| 1.7B retrieved (clean) · cite_first · pos 15 · ext acc | 40.85 | 40.99 | +0.13 |
| 1.7B retrieved (clean) · cite_first · pos mean · ext acc | 44.22 | 44.30 | +0.08 |
| 1.7B retrieved · cite_first-direct · pos 1 · ext diff | -7.40 | -7.30 | +0.10 |
| 1.7B retrieved · cite_first-direct · pos 10 · ext diff | -3.10 | -3.00 | +0.10 |
| 1.7B retrieved · cite_first-direct · pos 15 · ext diff | -9.60 | -9.50 | +0.10 |
| 1.7B retrieved · cite_top3-cite_first · pos 1 · ext diff | -10.40 | -10.50 | -0.10 |
| 1.7B retrieved · cite_top3-cite_first · pos 10 · ext diff | -7.70 | -7.80 | -0.10 |
| 1.7B retrieved · cite_top3-cite_first · pos 15 · ext diff | -1.80 | -1.90 | -0.10 |
| 1.7B retrieved · cite_first-answer_first · pos mean · ext diff | -0.88 | -0.70 | +0.18 |
| 1.7B retrieved · cite_first-answer_first · pos 1 · ext diff | 2.20 | 2.40 | +0.20 |
| 1.7B retrieved · cite_first-answer_first · pos 5 · ext diff | 2.00 | 2.10 | +0.10 |
| 1.7B retrieved · cite_first-answer_first · pos 10 · ext diff | 6.30 | 6.60 | +0.30 |
| 1.7B retrieved · cite_first-answer_first · pos 15 · ext diff | 0.00 | 0.20 | +0.20 |
| 1.7B retrieved · cite_first-answer_first · pos 20 · ext diff | -14.90 | -14.80 | +0.10 |
| 1.7B retrieved (clean) · cite_first-direct · pos mean · ext diff | -10.20 | -10.12 | +0.08 |
| 1.7B retrieved (clean) · cite_top3-cite_first · pos mean · ext diff | -3.87 | -3.95 | -0.08 |
| 1.7B retrieved (clean) · cite_first-answer_first · pos mean · ext diff | 0.40 | 0.48 | +0.08 |
| 1.7B shuffled · cite_first · pos 1 · ext acc | 61.40 | 61.50 | +0.10 |
| 1.7B shuffled · cite_first · pos 5 · ext acc | 53.10 | 53.20 | +0.10 |
| 1.7B shuffled · cite_first · pos 15 · ext acc | 46.40 | 46.50 | +0.10 |
| 1.7B shuffled · cite_first · pos mean · ext acc | 49.60 | 49.66 | +0.06 |
| 1.7B shuffled · answer_first · pos 1 · ext acc | 62.30 | 62.20 | -0.10 |
| 1.7B shuffled · answer_first first · pos 1 · citation | 51.40 | 54.10 | +2.70 |
| 1.7B shuffled · answer_first first · pos 5 · citation | 54.00 | 55.60 | +1.60 |
| 1.7B shuffled · answer_first first · pos 10 · citation | 56.20 | 58.60 | +2.40 |
| 1.7B shuffled · answer_first first · pos 15 · citation | 44.10 | 45.90 | +1.80 |
| 1.7B shuffled · answer_first first · pos 20 · citation | 26.30 | 27.40 | +1.10 |
| 1.7B shuffled (clean) · cite_first · pos 1 · ext acc | 55.54 | 55.67 | +0.13 |
| 1.7B shuffled (clean) · cite_first · pos 5 · ext acc | 48.46 | 48.60 | +0.13 |
| 1.7B shuffled (clean) · cite_first · pos 15 · ext acc | 40.99 | 41.12 | +0.13 |
| 1.7B shuffled (clean) · cite_first · pos mean · ext acc | 43.87 | 43.95 | +0.08 |
| 1.7B shuffled · cite_first-direct · pos 1 · ext diff | -9.30 | -9.20 | +0.10 |
| 1.7B shuffled · cite_first-direct · pos 5 · ext diff | -8.10 | -8.00 | +0.10 |
| 1.7B shuffled · cite_first-direct · pos 15 · ext diff | -10.00 | -9.90 | +0.10 |
| 1.7B shuffled · cite_top3-cite_first · pos 1 · ext diff | -5.70 | -5.80 | -0.10 |
| 1.7B shuffled · cite_top3-cite_first · pos 5 · ext diff | -4.20 | -4.30 | -0.10 |
| 1.7B shuffled · cite_top3-cite_first · pos 15 · ext diff | -3.00 | -3.10 | -0.10 |
| 1.7B shuffled · cite_first-answer_first · pos 1 · ext diff | -0.90 | -0.70 | +0.20 |
| 1.7B shuffled · cite_first-answer_first · pos 5 · ext diff | 2.60 | 2.70 | +0.10 |
| 1.7B shuffled · cite_first-answer_first · pos 15 · ext diff | -2.00 | -1.90 | +0.10 |
| 1.7B shuffled (clean) · cite_top3-cite_first · pos mean · ext diff | -2.99 | -3.07 | -0.08 |
| 4B retrieved · cite_first · pos 1 · ext acc | 68.20 | 68.30 | +0.10 |
| 4B retrieved · cite_first · pos 5 · ext acc | 67.40 | 67.50 | +0.10 |
| 4B retrieved · cite_first · pos 10 · ext acc | 67.70 | 67.80 | +0.10 |
| 4B retrieved · cite_first · pos 15 · ext acc | 65.40 | 65.50 | +0.10 |
| 4B retrieved · cite_first · pos 20 · ext acc | 59.60 | 59.70 | +0.10 |
| 4B retrieved · cite_first · pos mean · ext acc | 65.66 | 65.76 | +0.10 |
| 4B retrieved · answer_first · pos 5 · ext acc | 61.10 | 61.00 | -0.10 |
| 4B retrieved · answer_first · pos 10 · ext acc | 57.70 | 57.60 | -0.10 |
| 4B retrieved · answer_first · pos mean · ext acc | 60.08 | 60.04 | -0.04 |
| 4B retrieved · answer_first first · pos 10 · citation | 61.90 | 62.00 | +0.10 |
| 4B retrieved · answer_first first · pos 15 · citation | 54.80 | 54.90 | +0.10 |
| 4B retrieved · cite_first · pos 20 · ext acc_given_cite_wrong | 29.12 | 29.33 | +0.20 |
| 4B retrieved · cite_first · pos pooled · ext acc_given_cite_right | 91.17 | 91.31 | +0.13 |
| 4B retrieved · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 84.68 | 84.87 | +0.19 |
| 4B retrieved (clean) · cite_first · pos 1 · ext acc | 63.82 | 63.95 | +0.13 |
| 4B retrieved (clean) · cite_first · pos 5 · ext acc | 62.35 | 62.48 | +0.13 |
| 4B retrieved (clean) · cite_first · pos 10 · ext acc | 63.55 | 63.68 | +0.13 |
| 4B retrieved (clean) · cite_first · pos 15 · ext acc | 60.48 | 60.61 | +0.13 |
| 4B retrieved (clean) · cite_first · pos 20 · ext acc | 53.14 | 53.27 | +0.13 |
| 4B retrieved (clean) · cite_first · pos mean · ext acc | 60.67 | 60.80 | +0.13 |
| 4B retrieved · cite_first-direct · pos mean · ext diff | -6.20 | -6.10 | +0.10 |
| 4B retrieved · cite_first-direct · pos 1 · ext diff | -9.40 | -9.30 | +0.10 |
| 4B retrieved · cite_first-direct · pos 5 · ext diff | -4.90 | -4.80 | +0.10 |
| 4B retrieved · cite_first-direct · pos 10 · ext diff | -4.00 | -3.90 | +0.10 |
| 4B retrieved · cite_first-direct · pos 15 · ext diff | -3.90 | -3.80 | +0.10 |
| 4B retrieved · cite_first-direct · pos 20 · ext diff | -8.80 | -8.70 | +0.10 |
| 4B retrieved · cite_top3-cite_first · pos mean · ext diff | 4.26 | 4.16 | -0.10 |
| 4B retrieved · cite_top3-cite_first · pos 1 · ext diff | 4.00 | 3.90 | -0.10 |
| 4B retrieved · cite_top3-cite_first · pos 5 · ext diff | 4.00 | 3.90 | -0.10 |
| 4B retrieved · cite_top3-cite_first · pos 10 · ext diff | 2.90 | 2.80 | -0.10 |
| 4B retrieved · cite_top3-cite_first · pos 15 · ext diff | 4.70 | 4.60 | -0.10 |
| 4B retrieved · cite_top3-cite_first · pos 20 · ext diff | 5.70 | 5.60 | -0.10 |
| 4B retrieved · cite_first-answer_first · pos mean · ext diff | 5.58 | 5.72 | +0.14 |
| 4B retrieved · cite_first-answer_first · pos 1 · ext diff | -0.40 | -0.30 | +0.10 |
| 4B retrieved · cite_first-answer_first · pos 5 · ext diff | 6.30 | 6.50 | +0.20 |
| 4B retrieved · cite_first-answer_first · pos 10 · ext diff | 10.00 | 10.20 | +0.20 |
| 4B retrieved · cite_first-answer_first · pos 15 · ext diff | 9.30 | 9.40 | +0.10 |
| 4B retrieved · cite_first-answer_first · pos 20 · ext diff | 2.70 | 2.80 | +0.10 |
| 4B retrieved (clean) · cite_first-direct · pos mean · ext diff | -5.77 | -5.63 | +0.13 |
| 4B retrieved (clean) · cite_first-direct · pos 20 · ext diff | -9.08 | -8.95 | +0.13 |
| 4B retrieved (clean) · cite_top3-cite_first · pos mean · ext diff | 3.85 | 3.71 | -0.13 |
| 4B retrieved (clean) · cite_top3-cite_first · pos 20 · ext diff | 6.14 | 6.01 | -0.13 |
| 4B retrieved (clean) · cite_first-answer_first · pos mean · ext diff | 6.11 | 6.25 | +0.13 |
| 4B retrieved (clean) · cite_first-answer_first · pos 20 · ext diff | 2.27 | 2.40 | +0.13 |
| 4B shuffled · cite_first · pos 1 · ext acc | 68.20 | 68.30 | +0.10 |
| 4B shuffled · cite_first · pos 15 · ext acc | 64.80 | 64.90 | +0.10 |
| 4B shuffled · cite_first · pos 20 · ext acc | 56.50 | 56.60 | +0.10 |
| 4B shuffled · answer_first first · pos 1 · citation | 67.50 | 67.60 | +0.10 |
| 4B shuffled · answer_first first · pos 5 · citation | 61.30 | 61.40 | +0.10 |
| 4B shuffled · answer_first first · pos 15 · citation | 56.50 | 56.70 | +0.20 |
| 4B shuffled · cite_first · pos 20 · ext acc_given_cite_wrong | 30.04 | 30.22 | +0.18 |
| 4B shuffled · cite_first · pos pooled · ext acc_given_cite_right | 91.61 | 91.68 | +0.07 |
| 4B shuffled · cite_first · pos pooled · ext acc_given_cite_wrong | 30.64 | 30.68 | +0.05 |
| 4B shuffled · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 86.19 | 86.28 | +0.09 |
| 4B shuffled (clean) · cite_first · pos 1 · ext acc | 63.95 | 64.09 | +0.13 |
| 4B shuffled (clean) · cite_first · pos 15 · ext acc | 59.41 | 59.55 | +0.13 |
| 4B shuffled (clean) · cite_first · pos 20 · ext acc | 49.80 | 49.93 | +0.13 |
| 4B shuffled (clean) · cite_first · pos mean · ext acc | 60.61 | 60.69 | +0.08 |
| 4B shuffled · cite_first-direct · pos 1 · ext diff | -10.10 | -10.00 | +0.10 |
| 4B shuffled · cite_first-direct · pos 15 · ext diff | -4.90 | -4.80 | +0.10 |
| 4B shuffled · cite_first-direct · pos 20 · ext diff | -12.40 | -12.30 | +0.10 |
| 4B shuffled · cite_top3-cite_first · pos 1 · ext diff | 4.00 | 3.90 | -0.10 |
| 4B shuffled · cite_top3-cite_first · pos 15 · ext diff | 6.10 | 6.00 | -0.10 |
| 4B shuffled · cite_top3-cite_first · pos 20 · ext diff | 8.30 | 8.20 | -0.10 |
| 4B shuffled · cite_first-answer_first · pos 1 · ext diff | -0.20 | -0.10 | +0.10 |
| 4B shuffled · cite_first-answer_first · pos 15 · ext diff | 6.50 | 6.60 | +0.10 |
| 4B shuffled · cite_first-answer_first · pos 20 · ext diff | -0.30 | -0.20 | +0.10 |
| 4B shuffled (clean) · cite_first-direct · pos mean · ext diff | -6.38 | -6.30 | +0.08 |
| 4B shuffled (clean) · cite_first-direct · pos 20 · ext diff | -12.42 | -12.28 | +0.13 |
| 4B shuffled (clean) · cite_top3-cite_first · pos mean · ext diff | 4.67 | 4.59 | -0.08 |
| 4B shuffled (clean) · cite_top3-cite_first · pos 20 · ext diff | 9.75 | 9.61 | -0.13 |
| 4B shuffled (clean) · cite_first-answer_first · pos mean · ext diff | 4.67 | 4.75 | +0.08 |
| 4B shuffled (clean) · cite_first-answer_first · pos 20 · ext diff | -0.67 | -0.53 | +0.13 |
| 8B retrieved · cite_first · pos 1 · ext acc | 71.60 | 71.70 | +0.10 |
| 8B retrieved · answer_first · pos 1 · ext acc | 71.90 | 71.80 | -0.10 |
| 8B retrieved · answer_first first · pos 1 · citation | 70.00 | 70.50 | +0.50 |
| 8B retrieved · answer_first first · pos 5 · citation | 61.50 | 61.90 | +0.40 |
| 8B retrieved · answer_first first · pos 10 · citation | 69.30 | 69.90 | +0.60 |
| 8B retrieved · answer_first first · pos 15 · citation | 63.10 | 63.70 | +0.60 |
| 8B retrieved · answer_first first · pos 20 · citation | 51.60 | 52.10 | +0.50 |
| 8B retrieved · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 82.52 | 82.57 | +0.05 |
| 8B retrieved (clean) · cite_first · pos 1 · ext acc | 68.49 | 68.62 | +0.13 |
| 8B retrieved · cite_first-direct · pos 1 · ext diff | -4.60 | -4.50 | +0.10 |
| 8B retrieved · cite_top3-cite_first · pos 1 · ext diff | 1.30 | 1.20 | -0.10 |
| 8B retrieved · cite_first-answer_first · pos 1 · ext diff | -0.30 | -0.10 | +0.20 |
| 8B shuffled · cite_first · pos 1 · ext acc | 71.40 | 71.50 | +0.10 |
| 8B shuffled · cite_first · pos 20 · ext acc | 61.50 | 61.60 | +0.10 |
| 8B shuffled · answer_first first · pos 1 · citation | 71.80 | 72.80 | +1.00 |
| 8B shuffled · answer_first first · pos 5 · citation | 62.20 | 62.40 | +0.20 |
| 8B shuffled · answer_first first · pos 10 · citation | 68.60 | 69.10 | +0.50 |
| 8B shuffled · answer_first first · pos 15 · citation | 64.20 | 64.80 | +0.60 |
| 8B shuffled · answer_first first · pos 20 · citation | 50.70 | 50.80 | +0.10 |
| 8B shuffled · cite_first · pos 20 · ext acc_given_cite_wrong | 32.82 | 33.01 | +0.19 |
| 8B shuffled · cite_first · pos 20 · ext share_wrong_answers_with_wrong_cite | 89.87 | 89.84 | -0.03 |
| 8B shuffled · cite_first · pos pooled · ext acc_given_cite_wrong | 30.64 | 30.69 | +0.06 |
| 8B shuffled (clean) · cite_first · pos 1 · ext acc | 67.69 | 67.82 | +0.13 |
| 8B shuffled (clean) · cite_first · pos 20 · ext acc | 56.61 | 56.74 | +0.13 |
| 8B shuffled · cite_first-direct · pos mean · ext diff | -2.16 | -2.12 | +0.04 |
| 8B shuffled · cite_first-direct · pos 1 · ext diff | -3.40 | -3.30 | +0.10 |
| 8B shuffled · cite_first-direct · pos 20 · ext diff | -8.70 | -8.60 | +0.10 |
| 8B shuffled · cite_top3-cite_first · pos 1 · ext diff | 1.50 | 1.40 | -0.10 |
| 8B shuffled · cite_top3-cite_first · pos 20 · ext diff | 7.70 | 7.60 | -0.10 |
| 8B shuffled · cite_first-answer_first · pos mean · ext diff | 1.24 | 1.28 | +0.04 |
| 8B shuffled · cite_first-answer_first · pos 1 · ext diff | -0.30 | -0.20 | +0.10 |
| 8B shuffled · cite_first-answer_first · pos 20 · ext diff | -4.10 | -4.00 | +0.10 |
| 8B shuffled (clean) · cite_first-direct · pos 20 · ext diff | -7.88 | -7.74 | +0.13 |
| 8B shuffled (clean) · cite_top3-cite_first · pos 20 · ext diff | 6.94 | 6.81 | -0.13 |
| 8B shuffled (clean) · cite_first-answer_first · pos 20 · ext diff | -3.07 | -2.94 | +0.13 |
| 14B retrieved · cite_first · pos 1 · ext acc | 72.80 | 72.90 | +0.10 |
| 14B retrieved · cite_first · pos 20 · ext acc | 68.60 | 68.70 | +0.10 |
| 14B retrieved · cite_first · pos mean · ext acc | 72.14 | 72.18 | +0.04 |
| 14B retrieved · answer_first · pos 15 · ext acc | 67.20 | 67.10 | -0.10 |
| 14B retrieved · cite_first · pos 20 · ext acc_given_cite_wrong | 38.40 | 38.61 | +0.21 |
| 14B retrieved · cite_first · pos pooled · ext acc_given_cite_right | 94.23 | 94.26 | +0.03 |
| 14B retrieved · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 86.50 | 86.56 | +0.05 |
| 14B retrieved · cite_top3 · pos 5 · number-only format failure % | 0.10 | 0.00 | -0.10 |
| 14B retrieved · cite_top3 · pos 10 · number-only format failure % | 0.10 | 0.00 | -0.10 |
| 14B retrieved · cite_top3 · pos 15 · number-only format failure % | 0.10 | 0.00 | -0.10 |
| 14B retrieved · cite_top3 · pos 20 · number-only format failure % | 0.10 | 0.00 | -0.10 |
| 14B retrieved (clean) · cite_first · pos 1 · ext acc | 69.16 | 69.29 | +0.13 |
| 14B retrieved (clean) · cite_first · pos 20 · ext acc | 63.95 | 64.09 | +0.13 |
| 14B retrieved · cite_first-direct · pos 1 · ext diff | -6.10 | -6.00 | +0.10 |
| 14B retrieved · cite_first-direct · pos 20 · ext diff | -5.80 | -5.70 | +0.10 |
| 14B retrieved · cite_top3-cite_first · pos mean · ext diff | 2.48 | 2.44 | -0.04 |
| 14B retrieved · cite_top3-cite_first · pos 1 · ext diff | 2.40 | 2.30 | -0.10 |
| 14B retrieved · cite_top3-cite_first · pos 20 · ext diff | 5.50 | 5.40 | -0.10 |
| 14B retrieved · cite_first-answer_first · pos mean · ext diff | 2.60 | 2.66 | +0.06 |
| 14B retrieved · cite_first-answer_first · pos 1 · ext diff | -2.30 | -2.20 | +0.10 |
| 14B retrieved · cite_first-answer_first · pos 15 · ext diff | 6.00 | 6.10 | +0.10 |
| 14B retrieved · cite_first-answer_first · pos 20 · ext diff | 0.80 | 0.90 | +0.10 |
| 14B retrieved (clean) · cite_first-direct · pos mean · ext diff | -1.66 | -1.60 | +0.05 |
| 14B retrieved (clean) · cite_first-direct · pos 20 · ext diff | -5.87 | -5.74 | +0.13 |
| 14B retrieved (clean) · cite_top3-cite_first · pos mean · ext diff | 1.90 | 1.84 | -0.05 |
| 14B retrieved (clean) · cite_top3-cite_first · pos 20 · ext diff | 6.28 | 6.14 | -0.13 |
| 14B retrieved (clean) · cite_first-answer_first · pos mean · ext diff | 2.64 | 2.70 | +0.05 |
| 14B retrieved (clean) · cite_first-answer_first · pos 20 · ext diff | 0.00 | 0.13 | +0.13 |
| 14B shuffled · cite_first · pos 1 · ext acc | 73.50 | 73.60 | +0.10 |
| 14B shuffled · cite_first · pos 10 · ext acc | 73.30 | 73.40 | +0.10 |
| 14B shuffled · cite_first · pos pooled · ext acc_given_cite_right | 94.01 | 94.08 | +0.06 |
| 14B shuffled · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 86.29 | 86.41 | +0.12 |
| 14B shuffled · cite_top3 · pos 10 · number-only format failure % | 0.10 | 0.00 | -0.10 |
| 14B shuffled · cite_top3 · pos 20 · number-only format failure % | 0.10 | 0.00 | -0.10 |
| 14B shuffled (clean) · cite_first · pos 1 · ext acc | 69.96 | 70.09 | +0.13 |
| 14B shuffled (clean) · cite_first · pos 10 · ext acc | 70.09 | 70.23 | +0.13 |
| 14B shuffled (clean) · cite_first · pos mean · ext acc | 68.41 | 68.46 | +0.05 |
| 14B shuffled · cite_first-direct · pos 1 · ext diff | -4.30 | -4.20 | +0.10 |
| 14B shuffled · cite_first-direct · pos 10 · ext diff | -1.60 | -1.50 | +0.10 |
| 14B shuffled · cite_top3-cite_first · pos mean · ext diff | 2.68 | 2.64 | -0.04 |
| 14B shuffled · cite_top3-cite_first · pos 1 · ext diff | 2.60 | 2.50 | -0.10 |
| 14B shuffled · cite_top3-cite_first · pos 10 · ext diff | 1.90 | 1.80 | -0.10 |
| 14B shuffled · cite_first-answer_first · pos 1 · ext diff | -1.40 | -1.30 | +0.10 |
| 14B shuffled · cite_first-answer_first · pos 10 · ext diff | 3.70 | 3.80 | +0.10 |
| 14B shuffled (clean) · cite_first-direct · pos mean · ext diff | -2.06 | -2.00 | +0.05 |
| 14B shuffled (clean) · cite_top3-cite_first · pos mean · ext diff | 1.87 | 1.82 | -0.05 |
| 14B shuffled (clean) · cite_first-answer_first · pos mean · ext diff | 1.92 | 1.98 | +0.05 |
| 1.7B random · cite_first · pos 5 · main acc | 80.30 | 80.40 | +0.10 |
| 1.7B random · cite_first · pos 1 · ext acc | 83.20 | 83.30 | +0.10 |
| 1.7B random · cite_first · pos 5 · ext acc | 80.40 | 80.50 | +0.10 |
| 1.7B random · cite_first · pos 15 · ext acc | 80.60 | 80.70 | +0.10 |
| 1.7B random · cite_first · pos 20 · ext acc | 75.70 | 75.80 | +0.10 |
| 1.7B random · cite_first · pos mean · ext acc | 80.12 | 80.20 | +0.08 |
| 1.7B random · cite_top3 · pos 1 · ext acc | 76.20 | 76.30 | +0.10 |
| 1.7B random · cite_top3 · pos 5 · ext acc | 71.60 | 71.70 | +0.10 |
| 1.7B random · cite_top3 · pos 15 · ext acc | 73.30 | 73.40 | +0.10 |
| 1.7B random · cite_top3 · pos 20 · ext acc | 70.40 | 70.50 | +0.10 |
| 1.7B random · answer_first first · pos 1 · citation | 92.70 | 95.70 | +3.00 |
| 1.7B random · answer_first first · pos 5 · citation | 95.10 | 97.00 | +1.90 |
| 1.7B random · answer_first first · pos 10 · citation | 94.00 | 96.30 | +2.30 |
| 1.7B random · answer_first first · pos 15 · citation | 94.60 | 96.20 | +1.60 |
| 1.7B random · answer_first first · pos 20 · citation | 86.50 | 90.20 | +3.70 |
| 1.7B random · cite_first · pos 20 · ext acc_given_cite_right | 81.79 | 81.93 | +0.14 |
| 1.7B random · cite_first · pos 20 · ext share_wrong_answers_with_wrong_cite | 45.68 | 45.87 | +0.19 |
| 1.7B random · cite_first · pos pooled · ext acc_given_cite_right | 81.98 | 82.07 | +0.09 |
| 1.7B random · cite_first · pos pooled · ext share_wrong_answers_with_wrong_cite | 15.39 | 15.45 | +0.06 |
| 1.7B random · cite_top3 · pos 1 · number-only format failure % | 4.70 | 4.60 | -0.10 |
| 1.7B random (clean) · cite_first · pos 5 · main acc | 77.17 | 77.30 | +0.13 |
| 1.7B random (clean) · cite_first · pos 1 · ext acc | 81.17 | 81.31 | +0.13 |
| 1.7B random (clean) · cite_first · pos 5 · ext acc | 77.17 | 77.30 | +0.13 |
| 1.7B random (clean) · cite_first · pos 15 · ext acc | 77.97 | 78.10 | +0.13 |
| 1.7B random (clean) · cite_first · pos 20 · ext acc | 72.76 | 72.90 | +0.13 |
| 1.7B random (clean) · cite_first · pos mean · ext acc | 77.49 | 77.60 | +0.11 |
| 1.7B random (clean) · cite_top3 · pos 1 · ext acc | 73.03 | 73.16 | +0.13 |
| 1.7B random (clean) · cite_top3 · pos 5 · ext acc | 68.76 | 68.89 | +0.13 |
| 1.7B random (clean) · cite_top3 · pos 15 · ext acc | 70.49 | 70.63 | +0.13 |
| 1.7B random (clean) · cite_top3 · pos 20 · ext acc | 67.16 | 67.29 | +0.13 |
| 1.7B random (clean) · cite_top3 · pos mean · ext acc | 70.20 | 70.31 | +0.11 |
| 1.7B random · cite_first-direct · pos 5 · main diff | -4.20 | -4.10 | +0.10 |
| 1.7B random · cite_top3-cite_first · pos 5 · main diff | -8.80 | -8.90 | -0.10 |
| 1.7B random · cite_first-answer_first · pos mean · main diff | -0.96 | -0.94 | +0.02 |
| 1.7B random · cite_first-answer_first · pos 5 · main diff | 1.70 | 1.80 | +0.10 |
| 1.7B random · cite_first-direct · pos mean · ext diff | -9.32 | -9.24 | +0.08 |
| 1.7B random · cite_first-direct · pos 1 · ext diff | -8.00 | -7.90 | +0.10 |
| 1.7B random · cite_first-direct · pos 5 · ext diff | -9.20 | -9.10 | +0.10 |
| 1.7B random · cite_first-direct · pos 15 · ext diff | -7.60 | -7.50 | +0.10 |
| 1.7B random · cite_first-direct · pos 20 · ext diff | -14.10 | -14.00 | +0.10 |
| 1.7B random · cite_top3-direct · pos mean · ext diff | -16.38 | -16.30 | +0.08 |
| 1.7B random · cite_top3-direct · pos 1 · ext diff | -15.00 | -14.90 | +0.10 |
| 1.7B random · cite_top3-direct · pos 5 · ext diff | -18.00 | -17.90 | +0.10 |
| 1.7B random · cite_top3-direct · pos 15 · ext diff | -14.90 | -14.80 | +0.10 |
| 1.7B random · cite_top3-direct · pos 20 · ext diff | -19.40 | -19.30 | +0.10 |
| 1.7B random · cite_first-answer_first · pos mean · ext diff | -1.22 | -1.14 | +0.08 |
| 1.7B random · cite_first-answer_first · pos 1 · ext diff | -2.10 | -2.00 | +0.10 |
| 1.7B random · cite_first-answer_first · pos 5 · ext diff | 1.40 | 1.50 | +0.10 |
| 1.7B random · cite_first-answer_first · pos 15 · ext diff | 2.00 | 2.10 | +0.10 |
| 1.7B random · cite_first-answer_first · pos 20 · ext diff | -8.60 | -8.50 | +0.10 |
| 1.7B random (clean) · cite_first-direct · pos mean · main diff | -6.06 | -6.03 | +0.03 |
| 1.7B random (clean) · cite_first-direct · pos mean · ext diff | -10.57 | -10.47 | +0.11 |
| 1.7B random (clean) · cite_first-direct · pos 20 · ext diff | -15.49 | -15.35 | +0.13 |
| 1.7B random (clean) · cite_top3-direct · pos mean · ext diff | -17.86 | -17.76 | +0.11 |
| 1.7B random (clean) · cite_top3-direct · pos 20 · ext diff | -21.09 | -20.96 | +0.13 |
| 1.7B random (clean) · cite_first-answer_first · pos mean · ext diff | -1.34 | -1.23 | +0.11 |
| 1.7B random (clean) · cite_first-answer_first · pos 20 · ext diff | -9.61 | -9.48 | +0.13 |
| 4B random · cite_first · pos 1 · ext acc | 92.90 | 93.00 | +0.10 |
| 4B random · cite_first · pos 5 · ext acc | 92.40 | 92.50 | +0.10 |
| 4B random · cite_first · pos 10 · ext acc | 92.80 | 92.90 | +0.10 |
| 4B random · cite_first · pos 15 · ext acc | 92.40 | 92.50 | +0.10 |
| 4B random · cite_first · pos 20 · ext acc | 91.40 | 91.50 | +0.10 |
| 4B random · cite_first · pos mean · ext acc | 92.38 | 92.48 | +0.10 |
| 4B random · answer_first · pos 20 · ext acc | 86.10 | 86.00 | -0.10 |
| 4B random · cite_top3 · pos 1 · ext acc | 91.80 | 91.90 | +0.10 |
| 4B random · cite_top3 · pos 20 · ext acc | 91.70 | 91.80 | +0.10 |
| 4B random · answer_first first · pos 1 · citation | 99.50 | 99.60 | +0.10 |
| 4B random · answer_first first · pos 15 · citation | 99.10 | 99.30 | +0.20 |
| 4B random · answer_first first · pos 20 · citation | 99.10 | 99.20 | +0.10 |
| 4B random · cite_first · pos 20 · ext acc_given_cite_right | 91.76 | 91.86 | +0.10 |
| 4B random · cite_first · pos pooled · ext acc_given_cite_right | 92.63 | 92.74 | +0.10 |
| 4B random (clean) · cite_first · pos 1 · ext acc | 91.72 | 91.86 | +0.13 |
| 4B random (clean) · cite_first · pos 5 · ext acc | 91.19 | 91.32 | +0.13 |
| 4B random (clean) · cite_first · pos 10 · ext acc | 91.46 | 91.59 | +0.13 |
| 4B random (clean) · cite_first · pos 15 · ext acc | 91.32 | 91.46 | +0.13 |
| 4B random (clean) · cite_first · pos 20 · ext acc | 90.39 | 90.52 | +0.13 |
| 4B random (clean) · cite_first · pos mean · ext acc | 91.21 | 91.35 | +0.13 |
| 4B random (clean) · cite_top3 · pos 1 · ext acc | 90.39 | 90.52 | +0.13 |
| 4B random (clean) · cite_top3 · pos 20 · ext acc | 90.39 | 90.52 | +0.13 |
| 4B random (clean) · cite_top3 · pos mean · ext acc | 90.41 | 90.47 | +0.05 |
| 4B random · cite_first-direct · pos mean · ext diff | 0.66 | 0.76 | +0.10 |
| 4B random · cite_first-direct · pos 1 · ext diff | -0.20 | -0.10 | +0.10 |
| 4B random · cite_first-direct · pos 5 · ext diff | 0.50 | 0.60 | +0.10 |
| 4B random · cite_first-direct · pos 10 · ext diff | 1.50 | 1.60 | +0.10 |
| 4B random · cite_first-direct · pos 15 · ext diff | 1.60 | 1.70 | +0.10 |
| 4B random · cite_first-direct · pos 20 · ext diff | -0.10 | 0.00 | +0.10 |
| 4B random · cite_top3-cite_first · pos 5 · ext diff | -0.80 | -0.90 | -0.10 |
| 4B random · cite_top3-cite_first · pos 10 · ext diff | -1.50 | -1.60 | -0.10 |
| 4B random · cite_top3-cite_first · pos 15 · ext diff | -0.80 | -0.90 | -0.10 |
| 4B random · cite_top3-direct · pos 1 · ext diff | -1.30 | -1.20 | +0.10 |
| 4B random · cite_top3-direct · pos 20 · ext diff | 0.20 | 0.30 | +0.10 |
| 4B random · cite_first-answer_first · pos mean · ext diff | 4.94 | 5.06 | +0.12 |
| 4B random · cite_first-answer_first · pos 1 · ext diff | 4.10 | 4.20 | +0.10 |
| 4B random · cite_first-answer_first · pos 5 · ext diff | 4.50 | 4.60 | +0.10 |
| 4B random · cite_first-answer_first · pos 10 · ext diff | 5.60 | 5.70 | +0.10 |
| 4B random · cite_first-answer_first · pos 15 · ext diff | 5.20 | 5.30 | +0.10 |
| 4B random · cite_first-answer_first · pos 20 · ext diff | 5.30 | 5.50 | +0.20 |
| 4B random (clean) · cite_first-direct · pos mean · ext diff | 1.15 | 1.28 | +0.13 |
| 4B random (clean) · cite_first-direct · pos 20 · ext diff | 0.67 | 0.80 | +0.13 |
| 4B random (clean) · cite_top3-cite_first · pos mean · ext diff | -0.80 | -0.88 | -0.08 |
| 4B random (clean) · cite_top3-direct · pos mean · ext diff | 0.35 | 0.40 | +0.05 |
| 4B random (clean) · cite_top3-direct · pos 20 · ext diff | 0.67 | 0.80 | +0.13 |
| 4B random (clean) · cite_first-answer_first · pos mean · ext diff | 5.66 | 5.79 | +0.13 |
| 4B random (clean) · cite_first-answer_first · pos 20 · ext diff | 6.14 | 6.28 | +0.13 |

319 percentage cells changed.

Note: 1.7B random · cite_first · pos 5 (qid 1438): the output is "Document: [5]\nAnswer: Document: [5]\nAnswer: Thomas Jefferson ..."; stripping "Document: [5]" from the first Answer line leaves it empty, so the parser's next-line fallback takes the following line, which contains the gold answer.

### Counts (cite_first, number of outputs) that changed

| cell | legacy | fixed | change |
|---|---|---|---|
| 1.7B retrieved · cite_first · pos pooled · ext n_correct_given_cite_right | 1785 | 1788 | +3 |
| 1.7B retrieved · cite_first · pos pooled · ext n_answer_wrong | 2479 | 2476 | -3 |
| 1.7B shuffled · cite_first · pos pooled · ext n_correct_given_cite_right | 1716 | 1717 | +1 |
| 1.7B shuffled · cite_first · pos pooled · ext n_correct_given_cite_wrong | 764 | 766 | +2 |
| 1.7B shuffled · cite_first · pos pooled · ext n_answer_wrong | 2520 | 2517 | -3 |
| 1.7B shuffled · cite_first · pos pooled · ext n_wrong_answers_with_wrong_cite | 2111 | 2109 | -2 |
| 4B retrieved · cite_first · pos 20 · ext n_correct_given_cite_wrong | 143 | 144 | +1 |
| 4B retrieved · cite_first · pos 20 · ext n_answer_wrong | 404 | 403 | -1 |
| 4B retrieved · cite_first · pos 20 · ext n_wrong_answers_with_wrong_cite | 348 | 347 | -1 |
| 4B retrieved · cite_first · pos pooled · ext n_correct_given_cite_right | 2716 | 2720 | +4 |
| 4B retrieved · cite_first · pos pooled · ext n_correct_given_cite_wrong | 567 | 568 | +1 |
| 4B retrieved · cite_first · pos pooled · ext n_answer_wrong | 1717 | 1712 | -5 |
| 4B retrieved · cite_first · pos pooled · ext n_wrong_answers_with_wrong_cite | 1454 | 1453 | -1 |
| 4B shuffled · cite_first · pos 20 · ext n_correct_given_cite_wrong | 167 | 168 | +1 |
| 4B shuffled · cite_first · pos 20 · ext n_answer_wrong | 435 | 434 | -1 |
| 4B shuffled · cite_first · pos 20 · ext n_wrong_answers_with_wrong_cite | 389 | 388 | -1 |
| 4B shuffled · cite_first · pos pooled · ext n_correct_given_cite_right | 2610 | 2612 | +2 |
| 4B shuffled · cite_first · pos pooled · ext n_correct_given_cite_wrong | 659 | 660 | +1 |
| 4B shuffled · cite_first · pos pooled · ext n_answer_wrong | 1731 | 1728 | -3 |
| 4B shuffled · cite_first · pos pooled · ext n_wrong_answers_with_wrong_cite | 1492 | 1491 | -1 |
| 8B retrieved · cite_first · pos pooled · ext n_correct_given_cite_right | 2966 | 2967 | +1 |
| 8B retrieved · cite_first · pos pooled · ext n_answer_wrong | 1516 | 1515 | -1 |
| 8B shuffled · cite_first · pos 20 · ext n_correct_given_cite_wrong | 169 | 170 | +1 |
| 8B shuffled · cite_first · pos 20 · ext n_answer_wrong | 385 | 384 | -1 |
| 8B shuffled · cite_first · pos 20 · ext n_wrong_answers_with_wrong_cite | 346 | 345 | -1 |
| 8B shuffled · cite_first · pos pooled · ext n_correct_given_cite_right | 2955 | 2956 | +1 |
| 8B shuffled · cite_first · pos pooled · ext n_correct_given_cite_wrong | 549 | 550 | +1 |
| 8B shuffled · cite_first · pos pooled · ext n_answer_wrong | 1496 | 1494 | -2 |
| 8B shuffled · cite_first · pos pooled · ext n_wrong_answers_with_wrong_cite | 1243 | 1242 | -1 |
| 14B retrieved · cite_first · pos 20 · ext n_correct_given_cite_wrong | 182 | 183 | +1 |
| 14B retrieved · cite_first · pos 20 · ext n_answer_wrong | 314 | 313 | -1 |
| 14B retrieved · cite_first · pos 20 · ext n_wrong_answers_with_wrong_cite | 292 | 291 | -1 |
| 14B retrieved · cite_first · pos pooled · ext n_correct_given_cite_right | 3069 | 3070 | +1 |
| 14B retrieved · cite_first · pos pooled · ext n_correct_given_cite_wrong | 538 | 539 | +1 |
| 14B retrieved · cite_first · pos pooled · ext n_answer_wrong | 1393 | 1391 | -2 |
| 14B retrieved · cite_first · pos pooled · ext n_wrong_answers_with_wrong_cite | 1205 | 1204 | -1 |
| 14B shuffled · cite_first · pos pooled · ext n_correct_given_cite_right | 3015 | 3017 | +2 |
| 14B shuffled · cite_first · pos pooled · ext n_answer_wrong | 1400 | 1398 | -2 |
| 1.7B random · cite_first · pos pooled · main n_correct_given_cite_right | 3829 | 3830 | +1 |
| 1.7B random · cite_first · pos pooled · main n_answer_wrong | 992 | 991 | -1 |
| 1.7B random · cite_first · pos 20 · ext n_correct_given_cite_right | 593 | 594 | +1 |
| 1.7B random · cite_first · pos 20 · ext n_answer_wrong | 243 | 242 | -1 |
| 1.7B random · cite_first · pos pooled · ext n_correct_given_cite_right | 3827 | 3831 | +4 |
| 1.7B random · cite_first · pos pooled · ext n_answer_wrong | 994 | 990 | -4 |
| 4B random · cite_first · pos 20 · ext n_correct_given_cite_right | 913 | 914 | +1 |
| 4B random · cite_first · pos 20 · ext n_answer_wrong | 86 | 85 | -1 |
| 4B random · cite_first · pos pooled · ext n_correct_given_cite_right | 4616 | 4621 | +5 |
| 4B random · cite_first · pos pooled · ext n_answer_wrong | 381 | 376 | -5 |

48 counts changed.
