# Audit of the original Qwen fixture run

The supplied fixture-3-v1 archive records Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, FP16 on a Tesla T4, seed 42, sampling disabled. The audit used the archived responses without running the model again.

## What the outputs show

| Condition | Amber | Blue | Crimson | Exact match | Responses giving the expected color |
|---|---|---|---|---:|---:|
| Start | amber | blue | crimson | 0/3 | 3/3 |
| Middle | UNKNOWN | blue | crimson | 0/3 | 2/3 |
| End | amber | blue | crimson | 0/3 | 3/3 |
| Closed-book | UNKNOWN | UNKNOWN | UNKNOWN | 0/3 | 0/3 |
| Oracle | amber | blue | crimson | 0/3 | 3/3 |

Color cells summarize the content of complete sentences. The final column reflects a reading of these specific responses, not a second accuracy metric. The closed-book prompts omit the fictional facts, so abstention is appropriate even though exact match gives no credit.

For example, fixture0-start returned “The color of the crest for fixture0 is amber.” Normalization removes punctuation and case differences, but the remaining sentence differs from “amber”. The same issue explains all 11 responses that gave the right color. The remaining document-based response, fixture0-middle, was UNKNOWN.

## Checks and limits

- All 15 expected context IDs are unique. All records completed, with no pending cases or technical errors. Inputs matched the dataset and input fingerprints after local reconstruction using the specified tokenizer.
- For each question the nine distractors kept their order. The relevant passage appeared once at indices 0, 4 and 9, alone in the oracle, and never in closed-book. The decoded token spans contained the full evidence. Multi-document prompts used 207 or 208 tokens.
- The recorded normalized answers and exact-match decisions reproduce the five zero accuracies and zero contrasts. The zero line in the plot is mathematically consistent but masks a response-format problem.
- The fixture uses artificial numeric names, short passages and some incorrect indefinite articles such as “a amber”. Its three examples cannot establish a positional effect or predict Wikipedia performance. The run did not test a real interruption or long-context GPU use.

## Before the pilot

Keep the original archive unchanged. New runs flag non-exact responses containing an accepted alias for inspection. An answer can mention the right color and contradict it, so the primary metric remains exact match. Consider testing an explicit answer-only instruction on separate development examples before freezing the protocol. Apply any prompt revision consistently and keep it separate from the archived baseline.
