# AI interaction and verification log

## 26 December 2026 · Codex

The ChatGPT brief dated 25 December proposed starting with a Qwen baseline and two controls, for a total of five conditions. The team has yet to confirm this choice. Add the exact tool versions if available. This log contains no model inference results.

| Proposal or risk | Automated check by Codex | Action and follow-up check | Remaining work for the team |
|---|---|---|---|
| Collect 50 Wikipedia pages | The collector retrieved 49 articles. Blue tang yielded no usable body text. Of the 49 articles, 47 provided passages. | Kept 282 passages without replacing the missing page. Checked character offsets and the 150-token limit. | Inspect the sources and sentence boundaries. |
| Answer leakage in short questions | The normalized alias check found “egg laying” in the platypus question. | Rewrote the question to remove the answer choices and added a check that blocks export if an alias appears in the question. All 30 questions passed the new check on export. | Review each question and its aliases. No human reviewer has signed off yet. |
| Passage position and prompt integrity | Re-encoded all 150 prompts separately with the Qwen 1.5B chat template. Checked token counts, decoded passages, and distractor order. | All 150 checks passed. The longest input contained 1,497 tokens. Pilot mode refused to run when no questions had been verified. | Inspect sample prompts for semantic clues and distractors that reveal the answer. |
| Scoring and resuming a run | Eight unit tests passed with the local tokenizer. Generated a temporary table and PNG using simulated outputs. Correct answers at both ends and an incorrect answer in the middle should yield a penalty of 1. | The calculated penalty matched the expected value. Saving the same record twice preserved it, and the pipeline rejected an attempt to overwrite it with different content. | Test an actual interruption in Colab. Inspect the responses and recalculate one row by hand. |

The student team must independently verify these automated checks. The notebook's Python cells compiled locally. GPU execution, model performance, and the originality of the research question remain unverified.

## 28 December 2026 · Codex

Switched new collections to the MediaWiki Action API. A live request for Tiger returned revision 1391904515 with section headings and plain text. The original pilot snapshot remains unchanged. The team should compare the API text against its source revision and check the new annotation workflow in Colab before collecting the full dataset.

### Excel import and synthetic run audit

Codex reviewed the archived synthetic run and reconstructed all 15 inputs with the local tokenizer. Strict exact match gave zero even though 11 of the 12 responses with evidence stated the target color in a full sentence. Added a separate review flag for non-exact alias mentions. See [the audit](fixture_audit.md). The group should inspect the raw responses independently and agree on the response format before the pilot.

The new workbook pairs each question with an existing passage ID. Automated tests exercised blank rows, a mismatched corpus, duplicate IDs, incorrect quotes and missing reviewer names. Students still need to verify semantic support and the exported workbook after collaboration.

### Answer-only prompt

After inspecting the fixture responses, the user chose stricter formatting and retained normalized exact match. All five conditions now request the answer alone. Closed-book prompts still omit document references. The earlier fixture archive used the original prompt. Rerun the same three fixtures under a new run name before drawing conclusions about adherence.

## Team verification records

| Date and team member | Tool and version | Suggestion | Team decision | Independent check and outcome | Correction and follow-up check | Impact or remaining limitation |
|---|---|---|---|---|---|---|
