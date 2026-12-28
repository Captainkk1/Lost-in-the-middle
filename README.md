# Lost in the Middle · Animal QA pilot

Does the position of a relevant passage affect a model's ability to answer a short factual question? This pilot establishes a baseline for our three-person NLP project. The team and instructor still need to decide whether to study evidence extraction as an extension. No questions have been reviewed by a human yet, and no model inference results are included.

## Choosing the corpus and prompt

Notebook 1 accepts a project or corpus ZIP. Set `LIST = 'bundled'` for its saved list, `'expanded'` for the optional 200 candidates in `configs/species_200.yaml`, or `'upload'` to select an edited YAML directly. The upload must map each group to a list of distinct article titles. The notebook saves the chosen list as `configs/species.yaml` in the output ZIP. With an API corpus ZIP, the default cache setting preserves existing article revisions and requests missing titles only. Check actual usable counts, redirects and species coverage before allocating annotation work.

Freeze one corpus and one workbook before the team starts. If extending later, move only the input cells (B and D–K) for rows with identical passage IDs and text into the new workbook. Recheck distractors. Never combine an old workbook with a new passage inventory. Keep any questions used for prompt tuning separate from the test set.

For code or other local YAML edits, rebuild the project ZIP with `python -m src.bundle` from the correct working snapshot. Previously downloaded ZIPs retain their original code and settings. Notebook 3 can switch between bundled configurations, limits and run names without rebuilding.

The answer-only prompt asks for a word, short phrase or number and uses UNKNOWN for abstention. Normalized exact match and the alias diagnostic are unchanged. Use a fresh run name for this version. Rerun notebook 2 with updated code and the matching corpus before evaluating previously prepared annotations, since the prompt is part of the frozen preview.

## Excel annotation workflow

For an existing **corpus.zip** and **annotation.xlsx** pair, start with the workbook. Keep the two files together. Different snapshots can share article titles while differing in revision, offsets or passage text.

1. [Collect articles](notebooks/01_data_collection.ipynb) once for each **new corpus**. Upload the project ZIP. Notebook 1 reads `configs/species.yaml`, queries the [MediaWiki Action API](https://www.mediawiki.org/wiki/Extension:TextExtracts), and segments the results with the tokenizer in `configs/pilot.yaml`. Download **corpus.zip** and **annotation.xlsx**. The project includes a layout template under configs. Always fill the generated workbook with the actual passages.
2. **Annotate together** in Excel or Google Sheets. Filter **Passages** by article or group. Open the linked revision to verify the source. Keep every source row, including passages you do not annotate. On **Questions**, choose a passage ID in B. Column C shows the matching text. Fill in D–G with the question, primary answer, verbatim quote and question type. Optionally enter alternative answers separated by `|` in H. The importer adds the main answer automatically. Use I for the reviewer's name, J for human verification and K for notes. Only mark TRUE after a human has checked the question and its evidence. Use each selected passage once. Leave unused rows empty. Keep both tabs and export the complete file as **.xlsx**.
3. [Prepare the dataset](notebooks/02_dataset_preparation.ipynb). Upload **corpus.zip** and the completed **.xlsx**. The importer checks the ID and text inventory, uses the ZIP as the authoritative source, and ignores the calculated display column. It exports questions in sheet order, assigns the test split and retains unreviewed questions for inspection. Check the five prompts per question for semantic leakage. Download **prepared.zip**. It contains questions, passages, articles and preview contexts. Keep the workbook separately.
4. [Evaluate models](notebooks/03_model_evaluation.ipynb). Upload **prepared.zip**. Pilot mode selects only reviewed questions and checks each prompt, seed and passage order against the saved preview before loading weights. Use separate output folders for each model. Rerun notebook 2 when annotations change. Rerun notebook 1 only when collecting a different corpus.

For local use in a fresh data directory, run `python -m src.collect_wikipedia --out data/raw/articles.jsonl`, `python -m src.build_questions --passages-only`, then `python -m src.annotations create annotation.xlsx`. With an existing snapshot, start at the last command. After editing, run `python -m src.annotations import annotation.xlsx`. The import replaces the working questions.jsonl only after validation. Keep previous versions in separate folders. Never run the legacy CSV export on a workbook-based dataset.

## Run the existing pilot in Colab without Git

1. Open [Colab](https://colab.research.google.com/), upload [notebook 3](notebooks/03_model_evaluation.ipynb), and select a GPU runtime for inference.
2. Run the cells in order. Upload `colab-pilot.zip` when prompted. To create or refresh the archive, run `python -m src.bundle` from the repository root. This command uses only the Python standard library and excludes model weights and results.
3. Keep `MODE = 'preview'` to inspect three draft questions. This downloads the tokenizer only. Once the team agrees to download the model weights, switch to `fixture` for 15 generations across three fictional animals. Use these examples only to check the pipeline.
4. After human review, rebuild and upload the ZIP, then switch to `pilot`. Start with `LIMIT = 3` for debugging. Set it to 30 for the full 150 generations. The script selects eligible questions in CSV order. Keep the debugging run separate to avoid counting the first three questions twice.
5. To resume after a disconnect, set `USE_DRIVE = True` before starting. Reuse the same archive, settings, and run name. Without Drive, download the outputs before closing Colab. Choose a new `RUN` when the model, recorded environment, or data changes. Avoid writing to the same folder from concurrent sessions.

## Legacy CSV workflow for the original 30 drafts only

Use [review.csv](data/processed/review.csv) as the master sheet. Save it as a comma-separated UTF-8 file. We suggest dividing the questions into rows 1–10, 11–20, and 21–30, excluding the header. Merge edits by `question_id` before exporting. Preserve all IDs, source links, and passage text. Keep the literal values `true` and `false` when saving from a spreadsheet.

1. Open `source_url` and compare the linked revision with `passage`. Check that `evidence_quote` is a verbatim excerpt that supports the answer. Shorten it if useful. Verify the species and make sure the English question has one clear short answer and gives no clues. Pay particular attention to taxonomic names and alternative phrasings.
2. Edit `question`, `gold_answer`, and `accepted_answers` as needed. Separate accepted answers with `|` and include the primary answer. Run a preview and check the nine distractors in `contexts.jsonl`. The lexical filter can miss paraphrases and synonyms.
3. If unsure, leave `human_verified` set to `false`, explain why in `notes`, and ask a teammate to review the item. After verification, set `human_verified=true` and fill in `reviewer`. Have a second person check disputed items and a sample of the rest.
4. Export the edited sheet before running the pipeline locally. Notebook 2 can do this with `USE_WORKBOOK = False` and the original project ZIP. Keep the ZIP used for the experiment as a frozen dataset snapshot. If you tune prompts, reserve a separate validation set with no species overlap with the test set.

## Run from the repository root

Install the requirements before running the tests. The following example uses the legacy CSV snapshot. For inference, install the full dependencies in Colab or an environment with a compatible CUDA build of PyTorch. Only `fixture` and `pilot` load model weights.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.build_questions --export
python -m src.inference --mode preview --limit 30 --out results/preview-v1
# GPU runs after team approval
python -m src.inference --mode fixture --out results/fixture-v1
python -m src.inference --mode pilot --limit 3 --out results/pilot-3
python -m src.plots results/pilot-3
python -m src.inference --mode pilot --limit 30 --out results/pilot-30
python -m src.plots results/pilot-30
```

The default model is [Qwen 1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). For [Qwen 3B](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), add `--config configs/3b.yaml` and use a separate output directory. Each GPU process releases the model when it exits. The configuration files pin model revisions. We tested the tokenizer locally with Transformers 5.1.0. GPU compatibility and peak memory use still need testing. The pilot uses neither quantization nor training.

## Dataset and experimental design

- **Articles.** `data/raw/articles.jsonl` stores cleaned text, section names, URLs, revision IDs, taxonomic groups, and UTC collection times. On 26 December 2026, the collection script retrieved 49 of 50 target articles. The Blue tang page yielded no usable body text. Some supplementary articles cover groups of species.
- **Passages.** `data/processed/passages.jsonl` contains 282 passages from 47 articles, with up to six per article. The script groups sentences into passages of at most 150 Qwen 1.5B tokens. The median is 136 tokens. It discards oversized sentences and leftover partial blocks. Character offsets in the cleaned text include the start and exclude the end. The section label refers to the start of the passage. Abbreviations and HTML artifacts can affect segmentation.
- **Questions.** The CSV export produces `questions.jsonl`. The 30 drafts cover six species per group, with one question per selected article. Most ask about taxonomy, scientific names, or geography. All use introductory passages, which may limit how well the findings generalize.
- **Reproduction.** Use the supplied snapshot to reproduce the original pilot. For a new corpus, use notebook 1 or start in a clean copy without a data directory. Run `python -m src.collect_wikipedia --out data/raw/articles.jsonl` then `python -m src.build_questions --passages-only`. The collector caches successes in `data/raw/api_cache.jsonl`, spaces out requests and skips ambiguous pages. Select a new cache path with `--cache` for fresh revisions. The collector refuses to overwrite a snapshot. The builder refuses to overwrite an existing review sheet.
- **Conditions.** The script uses seed 42 with each question ID. It takes the first eligible passage from each other article, shuffles candidates, and prioritizes the same taxonomic group. The nine distractors retain their relative order as the relevant passage moves to positions 1, 5, and 10 (indices 0, 4, and 9). The question comes last. The oracle control supplies only the relevant passage. The closed-book control supplies no documents and adjusts the instruction accordingly. Neither control establishes where an individual answer came from.
- **Inference.** The pipeline uses the official chat template, FP16, batch size 1, and greedy decoding with up to 48 new tokens. The total budget is 8,192 tokens including generation, subject to the model's context limit. Inputs are never truncated. In the full prompt, `gold_token_start` is inclusive and `gold_token_end` is exclusive.

## Interpret the outputs

`manifest.json` records settings, versions, fingerprints, and instructions. `contexts.jsonl` contains prompts and passage positions. The pipeline writes one file per attempt in `records/` using an atomic rename. Each file records the response, exact match, elapsed time, and peak allocated CUDA memory in bytes. Failed attempts (`oom`, `too_long`, `error`) remain on record. Resuming the same run processes only missing files. If model loading fails, the process stops before generation.

`summary.csv` reports counts, errors, pending cases, the rate of empty normalized outputs, and accuracy by condition. Exact match accepts listed aliases after Unicode NFKC, case, punctuation, and whitespace normalization. Both empty answers and `UNKNOWN` abstentions count as incorrect. Technical failures are excluded from accuracy. The `alias_in_nonexact` count flags non-exact responses that contain an accepted answer as a whole sequence of words. It can include contradictions. This diagnostic never changes the primary score. See [the synthetic run audit](docs/fixture_audit.md). Manually inspect long answers and outputs that reach the generation limit.

`accuracy.png` and `contrasts.txt` use only questions with successful inference in all five conditions. The **middle penalty** is (start accuracy + end accuracy) / 2 − middle accuracy. Check start minus middle and end minus middle separately. A positive penalty alone does not establish a U-shaped pattern. When comparing models, restrict both runs to the same questions. Treat permutations of each question as paired observations.

## Attribution and verification

The cleaned and segmented English texts come from [Wikipedia contributors](https://en.wikipedia.org/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See `url` and `revision_id` in `articles.jsonl` for each source and `source_url` in the review sheet. To trace a passage, match its `article_id` to an article and append its `revision_id` to `https://en.wikipedia.org/w/index.php?oldid=`. Keep this attribution when sharing the dataset.

The animal QA protocol is an exploratory adaptation of [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172). Update the [AI verification log](docs/verification_log.md) as the project progresses.
