# %% [markdown]
# # Lost in the Middle + cite-first: experiment code (Group 17)
#
# **Question.** Does a small open model answer worse when the document with the answer is in the
# middle of the context (Liu et al., TACL 2024)? Does asking it to name the source document
# first make the middle drop smaller? Is the drop caused by position alone, or by distractors
# that look like the answer?
#
# **What this file does** (the same code runs as a script on the Slurm cluster and as a Kaggle notebook)
# 1. Loads the original paper's data (NaturalQuestions-Open, 10/20/30 documents per question).
# 2. Checks the data (same questions in every file, gold document at the stated position).
# 3. Builds prompts: gold positions x 3 prompt conditions, plus closed-book and oracle baselines.
#    Distractors are the paper's retrieved passages (sorted by relevance), the same passages
#    in a shuffled order, or random unrelated passages.
# 4. Runs the model (vLLM, or Hugging Face transformers as a fallback) and saves every output.
# 5. Scores the outputs, computes paired bootstrap CIs, applies the pre-registered decision rules.
# 6. Draws the main figure and exports a sample for manual checking.
#
# **Settings** come from environment variables (`LIM_...`, set in the Slurm job), or from the
# defaults in cell 1 (edit the second value of each line on Kaggle).
# - Cluster (A30 / 3090 / A40): `LIM_DTYPE=bfloat16`. Compute nodes may have no internet:
#   download the model and clone the repository on the login node first, then `HF_HUB_OFFLINE=1`.
# - Kaggle: Accelerator = GPU T4 x2, Internet = On, keep `float16` (T4 has no bfloat16; P100 does not work).
# - Colab: Runtime -> Change runtime type -> T4 GPU; mount Google Drive so the results survive a disconnect.
# - `LIM_RUN_INFERENCE=False`: no model, only analyse result files (no GPU needed).
# - `LIM_BACKEND=mock`: **fake** outputs to test the pipeline. Never report mock results.

# %%
# ===== 1. CONFIG =====
import os
E = os.environ.get

MODEL_ID = E("LIM_MODEL", "Qwen/Qwen3-4B")          # "Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B", "Qwen/Qwen3-14B"
BACKEND = E("LIM_BACKEND", "vllm")                   # "vllm" | "hf" (slower fallback) | "mock" (fake, test only)
TENSOR_PARALLEL = int(E("LIM_TP", "1"))              # vLLM: number of GPUs for one model
RUN_INFERENCE = E("LIM_RUN_INFERENCE", "True") == "True"

PILOT = E("LIM_PILOT", "True") == "True"             # True: 20 pilot questions, never part of the main sample
PILOT_N = 20
N_QUESTIONS = E("LIM_N", "1000")                     # pre-registered: "all" (2,635) for the primary run, 1000 otherwise
SAMPLE_SEED = 2026                                   # identical for every run
Q_START = int(E("LIM_QSTART", "0"))
Q_END = int(E("LIM_QEND")) if E("LIM_QEND") else None

NUM_DOCS = int(E("LIM_NDOCS", "20"))                 # 10, 20 or 30 documents in the context
DISTRACTORS = E("LIM_DISTRACTORS", "retrieved")      # "retrieved" (the paper's, sorted by relevance) | "shuffled" (same passages, random order) | "random" (unrelated)
CONDITIONS = E("LIM_CONDITIONS", "direct,cite_first,answer_first").split(",")
RUN_BASELINES = E("LIM_BASELINES", "True") == "True"  # closed-book (no documents) and oracle (gold document only)
POSITIONS_BY_N = {10: [0, 4, 9], 20: [0, 4, 9, 14, 19], 30: [0, 4, 9, 14, 19, 24, 29]}
POSITIONS = POSITIONS_BY_N[NUM_DOCS]                 # 0-based index of the gold document (the paper's files)

# Number experiment: "10,20" exchanges the NUMBERS printed on the 10th and 20th documents; the documents do not move.
# Only these two gold positions are run, without baselines. Use a separate LIM_WORK; analysis: analyze_labels.py
LABEL_SWAP = [int(x) for x in E("LIM_SWAP_LABELS", "").split(",") if x]
RUN_POSITIONS = [x - 1 for x in LABEL_SWAP] or POSITIONS
assert not LABEL_SWAP or (len(set(LABEL_SWAP)) == 2 and set(RUN_POSITIONS) <= set(POSITIONS))
if LABEL_SWAP:
    RUN_BASELINES = False

def label(i):
    """Number printed on the document at 0-based index i."""
    return LABEL_SWAP[1 - LABEL_SWAP.index(i + 1)] if i + 1 in LABEL_SWAP else i + 1

MAX_NEW_TOKENS = int(E("LIM_MAX_NEW", "100"))        # 100 = the paper's scripts (round 1); 300 in round 2. Use a new LIM_WORK when you change it
DTYPE = E("LIM_DTYPE", "float16")                    # "bfloat16" on A30/3090/A40; "float16" on Kaggle T4
MAX_MODEL_LEN = 8192                                 # prompts: about 3k tokens (20 docs), 4.5k (30 docs)
ENFORCE_EAGER = E("LIM_EAGER", "False") == "True"    # True if vLLM crashes while capturing CUDA graphs
HF_BATCH_SIZE = 4
CHUNK_SIZE = 1000                                    # outputs are written to disk after each chunk

SESOI = 0.05                                         # smallest effect we care about: 5 accuracy points
N_BOOT = 10_000
EXTRA_RESULT_DIRS = [d for d in E("LIM_EXTRA_DIRS", "").split(",") if d]

ON_KAGGLE = os.path.exists("/kaggle/working")
ON_COLAB = os.path.exists("/content") and not ON_KAGGLE
if ON_KAGGLE:
    WORK = "/kaggle/working"                       # saved with the notebook version
elif ON_COLAB:                                     # Colab: mount Google Drive first, or results are lost on disconnect
    WORK = E("LIM_WORK", "/content/drive/MyDrive/lim_work" if os.path.exists("/content/drive/MyDrive") else "/content/lim_work")
else:
    WORK = E("LIM_WORK", os.path.abspath("lim_work"))
REPO_DIR = E("LIM_REPO_DIR", "/tmp/lost-in-the-middle")
RESULTS_DIR = os.path.join(WORK, "results")
FIG_DIR = os.path.join(WORK, "figures")
REVIEW_DIR = os.path.join(WORK, "manual_review")
for d in (RESULTS_DIR, FIG_DIR, REVIEW_DIR):
    os.makedirs(d, exist_ok=True)

MODE = "pilot" if PILOT else "main"
MOCK_TAG = "__MOCK" if BACKEND == "mock" else ""
SETTING = f"{NUM_DOCS}docs-{DISTRACTORS}" + (f"-swap{LABEL_SWAP[0]}-{LABEL_SWAP[1]}" if LABEL_SWAP else "")
RUN_NAME = f"{MODEL_ID.split('/')[-1]}__{SETTING}__{MODE}{MOCK_TAG}"
OUT_PATH = os.path.join(RESULTS_DIR, RUN_NAME + ".jsonl")
print("run:", RUN_NAME, "| backend:", BACKEND, "| dtype:", DTYPE, "| inference:", RUN_INFERENCE)

# %%
# ===== 2. INSTALL AND DOWNLOAD =====
import subprocess, sys

if not os.path.exists(REPO_DIR):   # on the cluster: clone on the login node instead
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/nelson-liu/lost-in-the-middle", REPO_DIR], check=True)
sys.path.insert(0, os.path.join(REPO_DIR, "src"))

if RUN_INFERENCE and BACKEND == "vllm":           # Kaggle / Colab: installs vLLM (a few minutes); cluster: already installed
    try:
        import vllm  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], check=True)
        print("vLLM installed. If the next cells fail to import it, restart the session and run all cells again.")
if RUN_INFERENCE and BACKEND in ("vllm", "hf"):
    import transformers
    from packaging.version import Version
    assert Version(transformers.__version__) >= Version("4.51"), "Qwen3 needs transformers >= 4.51"

# Reused from the original repository: the paper's metric and prompt code
from lost_in_the_middle.metrics import best_subspan_em, normalize_answer
from lost_in_the_middle.prompting import Document, get_qa_prompt, get_closedbook_qa_prompt
print("repo ready")

# %%
# ===== 3. LOAD AND CHECK THE DATA =====
import gzip, json, random
from collections import Counter

def load_jsonl_gz(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]

DATA_DIR = os.path.join(REPO_DIR, "qa_data")
data = {g: load_jsonl_gz(f"{DATA_DIR}/{NUM_DOCS}_total_documents/nq-open-{NUM_DOCS}_total_documents_gold_at_{g}.jsonl.gz")
        for g in POSITIONS}
oracle = load_jsonl_gz(f"{DATA_DIR}/nq-open-oracle.jsonl.gz")

ref = data[POSITIONS[0]]
N_ALL = len(ref)
questions = [d["question"] for d in ref]
for g in POSITIONS:
    assert len(data[g]) == N_ALL, f"file gold_at_{g} has {len(data[g])} questions"
    assert [d["question"] for d in data[g]] == questions, f"gold_at_{g}: different questions or order"
    assert [d["answers"] for d in data[g]] == [d["answers"] for d in ref], f"gold_at_{g}: different answers"
    for d in data[g]:
        assert len(d["ctxs"]) == NUM_DOCS
        assert [i for i, c in enumerate(d["ctxs"]) if c["isgold"]] == [g], "gold document not at stated index"
assert [o["question"] for o in oracle] == questions and all(len(o["ctxs"]) == 1 for o in oracle)

# The distractors must be the same documents, in the same order, in every file:
# then only the gold document's position changes between conditions.
for i in range(N_ALL):
    seqs = [[c["id"] for c in data[g][i]["ctxs"] if not c["isgold"]] for g in POSITIONS]
    assert all(s == seqs[0] for s in seqs), f"question {i}: distractors differ between files"

# Gold answers that normalize to an empty string (e.g. "*") would match ANY text under the paper's
# substring metric. Found while building random distractors; we drop them (1 question loses 1 of its 3 answers).
GOLDS = [[a for a in d["answers"] if normalize_answer(a)] for d in ref]
n_dropped = sum(len(d["answers"]) - len(g) for d, g in zip(ref, GOLDS))
assert all(GOLDS), "a question has no usable gold answer"
print(f"gold answers that normalize to empty and are dropped: {n_dropped}")

def token_subspan(text, golds):
    """Stricter than the paper's metric: the normalized answer must appear as whole tokens
    (the paper's character substring counts "14" inside "2014" and "s" inside almost anything)."""
    tt = normalize_answer(text).split()
    for g in golds:
        gt = normalize_answer(g).split()
        if gt and any(tt[i:i + len(gt)] == gt for i in range(len(tt) - len(gt) + 1)):
            return 1.0
    return 0.0

def has_answer(c, answers, use_title=True):
    return best_subspan_em((c["title"] + " " + c["text"]) if use_title else c["text"], answers)

flag_text = [any(has_answer(c, GOLDS[q], False) for c in d["ctxs"] if not c["isgold"]) for q, d in enumerate(ref)]
flag_title = [any(has_answer(c, GOLDS[q], True) for c in d["ctxs"] if not c["isgold"]) for q, d in enumerate(ref)]
print(f"{N_ALL} questions x {len(POSITIONS)} files: same questions, answers, gold index, distractors: OK")
print("distractors with hasanswer=True:", sum(c["hasanswer"] for d in ref for c in d["ctxs"] if not c["isgold"]))
print(f"answer string in a retrieved distractor's text: {sum(flag_text)} ({sum(flag_text)/N_ALL:.1%}); "
      f"in title or text: {sum(flag_title)} ({sum(flag_title)/N_ALL:.1%})")

gold_doc = [next(c for c in d["ctxs"] if c["isgold"]) for d in ref]

# Random distractors (extension): unrelated passages taken from OTHER questions' retrieved distractors.
# Same random set for every position of a question (paired); none may contain an answer string.
random_distractors = {}
if DISTRACTORS == "random":
    pool = [(q, c) for q, d in enumerate(ref) for c in d["ctxs"] if not c["isgold"]]
    for q in range(N_ALL):
        rng = random.Random(SAMPLE_SEED * 100_003 + q)
        chosen, seen, tries = [], set(), 0
        while len(chosen) < NUM_DOCS - 1:
            tries += 1
            assert tries < 100_000, f"question {q}: cannot find clean random distractors"
            src, c = pool[rng.randrange(len(pool))]
            if (src == q or c["id"] in seen or c["title"] == gold_doc[q]["title"]
                    or token_subspan(c["title"] + " " + c["text"], GOLDS[q])):
                continue
            chosen.append(c)
            seen.add(c["id"])
        random_distractors[q] = chosen
    print("random distractors built: none from the same question, none containing an answer (whole tokens)")
elif DISTRACTORS == "shuffled":
    # Round 2: the SAME retrieved passages, but not sorted by relevance. One fixed order per question,
    # identical for every position, prompt and model, so again only the gold document moves.
    for q, d in enumerate(ref):
        docs_q = [c for c in d["ctxs"] if not c["isgold"]]
        random.Random(SAMPLE_SEED * 200_003 + q).shuffle(docs_q)
        random_distractors[q] = docs_q
        assert sorted(c["id"] for c in docs_q) == sorted(c["id"] for c in d["ctxs"] if not c["isgold"])
    print("shuffled distractors: same passages as retrieved, new fixed order per question")
elif DISTRACTORS != "retrieved":
    raise ValueError(DISTRACTORS)

def ctxs_for(qid, g):
    if DISTRACTORS == "retrieved":
        return data[g][qid]["ctxs"]
    r = random_distractors[qid]
    return r[:g] + [gold_doc[qid]] + r[g:]

# Fixed sample. Pilot questions come from the END of the permutation, so they never enter the main sample.
perm = list(range(N_ALL))
random.Random(SAMPLE_SEED).shuffle(perm)
n_main = N_ALL - PILOT_N if N_QUESTIONS == "all" else int(N_QUESTIONS)
assert n_main <= N_ALL - PILOT_N
MAIN_QIDS = perm[:n_main]          # the first 1000 are the same in every run, so runs can be compared
PILOT_QIDS = perm[N_ALL - PILOT_N:]
assert not set(MAIN_QIDS) & set(PILOT_QIDS)
QIDS = (PILOT_QIDS if PILOT else MAIN_QIDS)[Q_START:Q_END]
print(f"{MODE}: {len(QIDS)} questions in this run; first ids: {QIDS[:5]}")

# %%
# ===== 4. PROMPTS =====
BASE = ("Write a high-quality answer for the given question using only the provided search results "
        "(some of which might be irrelevant).")
FORMAT = {
    "direct": "Answer:",
    "cite_first": ("First write the number of the document that contains the answer, then write the answer. "
                   "Use exactly this format:\nDocument: [number]\nAnswer: <answer>"),
    "answer_first": ("First write the answer, then write the number of the document that contains the answer. "
                     "Use exactly this format:\nAnswer: <answer>\nDocument: [number]"),
    # The fix we test (not in the default runs; analysis: analyze_top3.py): do not commit to one document at once
    "cite_top3": ("First write the numbers of the three documents that are most likely to contain the answer, "
                  "the most likely first, then write the answer. "
                  "Use exactly this format:\nDocuments: [number], [number], [number]\nAnswer: <answer>"),
}
CITE_CONDS = ("cite_first", "answer_first", "cite_top3")

def format_docs(ctxs):
    return "\n".join(f"Document [{label(i)}](Title: {c['title']}) {c['text']}" for i, c in enumerate(ctxs))

def build_prompt(cond, qid, gold_index=None):
    """Everything except the last instruction is identical across conditions."""
    if cond == "closedbook":
        return get_closedbook_qa_prompt(questions[qid])
    ctxs = oracle[qid]["ctxs"] if cond == "oracle" else ctxs_for(qid, gold_index)
    fmt = FORMAT["direct" if cond == "oracle" else cond]
    return f"{BASE}\n\n{format_docs(ctxs)}\n\nQuestion: {questions[qid]}\n{fmt}"

# Check 1: our "direct" and "oracle" prompts are exactly the paper's prompts.
for qid in QIDS[:20]:
    for g in ([] if LABEL_SWAP else POSITIONS):
        docs = [Document.from_dict(c) for c in ctxs_for(qid, g)]
        assert build_prompt("direct", qid, g) == get_qa_prompt(questions[qid], docs, False, False)
    odocs = [Document.from_dict(c) for c in oracle[qid]["ctxs"]]
    assert build_prompt("oracle", qid) == get_qa_prompt(questions[qid], odocs, False, False)
# Check 2: the conditions differ only after "Question: ...".
q0 = QIDS[0]
mid = RUN_POSITIONS[len(RUN_POSITIONS) // 2]
heads = {c: build_prompt(c, q0, mid).rsplit("\nQuestion: ", 1)[0] for c in CONDITIONS}
assert len(set(heads.values())) == 1
# Check 3: the gold document is printed as "Document [k]" with k = gold index + 1 (or the exchanged number), once.
for g in RUN_POSITIONS:
    gd = gold_doc[q0]
    p = build_prompt("direct", q0, g)
    assert f"Document [{label(g)}](Title: {gd['title']}) {gd['text']}" in p and p.count(gd["text"]) == 1

jobs = []
for qid in QIDS:                       # grouped by question: lets vLLM reuse the shared prefix
    for g in RUN_POSITIONS:
        for cond in CONDITIONS:
            jobs.append({"key": f"{qid}|{g}|{cond}", "qid": qid, "gold_index": g, "cond": cond})
    if RUN_BASELINES:
        for cond in ("closedbook", "oracle"):
            jobs.append({"key": f"{qid}|-1|{cond}", "qid": qid, "gold_index": None, "cond": cond})
for j in jobs:
    j["prompt"] = build_prompt(j["cond"], j["qid"], j["gold_index"])
print(len(jobs), "prompts:", dict(Counter(j["cond"] for j in jobs)))
print("=" * 30, f"cite_first prompt, gold at document {mid + 1} (shortened)", "=" * 30)
p = build_prompt("cite_first", q0, mid)
print(p[:500], "\n[...]\n", p[-700:])

# %%
# ===== 5. MODEL AND CHAT TEMPLATE =====
import hashlib, time, platform

tokenizer = None
if RUN_INFERENCE and BACKEND in ("vllm", "hf"):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def to_chat_text(prompt):
    if tokenizer is None:
        return prompt
    # enable_thinking=False turns off Qwen3's thinking mode; other templates ignore it
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)

for j in jobs:
    j["chat_text"] = to_chat_text(j["prompt"])
    j["n_prompt_tokens"] = (len(tokenizer(j["chat_text"], add_special_tokens=False).input_ids)
                            if tokenizer is not None else round(len(j["prompt"].split()) * 1.33))
lens = [j["n_prompt_tokens"] for j in jobs if j["cond"] == CONDITIONS[0]]
print(f"prompt tokens ({CONDITIONS[0]}): mean {sum(lens)/len(lens):.0f}, max {max(lens)}"
      + ("" if tokenizer else "  [approximate: no tokenizer loaded]"))
assert max(j["n_prompt_tokens"] for j in jobs) + MAX_NEW_TOKENS <= MAX_MODEL_LEN

def make_generator():
    if BACKEND == "vllm":
        from vllm import LLM, SamplingParams
        llm = LLM(model=MODEL_ID, dtype=DTYPE, tensor_parallel_size=TENSOR_PARALLEL,
                  max_model_len=MAX_MODEL_LEN, enable_prefix_caching=True,
                  gpu_memory_utilization=0.90, enforce_eager=ENFORCE_EAGER, seed=0)
        sp = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
        def gen(batch):
            outs = llm.generate([j["chat_text"] for j in batch], sp, use_tqdm=True)
            gen.truncated = [o.outputs[0].finish_reason == "length" for o in outs]
            return [o.outputs[0].text for o in outs]
        return gen
    if BACKEND == "hf":
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=getattr(torch, DTYPE), device_map="auto")
        model.eval()
        tokenizer.padding_side = "left"
        def gen(batch):
            order = sorted(range(len(batch)), key=lambda i: batch[i]["n_prompt_tokens"])
            out = [None] * len(batch)
            eos = model.generation_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            gen.truncated = [None] * len(batch)
            for s in range(0, len(order), HF_BATCH_SIZE):
                idx = order[s:s + HF_BATCH_SIZE]
                enc = tokenizer([batch[i]["chat_text"] for i in idx], return_tensors="pt",
                                padding=True, add_special_tokens=False).to(model.device)
                with torch.no_grad():
                    gen_ids = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                             temperature=None, top_p=None, top_k=None,
                                             pad_token_id=tokenizer.pad_token_id)
                for i, row in zip(idx, gen_ids[:, enc["input_ids"].shape[1]:]):
                    out[i] = tokenizer.decode(row, skip_special_tokens=True)
                    gen.truncated[i] = not (eos & set(row.tolist()))
            return out
        return gen
    if BACKEND == "mock":
        # FAKE outputs with a built-in U shape (flatter for random distractors), only to test the code.
        def u(key, salt):
            return int(hashlib.md5((key + salt + SETTING).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        def p_correct(j):
            r = j["gold_index"] / (NUM_DOCS - 1)
            depth = 0.16 if DISTRACTORS == "retrieved" else 0.05
            base = 0.62 + depth * (2 * r - 1) ** 2 + 0.03 * r
            return base + (0.4 * (0.72 - base) if j["cond"] == "cite_first" else 0)
        def gen(batch):
            res = []
            for j in batch:
                gold = GOLDS[j["qid"]][0]
                pc = {"closedbook": .35, "oracle": .85}.get(j["cond"]) or p_correct(j)
                ok = u(j["key"], "a") < pc
                ans = gold if ok else "unknown"
                if j["cond"] == "cite_top3":
                    g3 = j["gold_index"] + 1 if ok else (j["gold_index"] + 1) % NUM_DOCS + 1
                    res.append(f"Documents: [{g3 % NUM_DOCS + 1}], [{g3}], [{(g3 + 1) % NUM_DOCS + 1}]\nAnswer: {ans}")
                elif j["cond"] in CITE_CONDS:
                    cited = j["gold_index"] + 1 if (ok or u(j["key"], "b") < .3) else int(u(j["key"], "c") * NUM_DOCS) + 1
                    res.append(f"Document: [{cited}]\nAnswer: {ans}" if j["cond"] == "cite_first"
                               else f"Answer: {ans}\nDocument: [{cited}]")
                else:
                    res.append(ans)
            gen.truncated = [False] * len(batch)
            return res
        return gen
    raise ValueError(BACKEND)

# %%
# ===== 6. RUN (resumes from the results file) =====
import datetime

done = set()
if os.path.exists(OUT_PATH):
    with open(OUT_PATH) as f:
        old = [json.loads(line) for line in f]
    done = {r["key"] for r in old}
    if RUN_INFERENCE:   # never mix two output limits in one file (round 1 files have no such field: 100)
        assert {r.get("max_new_tokens", 100) for r in old} <= {MAX_NEW_TOKENS}, "other token limit in this file: use a new LIM_WORK"
todo = [j for j in jobs if j["key"] not in done] if RUN_INFERENCE else []
print(f"{len(done)} already done, {len(todo)} to run")

if todo:
    generate = make_generator()   # load the model before anything else touches the GPU
    meta = {"model_id": MODEL_ID, "backend": BACKEND, "dtype": DTYPE, "temperature": 0.0,
            "max_new_tokens": MAX_NEW_TOKENS, "sample_seed": SAMPLE_SEED, "mode": MODE, "setting": SETTING,
            "n_questions": len(QIDS), "q_slice": [Q_START, Q_END], "python": platform.python_version(),
            "host": platform.node(), "slurm_job": E("SLURM_JOB_ID"),
            "started": datetime.datetime.now().isoformat(timespec="seconds")}
    try:
        import torch, transformers
        meta.update(torch=torch.__version__, transformers=transformers.__version__,
                    gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
        if BACKEND == "vllm":
            import vllm
            meta["vllm"] = vllm.__version__
        from huggingface_hub import snapshot_download
        meta["model_revision"] = os.path.basename(snapshot_download(MODEL_ID, local_files_only=True))
    except Exception as e:  # mock mode, or model not in the local cache
        meta["note"] = f"version info incomplete: {e!r}"
    # one meta file per session, so a resumed run keeps the record of every environment it used
    with open(os.path.join(RESULTS_DIR, f"{RUN_NAME}__meta_{datetime.datetime.now():%Y%m%d-%H%M%S}.json"), "w") as f:
        json.dump(meta, f, indent=2)

    t0 = time.time()
    for s in range(0, len(todo), CHUNK_SIZE):
        chunk = todo[s:s + CHUNK_SIZE]
        outs = generate(chunk)
        with open(OUT_PATH, "a") as f:
            for j, o, cut in zip(chunk, outs, generate.truncated):
                f.write(json.dumps({
                    "key": j["key"], "qid": j["qid"], "gold_index": j["gold_index"], "cond": j["cond"],
                    "model": MODEL_ID, "num_docs": NUM_DOCS, "distractors": DISTRACTORS, "backend": BACKEND,
                    "n_prompt_tokens": j["n_prompt_tokens"],
                    "prompt_sha1": hashlib.sha1(j["prompt"].encode()).hexdigest(),
                    "max_new_tokens": MAX_NEW_TOKENS, "truncated": cut,
                    **({"gold_label": label(j["gold_index"])} if LABEL_SWAP else {}),
                    "output": o, "time": datetime.datetime.now().isoformat(timespec="seconds"),
                }) + "\n")
        n = s + len(chunk)
        el = time.time() - t0
        print(f"{n}/{len(todo)} done, {el/60:.1f} min, ETA {(len(todo)-n)*el/n/60:.1f} min", flush=True)
    print("finished:", OUT_PATH)

# %%
# ===== 7. PARSE AND SCORE =====
import re

THINK = re.compile(r"<think>.*?</think>", re.S)
ANS_LINE = re.compile(r"^\W*answer\W*:\s*(.*)$", re.I)
DOC_LINE = re.compile(r"^\W*document\W*:?\s*\[?\s*(\d+)", re.I)
DOC_ANY = re.compile(r"document\s*:?\s*\[?\s*(\d+)\s*\]?", re.I)
# a citation field at the end of a line ("Paris. Document: [5]", "Paris (Document [5])", "... Document: [1], [2], [3], [17]"):
# not part of the answer; the whole trailing list is removed. Citation credit: the first cited number counts.
# Policy: a free-prose declaration without the word "document" right before the number ("The document that contains
# the answer is [5].") is NOT parsed as a citation and stays in the answer text.
INLINE_DOC = re.compile(r"\s*\(?\s*\**\s*documents?\s*\**\s*:?\s*\**\s*\[?\s*\d+\s*\]?(?:\s*(?:,|;|&|and)?\s*\[?\s*\d+\s*\]?)*"
                        r"\s*\**\s*\)?\s*\.?\s*$", re.I)

TOP3_LINE = re.compile(r"^\W*documents?\W*:?\s*(\W*\d.*)$", re.I)

def parse(output, cond):
    text = THINK.sub("", output).strip()
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if cond not in CITE_CONDS:
        # the paper's rule: only the first line counts
        first = lines[0] if lines else ""
        m = ANS_LINE.match(first)
        if m:
            first = m.group(1).strip().strip("*").strip()
            if not first and len(lines) > 1:      # "**Answer:**" alone on its line: the answer is on the next one
                first = lines[1]
        return {"answer": first, "cited": None, "format_ok": bool(lines)}
    if cond == "cite_top3":     # same rules as cite_first, but the document line holds up to three numbers
        doc = next((i for i, l in enumerate(lines) if TOP3_LINE.match(l)), None)
        nums = [int(x) for x in re.findall(r"\d+", TOP3_LINE.match(lines[doc]).group(1))][:3] if doc is not None else []
        a = parse("\n".join(l for i, l in enumerate(lines) if i != doc), "cite_first")["answer"]
        ok = len(set(nums)) == 3 and any(ANS_LINE.match(l) for l in lines)
        return {"answer": a, "cited": nums[0] if nums else None, "cited_all": nums, "format_ok": ok}
    answer, cited = None, None
    for i, l in enumerate(lines):
        m = ANS_LINE.match(l)
        if m and answer is None:
            answer = INLINE_DOC.sub("", m.group(1)).strip().strip("*").strip()
            if not answer and i + 1 < len(lines) and not DOC_LINE.match(lines[i + 1]):
                answer = INLINE_DOC.sub("", lines[i + 1]).strip()
        d = DOC_LINE.match(l)
        if d and cited is None:
            cited = int(d.group(1))
    format_ok = answer is not None and cited is not None
    if cited is None:
        d = DOC_ANY.search(text)
        cited = int(d.group(1)) if d else None
    if answer is None:  # pre-registered fallback: first line that is not a "Document:" line
        rest = [l for l in lines if not DOC_LINE.match(l)]
        answer = INLINE_DOC.sub("", rest[0]).strip() if rest else ""
    return {"answer": answer, "cited": cited, "format_ok": format_ok}

def score(output, cond, golds, gold_index):
    p = parse(output, cond)
    clean = THINK.sub("", output).strip()
    r = {
        "correct": best_subspan_em(p["answer"], golds),          # main metric (paper rule, on the answer field)
        "exact": float(normalize_answer(p["answer"]) in {normalize_answer(g) for g in golds}),
        "token": token_subspan(p["answer"], golds),             # whole-token match, stricter than "correct"
        "any_line": best_subspan_em(clean, golds),               # whole output: shows inflation
        "answer_words": len(p["answer"].split()),
        "format_ok": p["format_ok"], "cited": p["cited"], "cite_correct": None,
    }
    if cond in CITE_CONDS:
        r["cite_correct"] = float(p["cited"] == gold_index + 1)      # for cite_top3: the FIRST number is right
    if cond == "cite_top3":
        r["cited_all"] = p["cited_all"]
        r["in_top3"] = float(gold_index + 1 in p["cited_all"])
    return r

# Unit tests written by hand: (output, condition, gold answers, gold index) -> expected
G = ["Paris"]
tests = [
    ("Paris", "direct", G, 4, dict(correct=1, exact=1)),
    ("The capital is Paris, France.", "direct", G, 4, dict(correct=1, exact=0)),
    ("London\nParis is wrong", "direct", G, 4, dict(correct=0, any_line=1)),      # only the first line counts
    ("Answer: Paris", "direct", G, 4, dict(correct=1, exact=1)),
    ("**Answer:**  \nThe capital is Paris.", "direct", G, 4, dict(correct=1)),     # answer on the next line
    ("**Answer:**  \nLondon\n\nParis is wrong", "direct", G, 4, dict(correct=0)),
    ("Document: [5]\nAnswer: Paris", "cite_first", G, 4, dict(correct=1, cited=5, cite_correct=1, format_ok=True)),
    ("Document [12]\nAnswer: Paris", "cite_first", G, 4, dict(cited=12, cite_correct=0, format_ok=True)),
    ("**Document:** [5]\n**Answer:** Paris", "cite_first", G, 4, dict(correct=1, cited=5, format_ok=True)),
    ("Document: 5\nAnswer:\nParis", "cite_first", G, 4, dict(correct=1, cited=5, format_ok=True)),
    ("Answer: Paris\nDocument: [5]", "answer_first", G, 4, dict(correct=1, cited=5, cite_correct=1)),
    ("Document: [5]\nAnswer: London", "cite_first", G, 4, dict(correct=0, cite_correct=1)),
    ("The answer is in Document [5]: Paris.", "cite_first", G, 4, dict(correct=1, cited=5, format_ok=False)),
    ("I don't know.", "cite_first", G, 4, dict(correct=0, cited=None, format_ok=False, cite_correct=0)),
    ("<think>\n\n</think>\n\nDocument: [5]\nAnswer: Paris", "cite_first", G, 4, dict(correct=1, cited=5)),
    ("Answer: the Eiffel Tower", "direct", ["Eiffel Tower"], 0, dict(correct=1, exact=1)),   # articles removed
    ("It was in 2014.", "direct", ["14"], 0, dict(correct=1, token=0)),      # the paper's substring leniency
    ("**Answer:** Paris\n**Document:** [5]", "answer_first", G, 4, dict(correct=1, exact=1, cited=5)),
    ("Document: [5]\nAnswer: Paris\nDocument [1] also mentions Lyon", "cite_first", G, 4, dict(cited=5, cite_correct=1)),
    ("Documents: [2], [5], [9]\nAnswer: Paris", "cite_top3", G, 4, dict(correct=1, cited=2, cite_correct=0, in_top3=1, format_ok=True)),
    ("**Documents:** [5], [2], [9]\n**Answer:**\nParis", "cite_top3", G, 4, dict(correct=1, cite_correct=1, in_top3=1, format_ok=True)),
    ("Documents: [1], [2], [3], [5]\nAnswer: London", "cite_top3", G, 4, dict(correct=0, in_top3=0)),       # only three count
    ("Documents: [15], [2], [2]\nAnswer: Paris", "cite_top3", G, 4, dict(correct=1, in_top3=0, format_ok=False)),
    ("Documents: [5]\nParis", "cite_top3", G, 4, dict(correct=1, in_top3=1, format_ok=False)),
    # inline citation at the end of the Answer line: parsed as the citation, removed from the answer
    ("Answer: Paris. Document: [5]", "answer_first", G, 4, dict(correct=1, exact=1, cited=5, cite_correct=1, format_ok=False)),
    ("Answer: Paris (Document [5])", "answer_first", G, 4, dict(correct=1, exact=1, cited=5, cite_correct=1)),
    ("Answer: London. Document: [12]", "answer_first", G, 4, dict(correct=0, cited=12, cite_correct=0)),
    ("Answer: Document 1 says Paris", "cite_first", G, 4, dict(correct=1, cited=1)),   # not at the end: kept
    # non-ASCII symbol kept by normalize_answer (qid 1946)
    ("Document: 1\nAnswer: \u20b9 39.97 lakh", "cite_first", ["\u20b9 39.97 lakh"], 0, dict(correct=1, exact=1, cited=1, cite_correct=1, any_line=1)),
]
for out, cond, golds, gi, exp in tests:
    got = score(out, cond, golds, gi)
    for k, v in exp.items():
        assert got[k] == v, f"{out!r} [{cond}] {k}: expected {v}, got {got[k]}"
print(f"{len(tests)} parser/scorer tests passed")
if E("LIM_ANALYZE", "True") == "False":   # GPU jobs on the cluster stop here; analysis runs once at the end
    raise SystemExit(0)
assert not LABEL_SWAP, "number experiment: analyse it with analyze_labels.py"

# %%
# ===== 8. ANALYSIS (all result files of this mode, grouped by setting) =====
import glob
import numpy as np
import pandas as pd

def load_results(dirs, mode, mock):
    rows = []
    for d in dirs:
        for path in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            name = os.path.basename(path)
            if f"__{mode}" not in name or (("__MOCK" in name) != mock):
                continue
            with open(path) as f:
                rows += [json.loads(line) for line in f]
    df = pd.DataFrame(rows)
    df["setting"] = df["model"].str.split("/").str[-1] + " | " + df["num_docs"].astype(str) + " docs, " + df["distractors"]
    df = df.drop_duplicates(["setting", "key"], keep="last").reset_index(drop=True)
    sc = [score(r.output, r.cond, GOLDS[r.qid], r.gold_index if r.gold_index is not None else -9)
          for r in df.itertuples()]
    df = pd.concat([df, pd.DataFrame(sc)], axis=1)
    df["pos"] = (df["gold_index"] + 1).astype("Int64")   # document number; <NA> for baselines
    df["cell"] = [c if pd.isna(p_) else f"{c}@{int(p_)}" for c, p_ in zip(df["cond"], df["pos"])]
    return df

df = load_results([RESULTS_DIR] + EXTRA_RESULT_DIRS, MODE, BACKEND == "mock")
print(df.groupby(["setting", "cond"]).size().unstack(fill_value=0))

ALL_CONDS = ["direct", "cite_first", "answer_first", "cite_top3"]
def setting_info(dm):
    n = int(dm["num_docs"].iloc[0])
    P = [g + 1 for g in POSITIONS_BY_N[n]]
    conds = [c for c in ALL_CONDS if c in set(dm["cond"])]
    return P, conds

def paired_matrix(dm, metric):
    """questions x cells, keeping only questions that have every cell (paired design)."""
    P, conds = setting_info(dm)
    wide = dm.pivot_table(index="qid", columns="cell", values=metric, aggfunc="first")
    need = [f"{c}@{p_}" for c in conds for p_ in P] + [b for b in ("closedbook", "oracle") if b in wide.columns]
    return wide[[c for c in need if c in wide.columns]].dropna()

def boot(wide, fn, n=N_BOOT, seed=0):
    """Paired bootstrap over questions: point estimate and 95% CI of fn(matrix)."""
    X = wide.to_numpy(dtype=float)
    cols = {c: i for i, c in enumerate(wide.columns)}
    est = fn(X, cols)
    rng = np.random.default_rng(seed)
    stats = np.array([fn(X[rng.integers(0, len(X), len(X))], cols) for _ in range(n)])
    return est, np.percentile(stats, 2.5), np.percentile(stats, 97.5)

acc = lambda cell: (lambda X, c: X[:, c[cell]].mean())
def gap(cond, P, suffix=""):
    a, m, b = P[0], P[len(P) // 2], P[-1]       # first, middle, last document
    return lambda X, c: X[:, c[f"{cond}@{m}{suffix}"]].mean() - (X[:, c[f"{cond}@{a}{suffix}"]].mean() + X[:, c[f"{cond}@{b}{suffix}"]].mean()) / 2
gap_diff = lambda f1, f2: (lambda X, c: f1(X, c) - f2(X, c))
r4 = lambda t: [round(float(x), 4) for x in t]

def decide(est, lo, hi, direction):
    """direction=-1: hypothesis says effect < 0; +1: effect > 0. Pre-registered, with SESOI."""
    if direction < 0:
        if hi < 0:
            return "SUPPORTED" + (f" (but smaller than {SESOI*100:.0f} points)" if lo > -SESOI else "")
        if lo > -SESOI:
            return f"REFUTED (any drop is smaller than {SESOI*100:.0f} points)"
    else:
        if lo > 0:
            return "SUPPORTED" + (f" (but smaller than {SESOI*100:.0f} points)" if hi < SESOI else "")
        if hi < SESOI:
            return f"REFUTED (any increase is smaller than {SESOI*100:.0f} points)"
    return "INCONCLUSIVE"

_flags = {NUM_DOCS: flag_title}
def clean_flags(n):
    """True where a retrieved distractor (title or text) contains an answer string, for n documents."""
    if n not in _flags:
        d0 = load_jsonl_gz(f"{DATA_DIR}/{n}_total_documents/nq-open-{n}_total_documents_gold_at_0.jsonl.gz")
        assert [d["question"] for d in d0] == questions
        _flags[n] = [any(has_answer(c, GOLDS[q]) for c in d["ctxs"] if not c["isgold"]) for q, d in enumerate(d0)]
    return _flags[n]

from scipy.stats import binomtest
summary = {}
for setting, dm in df.groupby("setting"):
    P, conds = setting_info(dm)
    wide = paired_matrix(dm, "correct")
    print(f"\n######## {setting}: {len(wide)} questions with all cells ########")
    tab = pd.DataFrame([(cell, *boot(wide, acc(cell))) for cell in wide.columns],
                       columns=["cell", "acc", "ci_lo", "ci_hi"]).set_index("cell")
    print(tab.round(3).to_string())
    res = {"n": len(wide), "P": P, "conds": conds, "acc": tab.round(4).to_dict("index")}
    g = {c: boot(wide, gap(c, P)) for c in conds}
    for c in conds:
        print(f"middle gap [{c}] = acc@{P[len(P)//2]} - mean(acc@{P[0]}, acc@{P[-1]}) = {g[c][0]:+.3f}  95% CI [{g[c][1]:+.3f}, {g[c][2]:+.3f}]")
    res["gap"] = {c: r4(g[c]) for c in conds}
    if "direct" in conds:
        res["H1"] = decide(*g["direct"], direction=-1)
        print("H1 (direct prompt has a middle drop):", res["H1"])
    if {"direct", "cite_first"} <= set(conds):
        h2 = boot(wide, gap_diff(gap("cite_first", P), gap("direct", P)))
        dec = decide(*h2, direction=+1)
        if not res["H1"].startswith("SUPPORTED"):
            dec += " [caution: H1 not supported, so there may be little middle drop to reduce]"
        print(f"H2 gap(cite_first) - gap(direct) = {h2[0]:+.3f}  CI [{h2[1]:+.3f}, {h2[2]:+.3f}] ->", dec)
        res["H2"] = r4(h2) + [dec]
    if {"direct", "answer_first"} <= set(conds):
        h3 = boot(wide, gap_diff(gap("answer_first", P), gap("direct", P)))
        print(f"Control gap(answer_first) - gap(direct) = {h3[0]:+.3f}  CI [{h3[1]:+.3f}, {h3[2]:+.3f}]")
        res["control"] = r4(h3)

    if {"direct", "cite_first", "cite_top3"} <= set(conds):     # H6: average accuracy over all positions
        mean_acc = lambda cond: (lambda X, c: np.mean([X[:, c[f"{cond}@{p_}"]].mean() for p_ in P]))
        print("average accuracy:", {c: round(float(mean_acc(c)(wide.to_numpy(float), {k: i for i, k in enumerate(wide.columns)})), 3) for c in conds})
        for c in ("cite_first", "direct"):
            h6 = boot(wide, gap_diff(mean_acc("cite_top3"), mean_acc(c)))
            print(f"H6 average(cite_top3) - average({c}) = {h6[0]:+.3f}  CI [{h6[1]:+.3f}, {h6[2]:+.3f}] ->", decide(*h6, direction=+1))
            res[f"H6_vs_{c}"] = r4(h6)

    # Robustness: other metrics and subsets (exploratory)
    rob = {}
    for metric in ("exact", "token", "any_line"):
        rob[metric] = {c: round(float(boot(paired_matrix(dm, metric), gap(c, P), n=2000)[0]), 4) for c in conds}
    if "closedbook" in wide.columns:
        cb_wrong = wide.index[wide["closedbook"] == 0]
        rob["closedbook_wrong_n"] = len(cb_wrong)
        if len(cb_wrong) >= 10:   # questions the model cannot answer from memory
            rob["closedbook_wrong_gap"] = {c: r4(boot(wide.loc[cb_wrong], gap(c, P), n=2000)) for c in conds}
    if dm["distractors"].iloc[0] in ("retrieved", "shuffled"):
        flags = clean_flags(int(dm["num_docs"].iloc[0]))
        clean = [q for q in wide.index if not flags[q]]   # no distractor contains an answer string
        rob["clean_n"] = len(clean)
        if len(clean) >= 10:
            rob["clean_gap"] = {c: r4(boot(wide.loc[clean], gap(c, P), n=2000)) for c in conds}
    print("robustness (exploratory):", json.dumps(rob, indent=1))
    res["robustness"] = rob

    if {"direct", "cite_first"} <= set(conds):   # exploratory per-position McNemar test
        mc = {}
        for p_ in P:
            a, b = wide[f"direct@{p_}"], wide[f"cite_first@{p_}"]
            n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
            mc[p_] = round(float(binomtest(n01, n01 + n10, 0.5).pvalue), 4) if n01 + n10 else 1.0
        print("McNemar exact p (cite_first vs direct, by position):", mc)
        res["mcnemar_p"] = mc

    cites = dm[dm.cond.isin(CITE_CONDS)]
    if len(cites):
        ct = cites.groupby(["cond", "pos"])[["cite_correct", "format_ok"]].mean().round(3)
        print("citation accuracy and format compliance by position:\n", ct.to_string())
        two = cites.groupby(["cond", "cite_correct", "correct"]).size().unstack(fill_value=0)
        print("2x2 (rows: cited the gold document (first)?, cols: answer correct?):\n", two.to_string())
        res["citation"] = {f"{k[0]}@{k[1]}": v for k, v in ct["cite_correct"].to_dict().items()}
    print("mean answer length (words):", dm.groupby("cond")["answer_words"].mean().round(2).to_dict())
    if "truncated" in dm and dm["truncated"].notna().any():
        cut = dm.assign(truncated=dm["truncated"].astype(float)).groupby("cell")["truncated"].mean().round(3)
        print("share of answers that reached the token limit:", cut.to_dict())
        res["truncated"] = cut.to_dict()
    summary[setting] = res

# Comparisons between settings of the same model on the SAME questions (secondary)
def compare(set_a, set_b, cond="direct"):
    wa, wb = paired_matrix(df[df.setting == set_a], "correct"), paired_matrix(df[df.setting == set_b], "correct")
    both = wa.add_suffix("|A").join(wb.add_suffix("|B"), how="inner")
    Pa, Pb = summary[set_a]["P"], summary[set_b]["P"]
    return len(both), boot(both, gap_diff(gap(cond, Pa, "|A"), gap(cond, Pb, "|B")))

summary["comparisons"] = {}
for s_rand in [s for s in summary if s != "comparisons" and s.endswith("random")]:
    s_ret = s_rand.replace("random", "retrieved")
    if s_ret in summary:
        n, est = compare(s_rand, s_ret)
        dec = decide(*est, direction=+1)
        print(f"\nH3 [{s_rand} vs retrieved] gap(direct, random) - gap(direct, retrieved) = {est[0]:+.3f} "
              f"CI [{est[1]:+.3f}, {est[2]:+.3f}] on {n} shared questions -> {dec}")
        summary["comparisons"][f"H3: {s_rand} vs {s_ret}"] = r4(est) + [n, dec]
# Round 2 (rule written before the round 2 runs). Primacy = accuracy with the gold document first - accuracy
# with it last. If the relevance order causes the primacy, shuffling must make it smaller (difference < 0).
def primacy(cond, P, suffix=""):
    return lambda X, c: X[:, c[f"{cond}@{P[0]}{suffix}"]].mean() - X[:, c[f"{cond}@{P[-1]}{suffix}"]].mean()
for s_shuf in [s for s in summary if s != "comparisons" and s.endswith("shuffled")]:
    s_ret = s_shuf.replace("shuffled", "retrieved")
    if s_ret not in summary:
        continue
    wa, wb = (paired_matrix(df[df.setting == s], "correct") for s in (s_shuf, s_ret))
    both = wa.add_suffix("|A").join(wb.add_suffix("|B"), how="inner")
    P = summary[s_ret]["P"]
    for cond in summary[s_shuf]["conds"]:
        for name, fn in (("primacy", primacy), ("middle gap", gap)):
            est = boot(both, gap_diff(fn(cond, P, "|A"), fn(cond, P, "|B")))
            main_test = cond == "direct" and name == "primacy"
            dec = decide(*est, direction=-1) if main_test else "secondary"
            print(f"\nH4 [{s_shuf} vs retrieved] {name}({cond}): shuffled - retrieved = {est[0]:+.3f} "
                  f"CI [{est[1]:+.3f}, {est[2]:+.3f}] on {len(both)} shared questions -> {dec}")
            summary["comparisons"][f"H4: {name} {cond}: {s_shuf} vs {s_ret}"] = r4(est) + [len(both), dec]
for s30 in [s for s in summary if s != "comparisons" and "| 30 docs" in s]:
    s20 = s30.replace("30 docs", "20 docs")
    if s20 in summary:
        n, est = compare(s30, s20)
        print(f"\nLength [{s30} vs 20 docs] gap(direct, 30) - gap(direct, 20) = {est[0]:+.3f} "
              f"CI [{est[1]:+.3f}, {est[2]:+.3f}] on {n} shared questions (descriptive)")
        summary["comparisons"][f"length: {s30} vs {s20}"] = r4(est) + [n]

with open(os.path.join(WORK, f"summary__{MODE}{MOCK_TAG}.json"), "w") as f:
    json.dump(summary, f, indent=1, default=str)

# %%
# ===== 9. MAIN FIGURE =====
import matplotlib.pyplot as plt

COLORS = {"direct": "#257de0", "cite_first": "#f47230", "answer_first": "#00b894", "cite_top3": "#8e44ad"}
LABELS = {"direct": "Direct (paper prompt)", "cite_first": "Cite first, then answer", "answer_first": "Answer, then cite", "cite_top3": "Cite top 3, then answer"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
# primary run first, then the other runs of the main model, then the other models
settings = sorted([s for s in summary if s != "comparisons"],
                  key=lambda s: (not s.startswith(MODEL_ID.split("/")[-1] + " |"), "random" in s, "| 20 docs" not in s, s))
if len({x.split(" |")[0] for x in settings}) * 2 == len(settings):      # each model has two settings: one row per model
    settings.sort(key=lambda x: (float(re.search(r"([\d.]+)B", x).group(1)), x))
    ncol = 2
else:
    ncol = min(3, len(settings))
nrow = -(-len(settings) // ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(5.4 * ncol, 3.9 * nrow), sharey=True, squeeze=False,
                         gridspec_kw={"wspace": 0.35, "hspace": 0.55})
for ax in axes.flat[len(settings):]:
    ax.set_visible(False)
for ax, setting in zip(axes.flat, settings):
    S = summary[setting]
    A, P, conds = S["acc"], S["P"], S["conds"]
    for k, c in enumerate(conds):
        off = (P[-1] - P[0]) / 60
        x = [p_ + off * (k - (len(conds) - 1) / 2) for p_ in P]     # small offset so error bars do not overlap
        y = [A[f"{c}@{p_}"]["acc"] for p_ in P]
        lo = [A[f"{c}@{p_}"]["acc"] - A[f"{c}@{p_}"]["ci_lo"] for p_ in P]
        hi = [A[f"{c}@{p_}"]["ci_hi"] - A[f"{c}@{p_}"]["acc"] for p_ in P]
        ax.errorbar(x, y, yerr=[lo, hi], color=COLORS[c], lw=2, marker="o", ms=6, capsize=3, label=LABELS[c])
    for b, name in (("oracle", "Oracle"), ("closedbook", "Closed-book")):
        if b in A:
            ax.axhline(A[b]["acc"], color=INK2, lw=1, ls="--")
            ax.text(1.02, A[b]["acc"], name, color=INK2, fontsize=8, va="center", transform=ax.get_yaxis_transform())
    ax.set_title(f"{setting}  (n={S['n']})", color=INK, fontsize=10)
    ax.set_xticks(P)
    ax.set_xlabel(f"Position of the gold document (of {P[-1]})", color=INK2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)
for row in axes:
    row[0].set_ylabel("Accuracy", color=INK2)
handles, labels = [], []
for ax in axes.flat[:len(settings)]:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h); labels.append(l)
fig.legend(handles, labels, loc="lower center", ncol=3 if len(labels) <= 3 or ncol > 1 else 2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.88 + 0.3 / (3.9 * nrow)))
if BACKEND == "mock":
    fig.suptitle("MOCK DATA - NOT REAL RESULTS", color="#dc3c3d", y=1.07, fontsize=13)
fig_path = os.path.join(FIG_DIR, f"accuracy_by_position__{MODE}{MOCK_TAG}.png")
fig.savefig(fig_path, dpi=200, bbox_inches="tight")
print("saved", fig_path)

# %%
# ===== 10. SAMPLE FOR MANUAL CHECKING =====
# Fill human_correct and human_note, then count disagreements with "correct" (report them).
rng = np.random.default_rng(1)
picks = [grp.iloc[rng.permutation(len(grp))[:50]] for _, grp in df.groupby(["setting", "cond"])]
rev = pd.concat(picks)
rev = rev.assign(question=[questions[q] for q in rev.qid],
                 gold_answers=[" | ".join(ref[q]["answers"]) for q in rev.qid],
                 human_correct="", human_note="")
cols = ["setting", "key", "cond", "pos", "question", "gold_answers", "output", "correct", "exact", "token",
        "cited", "cite_correct", "format_ok", "human_correct", "human_note"]
rev_path = os.path.join(REVIEW_DIR, f"manual_review__{MODE}{MOCK_TAG}.csv")
rev[cols].to_csv(rev_path, index=False)
print("saved", rev_path, len(rev), "rows")

def show_prompt(key):
    """Rebuild the exact prompt of a saved output of THIS setting, e.g. show_prompt('123|9|cite_first')."""
    qid, g, cond = key.split("|")
    print(build_prompt(cond, int(qid), None if g == "-1" else int(g)))

# %%
# ===== 11. OPTIONAL: SAME OUTPUT AGAIN AT TEMPERATURE 0? =====
# Re-runs 50 saved prompts and counts identical outputs. GPU batching can cause small differences: report the rate.
RUN_DETERMINISM_CHECK = E("LIM_DET", "False") == "True"
if RUN_DETERMINISM_CHECK and RUN_INFERENCE:
    with open(OUT_PATH) as f:
        saved = {r["key"]: r["output"] for r in map(json.loads, f)}
    sample = random.Random(7).sample([j for j in jobs if j["key"] in saved], 50)
    gen_fn = globals().get("generate") or make_generator()
    again = gen_fn(sample)
    same = sum(a == saved[j["key"]] for j, a in zip(sample, again))
    print(f"identical outputs: {same}/50")
    for j, a in zip(sample, again):
        if a != saved[j["key"]]:
            print(j["key"], "| first run:", repr(saved[j["key"]][:80]), "| rerun:", repr(a[:80]))
