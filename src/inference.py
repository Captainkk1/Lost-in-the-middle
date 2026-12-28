"""One model and one immutable experiment configuration per run directory."""
import argparse
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

from .build_contexts import contexts, prompt, validate, BASELINE, CLOSED
from .common import read, write, config
from .evaluate import score


def fixtures():
    colors = "amber blue crimson green ivory lilac navy orange pink red silver white".split()
    ps, qs = {}, []
    for i, color in enumerate(colors):
        key = f"fixture{i}"
        text = f"The fictional animal {key} has a {color} crest."
        ps[key] = dict(article_id=key, passage_id=key, text=text, taxon_group="synthetic")
        if i < 3:
            qs.append(dict(question_id=key, species_id=key, gold_passage_id=key,
                           question=f"What color is the crest of {key}?", evidence_quote=text,
                           gold_answer=color, accepted_answers=[color], split="test",
                           taxon_group="synthetic", human_verified=False))
    return qs, ps


def dataset(mode, cfg):
    if mode == "fixture":
        qs, ps = fixtures()
    else:
        qs = read("data/processed/questions.jsonl")
        rows = read("data/processed/passages.jsonl")
        ps = {p["passage_id"]: p for p in rows}
        if len(rows) != len(ps):
            raise ValueError("Duplicate passage IDs")
    validate(qs, ps)
    qs = [q for q in qs if q["split"] == cfg["split"] and
          (mode != "pilot" or q["human_verified"])]
    if not qs or (mode == "pilot" and len(qs) < cfg["limit"]):
        raise ValueError(f"Only {len(qs)} eligible questions. Review CSV and run --export first.")
    return qs[:cfg["limit"]], ps


def encode(tok, text, ctx, ps):
    rendered = tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True)
    data = tok(rendered, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    start = end = None
    pos = ctx["gold_position"]
    if pos is not None:
        body = ps[ctx["ordered_passage_ids"][pos]]["text"]
        prefix = f"Document {pos+1}: "
        i = rendered.index(prefix + body) + len(prefix)
        overlap = [k for k, (a, b) in enumerate(data["offset_mapping"]) if b > i and a < i + len(body)]
        start, end = overlap[0], overlap[-1] + 1
    return data["input_ids"], dict(input_tokens=len(data["input_ids"]),
                                   gold_token_start=start, gold_token_end=end)


def fits(n, cfg, window):
    return n + cfg["max_new_tokens"] <= min(window, cfg["max_tokens"])


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save_once(path, row):
    if path.exists():
        if read(path) != [row]:
            raise ValueError(f"Different run settings in {path}. Choose a new directory.")
        return
    temp = path.with_suffix(".tmp")
    write(temp, [row])
    temp.replace(path)


def run(out, mode, cfg, local=None):
    if cfg["limit"] < 1:
        raise ValueError("Use a positive limit")
    qs, ps = dataset(mode, cfg)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(local or cfg["model"], revision=cfg["revision"])
    jobs = []
    for q in qs:
        for ctx in contexts(q, ps, cfg["seed"]):
            text = prompt(q, ctx, ps)
            ids, stats = encode(tok, text, ctx, ps)
            jobs.append((q, dict(ctx, **stats, prompt=text), ids))
    frozen = Path("data/processed/contexts.jsonl")
    if mode == "pilot" and frozen.exists():
        expected = {c["context_id"]: c for c in read(frozen)}
        for _, c, _ in jobs:
            saved = expected.get(c["context_id"], {})
            if any(saved.get(k) != c[k] for k in ("seed", "ordered_passage_ids", "prompt")):
                raise ValueError(f"Prompt changed since notebook 2: {c['context_id']}")
    meta = dict(config=cfg, mode=mode, dataset=digest([qs, ps]), inputs=digest(jobs),
                baseline=BASELINE, closed=CLOSED, python=platform.python_version(),
                transformers=version("transformers"), tokenizers=version("tokenizers"))
    if mode != "preview":
        import torch
        from transformers import AutoModelForCausalLM, AutoConfig
        if not torch.cuda.is_available():
            raise RuntimeError("Enable a GPU runtime in Colab")
        window = AutoConfig.from_pretrained(cfg["model"], revision=cfg["revision"]).max_position_embeddings
        meta.update(torch=str(torch.__version__), accelerate=version("accelerate"),
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), precision="fp16",
                    window=window, do_sample=False)
    save_once(out / "manifest.json", meta)
    write(out / "contexts.jsonl", [c for _, c, _ in jobs])
    if mode == "preview":
        print(len(jobs), "draft prompts, no generation. Max tokens:", max(len(j[2]) for j in jobs))
        return
    pending = [(q, c, ids, out / "records" / f"{i:04}.json")
               for i, (q, c, ids) in enumerate(jobs)
               if not (out / "records" / f"{i:04}.json").exists()]
    if not pending:
        print("Already completed")
        return
    torch.manual_seed(cfg["seed"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"],
                                                dtype=torch.float16, device_map={"": 0}).eval()
    for q, ctx, ids, path in pending:
        row = dict(ctx, model=cfg["model"], revision=cfg["revision"], status="too_long",
                   raw=None, normalized=None, correct=None, invalid=None, output_tokens=None)
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if fits(len(ids), cfg, window):
            try:
                with torch.inference_mode():
                    x = torch.tensor([ids], device="cuda")
                    y = model.generate(x, attention_mask=torch.ones_like(x), do_sample=False,
                                       max_new_tokens=cfg["max_new_tokens"], pad_token_id=tok.eos_token_id)
                    new = y[0, len(ids):].tolist()
                    raw = tok.decode(new, skip_special_tokens=True)
                    row.update(status="ok", raw=raw, output_tokens=len(new), **score(raw, q))
                    del x, y
            except torch.cuda.OutOfMemoryError as e:
                row.update(status="oom", error=str(e))
                torch.cuda.empty_cache()
            except Exception as e:
                row.update(status="error", error=repr(e))
        row.update(seconds=time.perf_counter() - start, peak_bytes=torch.cuda.max_memory_allocated())
        save_once(path, row)
        print(ctx["context_id"], row["status"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=["preview", "fixture", "pilot"], default="preview")
    parser.add_argument("--config", default="configs/pilot.yaml")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--local-tokenizer")
    args = parser.parse_args()
    cfg = config(args.config)
    if args.limit is not None:
        cfg["limit"] = args.limit
    if args.local_tokenizer and args.mode != "preview":
        parser.error("Local tokenizer is only supported for preview")
    run(args.out, args.mode, cfg, args.local_tokenizer)
