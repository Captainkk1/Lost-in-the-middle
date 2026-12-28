"""Collect English Wikipedia articles with the MediaWiki Action API."""
import argparse
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .common import config, read, write

API = "https://en.wikipedia.org/w/api.php"


def fetch(session, title, group):
    params = dict(action="query", format="json", formatversion=2, titles=title,
                  redirects=1, prop="info|extracts|pageprops", inprop="url",
                  ppprop="disambiguation", explaintext=1, exsectionformat="wiki")
    response = session.get(API, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    if "error" in payload:
        raise ValueError(payload["error"].get("info", "MediaWiki error"))
    pages = payload.get("query", {}).get("pages", [])
    if len(pages) != 1 or pages[0].get("missing") or pages[0].get("invalid"):
        raise ValueError("Missing or invalid page")
    page = pages[0]
    if "disambiguation" in page.get("pageprops", {}):
        raise ValueError("Disambiguation page: choose a specific article")
    section = "Lead"
    paragraphs = []
    for line in page.get("extract", "").splitlines():
        line = " ".join(line.split())
        heading = re.fullmatch(r"(={2,6})\s*(.*?)\s*\1", line)
        if heading:
            section = heading[2]
            if section in {"References", "Notes", "External links", "See also", "Bibliography"}:
                break
        elif len(line) >= 70:
            paragraphs.append((section, line))
    if not paragraphs or not page.get("lastrevid") or not page.get("fullurl"):
        raise ValueError("No usable text or incomplete metadata")
    return dict(article_id=page["title"].replace(" ", "_"), title=page["title"],
                url=page["fullurl"], revision_id=page["lastrevid"], requested_title=title,
                retrieved_at=datetime.now(timezone.utc).isoformat(), source_api=API,
                taxon_group=group, text="\n".join(s for _, s in paragraphs),
                sections=[section for section, _ in paragraphs])


def collect(species, path):
    articles = read(path) if path.exists() else []
    if any(a.get("source_api") != API for a in articles):
        raise ValueError("Choose a new API cache. The existing snapshot uses another source.")
    cached = {a["requested_title"]: a for a in articles}
    selected = {}
    with requests.Session() as session:
        session.headers["User-Agent"] = "LostMiddleNLP/0.1 (https://github.com/Captainkk1/Lost-in-the-middle)"
        session.mount("https://", HTTPAdapter(max_retries=Retry(
            total=2, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))
        for group, titles in species.items():
            for title in titles:
                if title not in cached:
                    time.sleep(1.2)
                    try:
                        cached[title] = fetch(session, title, group)
                    except (requests.RequestException, ValueError) as e:
                        print(f"Skipped {title}: {e}", flush=True)
                        continue
                    temp = path.with_suffix(".tmp")
                    write(temp, cached.values())
                    temp.replace(path)
                article = dict(cached[title], taxon_group=group)
                selected.setdefault(article["article_id"], article)
                print(title, article["revision_id"], flush=True)
    if not selected:
        raise RuntimeError("No articles collected. Check the API response and species list.")
    return list(selected.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--species", default="configs/species.yaml")
    parser.add_argument("--cache", type=Path, default=Path("data/raw/api_cache.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/raw/api_articles.jsonl"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file to preserve the previous snapshot.")
    rows = collect(config(args.species), args.cache)
    write(args.out, rows)
    print(len(rows), "distinct articles saved to", args.out)
