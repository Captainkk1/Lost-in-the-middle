"""Package the working tree for Colab, excluding credentials, weights and runs."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="colab-pilot.zip", type=Path)
    parser.add_argument("--corpus", type=Path, help="Reuse only articles and passages from a corpus ZIP")
    args = parser.parse_args()
    if args.corpus and args.corpus.resolve() == args.out.resolve():
        parser.error("Choose a different output path to preserve the input corpus")
    with ZipFile(args.out, "w", ZIP_DEFLATED) as z:
        for pattern in ("requirements.txt", "README.md", "docs/*.md", "src/*.py",
                        "configs/*.yaml", "configs/annotation_template.xlsx", "tests/*.py", "notebooks/*.ipynb",
                        "data/processed/*.jsonl", "data/processed/review.csv", "data/raw/articles.jsonl"):
            if args.corpus and pattern.startswith("data/"):
                continue
            for path in sorted(Path(".").glob(pattern)):
                z.write(path)
        if args.corpus:
            with ZipFile(args.corpus) as source:
                for name in ("data/raw/articles.jsonl", "data/processed/passages.jsonl"):
                    z.writestr(name, source.read(name))


if __name__ == "__main__":
    main()
