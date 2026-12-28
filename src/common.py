import json
from pathlib import Path
import yaml


def config(path="configs/pilot.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def read(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
